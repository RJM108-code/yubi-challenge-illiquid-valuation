"""Dynamic multi-regime fixed-income market simulator for out-of-sample & stress evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from illiquid_valuation.cashflows import price_instrument_at_spread
from illiquid_valuation.schemas import (
    BondStructure,
    DayCountConvention,
    IlliquidInstrument,
    LiquidityTier,
    MarketSnapshot,
    ObservablePrint,
    RatingBucket,
    Seniority,
    VenueType,
    YieldCurvePoint,
)
from illiquid_valuation.yield_curve import NSSYieldCurve


_RATING_BASE_SPREAD: Dict[RatingBucket, float] = {
    RatingBucket.AAA: 48.0,
    RatingBucket.AA: 88.0,
    RatingBucket.A: 145.0,
    RatingBucket.BBB: 245.0,
    RatingBucket.BB: 440.0,
    RatingBucket.B_OR_BELOW: 720.0,
}

_RATING_BASE_NOISE: Dict[RatingBucket, float] = {
    RatingBucket.AAA: 11.0,
    RatingBucket.AA: 16.0,
    RatingBucket.A: 24.0,
    RatingBucket.BBB: 38.0,
    RatingBucket.BB: 65.0,
    RatingBucket.B_OR_BELOW: 110.0,
}

_SECTOR_SPREAD: Dict[str, float] = {
    "Financials": 5.0,
    "NBFC": 28.0,
    "Infrastructure": 18.0,
    "Energy": 12.0,
    "Manufacturing": 15.0,
    "Technology": -5.0,
    "RealEstate": 55.0,
}

_SENIORITY_SPREAD: Dict[Seniority, float] = {
    Seniority.SECURED: -18.0,
    Seniority.SENIOR_UNSECURED: 0.0,
    Seniority.SUBORDINATED: 62.0,
}


@dataclass(frozen=True)
class SimulatedMarketDataset:
    regime_name: str
    market: MarketSnapshot
    train_instruments: List[IlliquidInstrument]
    train_prints: List[ObservablePrint]
    test_instruments: List[IlliquidInstrument]
    test_true_spreads_bps: np.ndarray
    test_true_dirty_prices: np.ndarray
    test_true_clean_prices: np.ndarray


def _build_sovereign_curve(regime: str) -> List[YieldCurvePoint]:
    tenors = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0]
    if regime == "inverted_curve":
        # Front-end tight policy rates, inverted belly
        yields = [0.0745, 0.0738, 0.0720, 0.0685, 0.0660, 0.0642, 0.0638, 0.0640, 0.0652, 0.0660]
    elif regime == "credit_crunch":
        # Flight-to-quality lower short sovereign rates, steepening curve
        yields = [0.0560, 0.0570, 0.0585, 0.0610, 0.0635, 0.0670, 0.0695, 0.0720, 0.0745, 0.0760]
    else:
        # Normal upward-sloping Indian/EM-style sovereign curve
        yields = [0.0640, 0.0652, 0.0668, 0.0682, 0.0694, 0.0708, 0.0718, 0.0726, 0.0736, 0.0742]
    return [YieldCurvePoint(tenor_years=t, zero_yield=y) for t, y in zip(tenors, yields)]


def simulate_market_dataset(
    regime: str = "normal",
    n_train: int = 240,
    n_test: int = 160,
    seed: int = 42,
    valuation_date: date = date(2026, 11, 15),
    adversarial_poison_rate: float = 0.0,
) -> SimulatedMarketDataset:
    """
    Generate realistic fixed-income instruments, observable tape (with optional adversarial
    poisoning / crossed quotes), and out-of-sample test ground truth under varied regimes.
    """
    rng = np.random.default_rng(seed)

    macro_idx = 2.4 if regime == "credit_crunch" else (1.4 if regime == "liquidity_freeze" else 0.2)
    vix = 34.0 if regime == "credit_crunch" else (26.0 if regime == "liquidity_freeze" else 15.5)
    rate_vol = 95.0 if regime in ("credit_crunch", "inverted_curve") else 62.0

    curve_pts = _build_sovereign_curve(regime)
    market = MarketSnapshot(
        valuation_date=valuation_date,
        sovereign_curve=curve_pts,
        rate_volatility_bps=rate_vol,
        macro_credit_regime_index=macro_idx,
        vix_proxy=vix,
    )
    curve = NSSYieldCurve.fit(curve_pts)

    ratings = list(RatingBucket)
    rating_probs = [0.16, 0.24, 0.26, 0.18, 0.10, 0.06]
    sectors = list(_SECTOR_SPREAD.keys())
    seniorities = list(Seniority)
    sen_probs = [0.30, 0.55, 0.15]
    structures = [
        BondStructure.BULLET,
        BondStructure.AMORTIZING,
        BondStructure.ZERO_COUPON,
        BondStructure.CALLABLE,
        BondStructure.PUTTABLE,
    ]
    struct_probs = [0.54, 0.18, 0.10, 0.12, 0.06]
    daycounts = list(DayCountConvention)

    total = n_train + n_test
    all_insts: List[IlliquidInstrument] = []
    true_spreads = np.zeros(total, dtype=np.float64)
    true_dirty = np.zeros(total, dtype=np.float64)
    true_clean = np.zeros(total, dtype=np.float64)

    for idx in range(total):
        rating = ratings[int(rng.choice(len(ratings), p=rating_probs))]
        sector = sectors[int(rng.integers(0, len(sectors)))]
        seniority = seniorities[int(rng.choice(len(seniorities), p=sen_probs))]
        structure = structures[int(rng.choice(len(structures), p=struct_probs))]
        dc = daycounts[int(rng.integers(0, len(daycounts)))]

        r_ord = ratings.index(rating) + 1
        if r_ord <= 2:
            liq = LiquidityTier.TIER_1_LIQUID if rng.random() < 0.55 else LiquidityTier.TIER_2_SEMI_LIQUID
        elif r_ord <= 4:
            liq = LiquidityTier.TIER_2_SEMI_LIQUID if rng.random() < 0.35 else LiquidityTier.TIER_3_ILLIQUID
        else:
            liq = LiquidityTier.TIER_3_ILLIQUID if rng.random() < 0.50 else LiquidityTier.TIER_4_DISTRESSED_STALE

        if regime == "liquidity_freeze" and liq == LiquidityTier.TIER_2_SEMI_LIQUID:
            liq = LiquidityTier.TIER_3_ILLIQUID

        ttm_years = float(rng.uniform(0.6, 12.0))
        age_issue_days = int(rng.integers(60, 1200))
        issue_date = valuation_date - timedelta(days=age_issue_days)
        maturity_date = valuation_date + timedelta(days=max(int(round(ttm_years * 365.25)), 120))

        freq = 0 if structure == BondStructure.ZERO_COUPON else int(rng.choice([1, 2, 4], p=[0.25, 0.60, 0.15]))
        rf_at_ttm = float(curve.zero_rate(ttm_years))
        base_spread = _RATING_BASE_SPREAD[rating]
        coupon_rate = 0.0 if structure == BondStructure.ZERO_COUPON else float(
            np.clip(rf_at_ttm + base_spread / 10000.0 + rng.normal(0.0, 0.008), 0.03, 0.20)
        )

        lev = float(np.clip(1.0 + 0.9 * r_ord + rng.normal(0.0, 0.6), 0.3, 12.0))
        cov = float(np.clip(11.5 - 1.55 * r_ord + rng.normal(0.0, 1.2), 0.4, 25.0))
        issue_sz = float(np.clip(np.exp(rng.normal(5.3, 0.85)), 25.0, 3000.0))

        liq_mult = {
            LiquidityTier.TIER_1_LIQUID: 1.0,
            LiquidityTier.TIER_2_SEMI_LIQUID: 4.0,
            LiquidityTier.TIER_3_ILLIQUID: 14.0,
            LiquidityTier.TIER_4_DISTRESSED_STALE: 36.0,
        }[liq]
        if regime == "liquidity_freeze":
            liq_mult *= 2.2

        days_stale = float(np.clip(rng.exponential(liq_mult), 0.0, 240.0))
        quote_cnt = int(max(0, round(rng.poisson(max(0.5, 8.0 / np.sqrt(liq_mult))))))
        bid_ask_bps = float(np.clip(12.0 + 8.5 * r_ord + 0.55 * days_stale + rng.uniform(0.0, 20.0), 5.0, 450.0))

        call_d = None
        call_p = None
        put_d = None
        put_p = None
        if structure == BondStructure.CALLABLE:
            call_d = valuation_date + timedelta(days=max(int(round(0.45 * ttm_years * 365.25)), 60))
            if call_d >= maturity_date:
                call_d = valuation_date + timedelta(days=(maturity_date - valuation_date).days // 2)
            call_p = 101.0
        elif structure == BondStructure.PUTTABLE:
            put_d = valuation_date + timedelta(days=max(int(round(0.45 * ttm_years * 365.25)), 60))
            if put_d >= maturity_date:
                put_d = valuation_date + timedelta(days=(maturity_date - valuation_date).days // 2)
            put_p = 99.5

        inst = IlliquidInstrument(
            instrument_id=f"BOND-{regime[:3].upper()}-{idx:04d}",
            issuer_id=f"ISS-{(idx % 85):03d}",
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=round(coupon_rate, 6),
            coupon_frequency=freq,
            face_value=100.0,
            day_count=dc,
            structure=structure,
            seniority=seniority,
            rating=rating,
            sector=sector,
            liquidity_tier=liq,
            amortization_periods=6 if structure == BondStructure.AMORTIZING else 0,
            call_date=call_d,
            call_price=call_p,
            put_date=put_d,
            put_price=put_p,
            leverage_ratio=round(lev, 3),
            interest_coverage=round(cov, 3),
            issue_size_mm=round(issue_sz, 2),
            days_since_last_trade=round(days_stale, 1),
            dealer_quote_count_30d=quote_cnt,
            bid_ask_proxy_bps=round(bid_ask_bps, 2),
        )

        # True latent structural spread function (non-linear + regime interaction + heteroskedastic noise)
        regime_mult = 1.0 + 0.24 * max(macro_idx, 0.0) * (r_ord / 3.0)
        tenor_term = 14.0 * np.log1p(ttm_years) * (0.7 + 0.25 * r_ord)
        fund_term = 16.0 * max(lev - 2.5, 0.0) + 12.0 * max(3.5 - cov, 0.0)
        liq_premium = 0.42 * bid_ask_bps + 8.0 * max(5.0 - np.log1p(issue_sz), 0.0)
        struct_adj = 18.0 if structure == BondStructure.AMORTIZING else (12.0 if structure == BondStructure.CALLABLE else 0.0)

        mean_spread = (
            base_spread * regime_mult
            + _SECTOR_SPREAD[sector]
            + _SENIORITY_SPREAD[seniority]
            + tenor_term
            + fund_term
            + liq_premium
            + struct_adj
        )

        # Heteroskedastic true innovation std (scales with rating, staleness, and regime)
        noise_std = (
            _RATING_BASE_NOISE[rating]
            * (1.0 + 0.14 * max(macro_idx, 0.0))
            * np.sqrt(1.0 + days_stale / 45.0)
        )
        latent_spread = float(max(mean_spread + rng.normal(0.0, noise_std), 8.0))
        d_px, c_px, _ = price_instrument_at_spread(inst, valuation_date, curve, latent_spread, rate_vol_bps=rate_vol)

        all_insts.append(inst)
        true_spreads[idx] = latent_spread
        true_dirty[idx] = d_px
        true_clean[idx] = c_px

    train_insts = all_insts[:n_train]
    test_insts = all_insts[n_train:]

    # Build observable prints for training instruments (with optional adversarial poisoning)
    train_prints: List[ObservablePrint] = []
    for i, inst in enumerate(train_insts):
        obs_age = int(min(max(round(inst.days_since_last_trade), 0), 180))
        q_date = valuation_date - timedelta(days=obs_age)
        venue = VenueType.EXCHANGE_TRADE if inst.liquidity_tier == LiquidityTier.TIER_1_LIQUID else (
            VenueType.CONFIRMED_RFQ if inst.liquidity_tier == LiquidityTier.TIER_2_SEMI_LIQUID else VenueType.DEALER_QUOTE
        )

        is_poisoned = adversarial_poison_rate > 0.0 and rng.random() < adversarial_poison_rate
        if is_poisoned:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Crossed bid > ask quote
                train_prints.append(
                    ObservablePrint(
                        instrument_id=inst.instrument_id,
                        issuer_id=inst.issuer_id,
                        quote_date=q_date,
                        bid_price=105.0,
                        ask_price=98.0,
                        venue=VenueType.DEALER_QUOTE,
                    )
                )
                continue
            elif mode == 1:
                # Fat-finger 12-sigma poisoned spread spike
                poison_spread = true_spreads[i] + float(rng.choice([-1, 1])) * 1400.0
                train_prints.append(
                    ObservablePrint(
                        instrument_id=inst.instrument_id,
                        issuer_id=inst.issuer_id,
                        quote_date=q_date,
                        observed_spread_bps=max(poison_spread, -250.0),
                        trade_size_mm=0.2,
                        venue=VenueType.INTERNAL_MARK,
                    )
                )
                continue
            else:
                # Future-dated leak print
                train_prints.append(
                    ObservablePrint(
                        instrument_id=inst.instrument_id,
                        issuer_id=inst.issuer_id,
                        quote_date=valuation_date + timedelta(days=3),
                        observed_clean_price=float(true_clean[i]),
                        venue=venue,
                    )
                )
                continue

        # Normal realistic print (mix of clean price and spread expressions)
        if i % 3 == 0:
            train_prints.append(
                ObservablePrint(
                    instrument_id=inst.instrument_id,
                    issuer_id=inst.issuer_id,
                    quote_date=q_date,
                    observed_clean_price=round(float(true_clean[i]), 5),
                    trade_size_mm=round(float(rng.uniform(0.5, 25.0)), 2),
                    venue=venue,
                )
            )
        else:
            train_prints.append(
                ObservablePrint(
                    instrument_id=inst.instrument_id,
                    issuer_id=inst.issuer_id,
                    quote_date=q_date,
                    observed_spread_bps=round(float(true_spreads[i]), 3),
                    trade_size_mm=round(float(rng.uniform(0.5, 25.0)), 2),
                    venue=venue,
                )
            )

    return SimulatedMarketDataset(
        regime_name=regime,
        market=market,
        train_instruments=train_insts,
        train_prints=train_prints,
        test_instruments=test_insts,
        test_true_spreads_bps=true_spreads[n_train:],
        test_true_dirty_prices=true_dirty[n_train:],
        test_true_clean_prices=true_clean[n_train:],
    )
