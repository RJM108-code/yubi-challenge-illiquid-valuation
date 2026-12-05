"""Adversarial quote sanitization, venue weighting, and robust MAD outlier filtering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Tuple

import numpy as np

from illiquid_valuation.cashflows import solve_spread_from_price
from illiquid_valuation.schemas import IlliquidInstrument, ObservablePrint, VenueType
from illiquid_valuation.yield_curve import NSSYieldCurve


_VENUE_WEIGHTS: Dict[VenueType, float] = {
    VenueType.EXCHANGE_TRADE: 1.00,
    VenueType.CONFIRMED_RFQ: 0.85,
    VenueType.DEALER_QUOTE: 0.55,
    VenueType.INTERNAL_MARK: 0.25,
}


@dataclass(frozen=True)
class SanitizedObservation:
    instrument_id: str
    issuer_id: str
    spread_bps: float
    age_days: float
    weight: float
    venue: VenueType
    was_downweighted: bool = False


def _raw_spread_from_print(
    obs: ObservablePrint,
    instrument: IlliquidInstrument,
    valuation_date: date,
    curve: NSSYieldCurve,
    rate_vol_bps: float,
) -> float:
    """Resolve an ObservablePrint into spread (bps) over the sovereign NSS curve."""
    if obs.observed_spread_bps is not None:
        return float(obs.observed_spread_bps)

    if obs.observed_yield is not None:
        ttm = max((instrument.maturity_date - valuation_date).days / 365.0, 1e-3)
        rf = float(curve.zero_rate(ttm))
        return (float(obs.observed_yield) - rf) * 10000.0

    clean_px = obs.observed_clean_price
    if clean_px is None and obs.bid_price is not None and obs.ask_price is not None:
        clean_px = 0.5 * (obs.bid_price + obs.ask_price)

    if clean_px is None or clean_px <= 0.0:
        raise ValueError("No valid price/yield/spread in observation.")

    return solve_spread_from_price(
        instrument=instrument,
        valuation_date=valuation_date,
        curve=curve,
        target_clean_price=float(clean_px),
        rate_vol_bps=rate_vol_bps,
    )


def sanitize_observations(
    prints: List[ObservablePrint],
    instruments_by_id: Dict[str, IlliquidInstrument],
    valuation_date: date,
    curve: NSSYieldCurve,
    rate_vol_bps: float = 65.0,
    staleness_half_life_days: float = 21.0,
    max_age_days: float = 365.0,
    mad_z_threshold: float = 3.5,
) -> Tuple[List[SanitizedObservation], List[str]]:
    """
    Validate, convert, decay-weight, and robustly downweight adversarial or stale prints.
    Returns (sanitized_observations, audit_flags).
    """
    flags: List[str] = []
    prelim: List[SanitizedObservation] = []

    for obs in prints:
        inst = instruments_by_id.get(obs.instrument_id)
        if inst is None:
            flags.append(f"IGNORED_UNKNOWN_INSTRUMENT:{obs.instrument_id}")
            continue
        if valuation_date >= inst.maturity_date:
            continue

        # Reject future timestamps
        age_days = float((valuation_date - obs.quote_date).days)
        if age_days < 0.0:
            flags.append(f"REJECTED_FUTURE_PRINT:{obs.instrument_id}")
            continue
        if age_days > max_age_days:
            flags.append(f"DROPPED_EXPIRED_PRINT:{obs.instrument_id}:{int(age_days)}d")
            continue

        # Reject crossed bid-ask markets or absurd spreads
        if obs.bid_price is not None and obs.ask_price is not None:
            if obs.bid_price <= 0.0 or obs.ask_price <= 0.0 or obs.bid_price > obs.ask_price:
                flags.append(f"REJECTED_CROSSED_MARKET:{obs.instrument_id}")
                continue
            mid = 0.5 * (obs.bid_price + obs.ask_price)
            rel_ba = (obs.ask_price - obs.bid_price) / max(mid, 1e-6)
            if rel_ba > 0.35:
                flags.append(f"REJECTED_WIDE_QUOTE:{obs.instrument_id}")
                continue

        try:
            spread_bps = _raw_spread_from_print(obs, inst, valuation_date, curve, rate_vol_bps)
        except Exception:
            flags.append(f"REJECTED_UNPRICABLE_PRINT:{obs.instrument_id}")
            continue

        if not np.isfinite(spread_bps) or spread_bps < -400.0 or spread_bps > 15000.0:
            flags.append(f"REJECTED_EXTREME_SPREAD:{obs.instrument_id}:{spread_bps:.1f}")
            continue

        venue_w = _VENUE_WEIGHTS.get(obs.venue, 0.4)
        size_w = float(np.clip(np.log1p(obs.trade_size_mm) / np.log1p(5.0), 0.35, 1.5))
        decay_w = float(np.exp(-age_days * np.log(2.0) / max(staleness_half_life_days, 1.0)))
        weight = venue_w * size_w * decay_w

        prelim.append(
            SanitizedObservation(
                instrument_id=obs.instrument_id,
                issuer_id=obs.issuer_id,
                spread_bps=spread_bps,
                age_days=age_days,
                weight=weight,
                venue=obs.venue,
            )
        )

    if len(prelim) < 5:
        return prelim, flags

    # Robust cohort-level MAD check within rating bucket to dampen poisoned prints
    by_rating: Dict[str, List[int]] = {}
    for idx, item in enumerate(prelim):
        rating_key = instruments_by_id[item.instrument_id].rating.value
        by_rating.setdefault(rating_key, []).append(idx)

    adjusted = list(prelim)
    for rating_key, idxs in by_rating.items():
        if len(idxs) < 4:
            continue
        vals = np.array([prelim[i].spread_bps for i in idxs], dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        scale = max(1.4826 * mad, 35.0)
        for i in idxs:
            z = abs(prelim[i].spread_bps - med) / scale
            if z > mad_z_threshold:
                # Smooth Huber-like weight attenuation instead of hard deletion unless extreme
                attenuation = (mad_z_threshold / z) ** 2
                item = prelim[i]
                adjusted[i] = SanitizedObservation(
                    instrument_id=item.instrument_id,
                    issuer_id=item.issuer_id,
                    spread_bps=item.spread_bps,
                    age_days=item.age_days,
                    weight=item.weight * attenuation,
                    venue=item.venue,
                    was_downweighted=True,
                )
                flags.append(f"DOWNWEIGHTED_OUTLIER:{item.instrument_id}:z={z:.2f}")

    return adjusted, flags
