"""Empirical proof of core mathematical, financial, monotonicity, and concurrency invariants."""

from datetime import date

import pytest

from illiquid_valuation.engine import IlliquidValuationEngine
from illiquid_valuation.schemas import (
    BondStructure,
    DayCountConvention,
    IlliquidInstrument,
    LiquidityTier,
    RatingBucket,
    Seniority,
)
from illiquid_valuation.simulator import simulate_market_dataset


@pytest.fixture(scope="module")
def fitted_fixture():
    ds = simulate_market_dataset(regime="normal", n_train=200, n_test=50, seed=7)
    engine = IlliquidValuationEngine.fit_from_market(
        market=ds.market,
        instruments=ds.train_instruments,
        prints=ds.train_prints,
        seed=7,
    )
    return engine, ds


def test_invariant_nested_intervals_positivity_and_accounting(fitted_fixture):
    engine, ds = fitted_fixture
    outputs = engine.value_batch(ds.test_instruments, use_own_print=False, max_workers=4)

    for out in outputs:
        # Strict price positivity and dirty = clean + accrued identity
        assert out.point_dirty_price > 0.0
        assert out.point_clean_price > 0.0
        assert out.point_dirty_price == pytest.approx(out.point_clean_price + out.accrued_interest, abs=1e-4)

        sorted_ivs = sorted(out.intervals.values(), key=lambda iv: iv.coverage_level)
        for iv in sorted_ivs:
            # Point estimate lies strictly inside every confidence interval
            assert iv.spread_low_bps <= out.point_spread_bps <= iv.spread_high_bps
            assert 0.0 < iv.dirty_price_low <= out.point_dirty_price <= iv.dirty_price_high
            assert 0.0 < iv.clean_price_low <= out.point_clean_price <= iv.clean_price_high
            assert iv.yield_low <= out.point_ytm <= iv.yield_high

        # Nested monotonicity across coverage levels: higher coverage strictly contains lower coverage
        for lo, hi in zip(sorted_ivs[:-1], sorted_ivs[1:]):
            assert hi.spread_low_bps <= lo.spread_low_bps + 1e-9
            assert hi.spread_high_bps >= lo.spread_high_bps - 1e-9
            assert hi.dirty_price_low <= lo.dirty_price_low + 1e-9
            assert hi.dirty_price_high >= lo.dirty_price_high - 1e-9
            assert hi.clean_price_low <= lo.clean_price_low + 1e-9
            assert hi.clean_price_high >= lo.clean_price_high - 1e-9


def test_invariant_staleness_and_ood_monotonicity(fitted_fixture):
    engine, ds = fitted_fixture
    val_date = ds.market.valuation_date

    base = IlliquidInstrument(
        instrument_id="INV-STALE",
        issuer_id="ISS-INV",
        issue_date=date(2024, 5, 1),
        maturity_date=date(2030, 5, 1),
        coupon_rate=0.085,
        coupon_frequency=2,
        day_count=DayCountConvention.ACT_365F,
        structure=BondStructure.BULLET,
        seniority=Seniority.SENIOR_UNSECURED,
        rating=RatingBucket.BBB,
        sector="Infrastructure",
        liquidity_tier=LiquidityTier.TIER_3_ILLIQUID,
        leverage_ratio=3.5,
        interest_coverage=4.0,
        days_since_last_trade=5.0,
        bid_ask_proxy_bps=40.0,
    )

    widths_by_age = []
    stale_stds = []
    for age in (1.0, 20.0, 60.0, 150.0):
        out = engine.value(base.model_copy(update={"days_since_last_trade": age}), use_own_print=False)
        iv90 = out.intervals["90%"]
        widths_by_age.append(iv90.spread_high_bps - iv90.spread_low_bps)
        stale_stds.append(out.uncertainty.staleness_std_bps)

    assert all(b > a for a, b in zip(stale_stds[:-1], stale_stds[1:]))
    assert all(b >= a for a, b in zip(widths_by_age[:-1], widths_by_age[1:]))

    # OOD shock: extreme unseen leverage & bid-ask inflates Mahalanobis distance & epistemic std
    normal_out = engine.value(base, use_own_print=False)
    ood_inst = base.model_copy(
        update={
            "leverage_ratio": 24.0,
            "interest_coverage": -3.0,
            "bid_ask_proxy_bps": 1200.0,
            "sector": "UnseenFrontierMining",
        }
    )
    ood_out = engine.value(ood_inst, use_own_print=False)
    assert ood_out.uncertainty.mahalanobis_ood_distance > normal_out.uncertainty.mahalanobis_ood_distance * 2.0
    assert ood_out.uncertainty.epistemic_std_bps > normal_out.uncertainty.epistemic_std_bps


def test_invariant_thread_safe_batch_parity(fitted_fixture):
    engine, ds = fitted_fixture
    subset = ds.test_instruments[:30]
    seq_outputs = [engine.value(inst, use_own_print=False) for inst in subset]
    par_outputs = engine.value_batch(subset, use_own_print=False, max_workers=4)

    assert len(seq_outputs) == len(par_outputs)
    for s, p in zip(seq_outputs, par_outputs):
        assert s.point_spread_bps == pytest.approx(p.point_spread_bps, abs=1e-12)
        assert s.point_dirty_price == pytest.approx(p.point_dirty_price, abs=1e-12)
        assert s.intervals["90%"].spread_low_bps == pytest.approx(p.intervals["90%"].spread_low_bps, abs=1e-12)
