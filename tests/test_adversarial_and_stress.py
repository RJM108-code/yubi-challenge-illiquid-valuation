"""Adversarial tape poisoning, stress regimes, missing covariates, and API smoke tests."""

from datetime import date, timedelta

import numpy as np
import pytest

from illiquid_valuation.engine import IlliquidValuationEngine
from illiquid_valuation.metrics import evaluate_calibration
from illiquid_valuation.observable_filter import sanitize_observations
from illiquid_valuation.schemas import IlliquidInstrument, ObservablePrint, VenueType
from illiquid_valuation.simulator import simulate_market_dataset
from illiquid_valuation.yield_curve import NSSYieldCurve


def test_adversarial_poisoned_quotes_are_flagged_and_contained():
    ds = simulate_market_dataset(
        regime="normal",
        n_train=240,
        n_test=150,
        seed=303,
        adversarial_poison_rate=0.15,
    )
    engine = IlliquidValuationEngine.fit_from_market(
        market=ds.market,
        instruments=ds.train_instruments,
        prints=ds.train_prints,
        seed=303,
    )
    # Audit log must explicitly record rejected/downweighted poisoned prints
    assert len(engine.state.audit_flags) >= 10
    assert any(
        f.startswith(("REJECTED_CROSSED_MARKET", "REJECTED_FUTURE_PRINT", "DOWNWEIGHTED_OUTLIER"))
        for f in engine.state.audit_flags
    )

    outputs = engine.value_batch(ds.test_instruments, use_own_print=False, max_workers=4)
    report = evaluate_calibration(
        "adversarial_15pct",
        ds.test_instruments,
        outputs,
        ds.test_true_spreads_bps,
        ds.test_true_dirty_prices,
    )
    # Model remains well-calibrated and accurate despite 15% poisoned prints
    assert report.point_mae_bps < 55.0
    lvl90 = next(lv for lv in report.levels if abs(lv.nominal_coverage - 0.90) < 1e-6)
    assert 0.82 <= lvl90.empirical_coverage <= 0.98


@pytest.mark.parametrize("regime", ["credit_crunch", "inverted_curve", "liquidity_freeze"])
def test_stress_regimes_remain_stable_and_calibrated(regime):
    ds = simulate_market_dataset(regime=regime, n_train=220, n_test=140, seed=55)
    engine = IlliquidValuationEngine.fit_from_market(
        market=ds.market,
        instruments=ds.train_instruments,
        prints=ds.train_prints,
        seed=55,
    )
    outputs = engine.value_batch(ds.test_instruments, use_own_print=False, max_workers=4)
    for out in outputs:
        assert np.isfinite(out.point_dirty_price)
        assert np.isfinite(out.point_spread_bps)
        assert np.isfinite(out.uncertainty.total_scale_bps)

    report = evaluate_calibration(
        regime, ds.test_instruments, outputs, ds.test_true_spreads_bps, ds.test_true_dirty_prices
    )
    assert report.expected_calibration_error < 0.09


def test_missing_covariates_and_unseen_sector():
    ds = simulate_market_dataset(regime="normal", n_train=180, n_test=20, seed=19)
    engine = IlliquidValuationEngine.fit_from_market(
        market=ds.market,
        instruments=ds.train_instruments,
        prints=ds.train_prints,
        seed=19,
    )
    sparse_inst = IlliquidInstrument(
        instrument_id="NEW-UNSEEN-001",
        issuer_id="NEW-ISSUER",
        issue_date=date(2025, 11, 15),
        maturity_date=date(2029, 11, 15),
        coupon_rate=0.088,
        coupon_frequency=2,
        sector="QuantumAerospace",
        leverage_ratio=None,
        interest_coverage=None,
    )
    out = engine.value(sparse_inst, use_own_print=False)
    assert out.point_clean_price > 0.0
    assert out.intervals["95%"].spread_high_bps > out.intervals["95%"].spread_low_bps


def test_sanitize_observations_rejects_crossed_and_expired():
    ds = simulate_market_dataset(regime="normal", n_train=30, n_test=5, seed=12)
    curve = NSSYieldCurve.fit(ds.market.sovereign_curve)
    inst = ds.train_instruments[0]
    inst_map = {inst.instrument_id: inst}

    bad_prints = [
        ObservablePrint(
            instrument_id=inst.instrument_id,
            issuer_id=inst.issuer_id,
            quote_date=ds.market.valuation_date,
            bid_price=102.0,
            ask_price=99.0,
            venue=VenueType.DEALER_QUOTE,
        ),
        ObservablePrint(
            instrument_id=inst.instrument_id,
            issuer_id=inst.issuer_id,
            quote_date=ds.market.valuation_date - timedelta(days=500),
            observed_spread_bps=120.0,
            venue=VenueType.DEALER_QUOTE,
        ),
    ]
    sanitized, flags = sanitize_observations(bad_prints, inst_map, ds.market.valuation_date, curve)
    assert len(sanitized) == 0
    assert len(flags) == 2
