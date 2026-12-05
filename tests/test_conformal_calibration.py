"""Tests validating finite-sample conformal coverage, sharpness discrimination, and ECE."""

import numpy as np

from illiquid_valuation.engine import IlliquidValuationEngine
from illiquid_valuation.metrics import evaluate_calibration
from illiquid_valuation.schemas import LiquidityTier
from illiquid_valuation.simulator import simulate_market_dataset


def test_out_of_sample_conformal_coverage_and_calibration_quality():
    ds = simulate_market_dataset(regime="normal", n_train=260, n_test=220, seed=101)
    engine = IlliquidValuationEngine.fit_from_market(
        market=ds.market,
        instruments=ds.train_instruments,
        prints=ds.train_prints,
        seed=101,
    )
    outputs = engine.value_batch(ds.test_instruments, use_own_print=False, max_workers=4)
    report = evaluate_calibration(
        regime_name="normal",
        instruments=ds.test_instruments,
        outputs=outputs,
        true_spreads_bps=ds.test_true_spreads_bps,
        true_dirty_prices=ds.test_true_dirty_prices,
    )

    # Low calibration error across quantile levels
    assert report.expected_calibration_error < 0.07

    lvl_by_cov = {round(lv.nominal_coverage, 2): lv for lv in report.levels}
    # Empirical coverage tracks nominal coverage within finite-sample binomial tolerance
    assert 0.72 <= lvl_by_cov[0.80].empirical_coverage <= 0.90
    assert 0.84 <= lvl_by_cov[0.90].empirical_coverage <= 0.97
    assert 0.90 <= lvl_by_cov[0.95].empirical_coverage <= 1.00

    # Heteroskedastic sharpness: Tier 4 illiquid stale bonds must have wider 90% intervals than Tier 1 liquid bonds
    tier1_widths = [
        out.intervals["90%"].spread_high_bps - out.intervals["90%"].spread_low_bps
        for inst, out in zip(ds.test_instruments, outputs)
        if inst.liquidity_tier == LiquidityTier.TIER_1_LIQUID
    ]
    tier4_widths = [
        out.intervals["90%"].spread_high_bps - out.intervals["90%"].spread_low_bps
        for inst, out in zip(ds.test_instruments, outputs)
        if inst.liquidity_tier == LiquidityTier.TIER_4_DISTRESSED_STALE
    ]
    assert len(tier1_widths) > 0 and len(tier4_widths) > 0
    assert np.mean(tier4_widths) > np.mean(tier1_widths) * 1.5
