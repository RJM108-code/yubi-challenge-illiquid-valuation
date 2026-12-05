"""Rigorous calibration diagnostics: coverage, ECE, Winkler interval score, and CRPS."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from illiquid_valuation.schemas import (
    CalibrationLevelMetrics,
    CalibrationReport,
    IlliquidInstrument,
    ValuationOutput,
)


def winkler_interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """
    Proper scoring rule for prediction intervals (Winkler 1972 / Gneiting & Raftery 2007).
    Lower is better: rewards sharpness while penalizing miscoverage by 2/alpha.
    """
    width = upper - lower
    under = np.maximum(lower - y_true, 0.0)
    over = np.maximum(y_true - upper, 0.0)
    score = width + (2.0 / max(alpha, 1e-6)) * (under + over)
    return float(np.mean(score))


def approximate_crps_from_intervals(
    y_true: np.ndarray,
    outputs: List[ValuationOutput],
) -> float:
    """
    Compute Continuous Ranked Probability Score (CRPS) via pinball-loss integration
    across symmetric predictive quantiles implied by calibrated intervals.
    """
    if not outputs:
        return 0.0

    # Map central interval [L_c, U_c] of coverage c to quantiles tau_low=(1-c)/2, tau_high=(1+c)/2
    sample_levels = sorted(outputs[0].intervals.values(), key=lambda iv: iv.coverage_level)
    pinball_losses: List[np.ndarray] = []

    for iv_template in sample_levels:
        cov = iv_template.coverage_level
        key = f"{int(round(cov * 100))}%"
        tau_low = 0.5 * (1.0 - cov)
        tau_high = 0.5 * (1.0 + cov)

        low_q = np.array([out.intervals[key].spread_low_bps for out in outputs], dtype=np.float64)
        high_q = np.array([out.intervals[key].spread_high_bps for out in outputs], dtype=np.float64)

        err_low = y_true - low_q
        pb_low = np.maximum(tau_low * err_low, (tau_low - 1.0) * err_low)

        err_high = y_true - high_q
        pb_high = np.maximum(tau_high * err_high, (tau_high - 1.0) * err_high)

        pinball_losses.append(pb_low)
        pinball_losses.append(pb_high)

    # Also include median (tau = 0.50)
    med = np.array([out.point_spread_bps for out in outputs], dtype=np.float64)
    pinball_losses.append(0.5 * np.abs(y_true - med))

    # CRPS = 2 * integral_0^1 pinball(tau) d_tau
    return float(2.0 * np.mean(np.vstack(pinball_losses)))


def evaluate_calibration(
    regime_name: str,
    instruments: List[IlliquidInstrument],
    outputs: List[ValuationOutput],
    true_spreads_bps: np.ndarray,
    true_dirty_prices: np.ndarray,
) -> CalibrationReport:
    """Compute complete out-of-sample accuracy and uncertainty calibration report."""
    n = len(outputs)
    if n == 0:
        raise ValueError("Cannot evaluate calibration on empty outputs.")

    pred_spreads = np.array([o.point_spread_bps for o in outputs], dtype=np.float64)
    pred_dirty = np.array([o.point_dirty_price for o in outputs], dtype=np.float64)

    point_mae_bps = float(np.mean(np.abs(true_spreads_bps - pred_spreads)))
    point_rmse_bps = float(np.sqrt(np.mean((true_spreads_bps - pred_spreads) ** 2)))
    point_mae_price = float(np.mean(np.abs(true_dirty_prices - pred_dirty)))

    level_metrics: List[CalibrationLevelMetrics] = []
    sample_levels = sorted(outputs[0].intervals.values(), key=lambda iv: iv.coverage_level)

    abs_gaps: List[float] = []
    for iv_t in sample_levels:
        cov = iv_t.coverage_level
        key = f"{int(round(cov * 100))}%"
        s_low = np.array([o.intervals[key].spread_low_bps for o in outputs], dtype=np.float64)
        s_high = np.array([o.intervals[key].spread_high_bps for o in outputs], dtype=np.float64)
        p_low = np.array([o.intervals[key].dirty_price_low for o in outputs], dtype=np.float64)
        p_high = np.array([o.intervals[key].dirty_price_high for o in outputs], dtype=np.float64)

        covered = (true_spreads_bps >= s_low) & (true_spreads_bps <= s_high)
        emp_cov = float(np.mean(covered))
        gap = emp_cov - cov
        abs_gaps.append(abs(gap))

        widths_bps = s_high - s_low
        widths_px = p_high - p_low
        winkler = winkler_interval_score(true_spreads_bps, s_low, s_high, alpha=1.0 - cov)

        level_metrics.append(
            CalibrationLevelMetrics(
                nominal_coverage=cov,
                empirical_coverage=emp_cov,
                coverage_gap=gap,
                mean_width_bps=float(np.mean(widths_bps)),
                median_width_bps=float(np.median(widths_bps)),
                mean_price_width=float(np.mean(widths_px)),
                winkler_interval_score_bps=winkler,
            )
        )

    ece = float(np.mean(abs_gaps))
    crps = approximate_crps_from_intervals(true_spreads_bps, outputs)

    # Stratified 90% empirical coverage by liquidity tier
    strat: Dict[str, float] = {}
    if "90%" in outputs[0].intervals:
        by_tier: Dict[str, List[bool]] = {}
        for inst, out, ts in zip(instruments, outputs, true_spreads_bps):
            iv = out.intervals["90%"]
            hit = bool(iv.spread_low_bps <= ts <= iv.spread_high_bps)
            by_tier.setdefault(inst.liquidity_tier.value, []).append(hit)
        for tier, hits in sorted(by_tier.items()):
            strat[tier] = float(np.mean(hits))

    return CalibrationReport(
        n_samples=n,
        regime_name=regime_name,
        point_mae_bps=point_mae_bps,
        point_rmse_bps=point_rmse_bps,
        point_mae_price=point_mae_price,
        expected_calibration_error=ece,
        crps_bps=crps,
        levels=level_metrics,
        stratified_90_coverage=strat,
    )
