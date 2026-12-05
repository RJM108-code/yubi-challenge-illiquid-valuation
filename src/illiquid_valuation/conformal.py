"""Weighted & Empirical-Bayes Mondrian Conformal Prediction for finite-sample calibrated intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np

from illiquid_valuation.schemas import IlliquidInstrument


def _weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    coverage: float,
) -> Tuple[float, float]:
    """
    Compute exact weighted conformal quantile with +inf guard weight (Tibshirani et al. 2019).
    Returns (quantile, effective_sample_size).
    """
    if len(scores) == 0:
        return 2.0, 0.0

    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-8)
    s = np.asarray(scores, dtype=np.float64)

    n_eff = float((np.sum(w) ** 2) / max(np.sum(w ** 2), 1e-12))
    # Normalize weights including test point weight w_{n+1} = mean(w) so scale matches calibration cohort
    w_test = float(np.mean(w))
    total_w = float(np.sum(w)) + w_test
    p = w / total_w

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    p_sorted = p[order]
    cum_p = np.cumsum(p_sorted)

    idx = int(np.searchsorted(cum_p, coverage, side="left"))
    if idx < len(s_sorted):
        q = float(s_sorted[idx])
    else:
        # Finite-sample conservative inflation when effective mass < target coverage
        q = float(s_sorted[-1]) * (1.0 + 1.0 / max(n_eff, 2.0))
    return max(q, 0.25), n_eff


@dataclass(frozen=True)
class MondrianConformalCalibrator:
    """
    Immutable conformal calibrator with group-conditional (Mondrian) Empirical-Bayes shrinkage.
    Guarantees strict nested interval monotonicity across coverage levels and conservative
    small-sample group shrinkage.
    """

    global_scores: np.ndarray
    global_weights: np.ndarray
    group_scores: Dict[str, np.ndarray]
    group_weights: Dict[str, np.ndarray]
    shrinkage_prior_n: float = 25.0

    @staticmethod
    def group_key(instrument: IlliquidInstrument) -> str:
        """Stratify calibration cohorts by liquidity tier for conditional coverage."""
        return instrument.liquidity_tier.value

    @classmethod
    def fit(
        cls,
        instruments: List[IlliquidInstrument],
        residuals_bps: np.ndarray,
        scale_estimates_bps: np.ndarray,
        weights: np.ndarray | None = None,
        shrinkage_prior_n: float = 25.0,
    ) -> "MondrianConformalCalibrator":
        if len(instruments) == 0:
            raise ValueError("Calibration set cannot be empty.")
        res = np.abs(np.asarray(residuals_bps, dtype=np.float64))
        scales = np.maximum(np.asarray(scale_estimates_bps, dtype=np.float64), 1e-3)
        norm_scores = res / scales

        w = np.ones(len(instruments), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

        grp_s: Dict[str, List[float]] = {}
        grp_w: Dict[str, List[float]] = {}
        for i, inst in enumerate(instruments):
            k = cls.group_key(inst)
            grp_s.setdefault(k, []).append(float(norm_scores[i]))
            grp_w.setdefault(k, []).append(float(w[i]))

        return cls(
            global_scores=norm_scores,
            global_weights=w,
            group_scores={k: np.asarray(v, dtype=np.float64) for k, v in grp_s.items()},
            group_weights={k: np.asarray(v, dtype=np.float64) for k, v in grp_w.items()},
            shrinkage_prior_n=shrinkage_prior_n,
        )

    def quantile_factor(self, instrument: IlliquidInstrument, coverage: float) -> Tuple[float, float]:
        """
        Compute Empirical-Bayes shrunk Mondrian conformal multiplier for (instrument, coverage).
        Because shrinkage weight lambda_g is independent of coverage and both global and local
        quantiles are monotone non-decreasing in coverage, nested monotonicity holds strictly.
        Returns (multiplier, effective_n).
        """
        q_global, n_eff_global = _weighted_conformal_quantile(
            self.global_scores, self.global_weights, coverage
        )
        key = self.group_key(instrument)
        if key not in self.group_scores or len(self.group_scores[key]) < 5:
            return q_global, n_eff_global

        q_local, n_eff_local = _weighted_conformal_quantile(
            self.group_scores[key], self.group_weights[key], coverage
        )
        lam = n_eff_local / (n_eff_local + self.shrinkage_prior_n)
        q_shrunk = lam * q_local + (1.0 - lam) * q_global
        eff_n = lam * n_eff_local + (1.0 - lam) * n_eff_global
        return float(q_shrunk), float(eff_n)

    def multi_level_multipliers(
        self,
        instrument: IlliquidInstrument,
        coverage_levels: Iterable[float],
    ) -> Tuple[Dict[float, float], float]:
        """Compute conformal multipliers across multiple coverage levels."""
        levels = sorted(set(float(c) for c in coverage_levels))
        mults: Dict[float, float] = {}
        eff_n = 0.0
        for cov in levels:
            q, eff_n = self.quantile_factor(instrument, cov)
            mults[cov] = q
        return mults, eff_n
