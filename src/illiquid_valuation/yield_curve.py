"""Dynamic Nelson-Siegel-Svensson (NSS) sovereign benchmark yield curve fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
from scipy.optimize import minimize

from illiquid_valuation.schemas import YieldCurvePoint


@dataclass(frozen=True)
class NSSYieldCurve:
    """Immutable fitted Nelson-Siegel-Svensson continuous zero-rate curve."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float
    rmse_bps: float

    @staticmethod
    def _basis(t: np.ndarray, tau1: float, tau2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_safe = np.maximum(t, 1e-6)
        x1 = t_safe / max(tau1, 1e-3)
        x2 = t_safe / max(tau2, 1e-3)
        exp1 = np.exp(-np.minimum(x1, 80.0))
        exp2 = np.exp(-np.minimum(x2, 80.0))
        f1 = np.where(x1 < 1e-5, 1.0 - 0.5 * x1, (1.0 - exp1) / x1)
        f2 = f1 - exp1
        f3 = np.where(x2 < 1e-5, 0.5 * x2, (1.0 - exp2) / x2 - exp2)
        f0 = np.ones_like(t_safe)
        return f0, f1, f2, f3

    def zero_rate(self, t_years: float | np.ndarray) -> float | np.ndarray:
        """Evaluate continuously-compounded zero yield at maturity t_years."""
        scalar = np.ndim(t_years) == 0
        t_arr = np.atleast_1d(np.asarray(t_years, dtype=np.float64))
        f0, f1, f2, f3 = self._basis(t_arr, self.tau1, self.tau2)
        y = self.beta0 * f0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3
        # Guard extreme extrapolation while preserving negative-rate support
        y = np.clip(y, -0.15, 1.50)
        return float(y[0]) if scalar else y

    def discount_factor(self, t_years: float | np.ndarray) -> float | np.ndarray:
        """Compute continuous discount factor exp(-y(t) * t)."""
        scalar = np.ndim(t_years) == 0
        t_arr = np.atleast_1d(np.asarray(t_years, dtype=np.float64))
        y = np.atleast_1d(self.zero_rate(t_arr))
        exponent = np.clip(-y * t_arr, -50.0, 20.0)
        df = np.exp(exponent)
        return float(df[0]) if scalar else df

    def forward_rate(self, t1: float, t2: float) -> float:
        """Implied continuous forward rate between t1 and t2."""
        if t2 <= t1:
            return float(self.zero_rate(t1))
        y1 = float(self.zero_rate(t1))
        y2 = float(self.zero_rate(t2))
        return (y2 * t2 - y1 * t1) / (t2 - t1)

    @classmethod
    def fit(cls, points: Iterable[YieldCurvePoint]) -> "NSSYieldCurve":
        """Fit NSS parameters dynamically to observed sovereign curve points via regularized OLS + L-BFGS-B."""
        pts = sorted(points, key=lambda p: p.tenor_years)
        if len(pts) < 3:
            raise ValueError("At least 3 yield curve points are required to fit NSS curve.")

        tenors = np.array([p.tenor_years for p in pts], dtype=np.float64)
        yields = np.array([p.zero_yield for p in pts], dtype=np.float64)

        def solve_betas(tau1: float, tau2: float) -> Tuple[np.ndarray, float]:
            f0, f1, f2, f3 = cls._basis(tenors, tau1, tau2)
            X = np.column_stack([f0, f1, f2, f3])
            # Ridge penalty prevents collinearity blow-up on short curves
            reg = np.diag([1e-8, 1e-6, 1e-5, 1e-4])
            betas = np.linalg.solve(X.T @ X + reg, X.T @ yields)
            resid = yields - X @ betas
            loss = float(np.mean(resid ** 2) + 1e-7 * np.sum(betas[2:] ** 2))
            return betas, loss

        # Coarse grid search over (tau1, tau2) followed by L-BFGS-B refinement
        best_tau = (1.5, 5.0)
        best_loss = float("inf")
        for t1 in (0.6, 1.2, 2.0, 3.5, 5.0):
            for t2 in (2.5, 5.0, 8.5, 14.0):
                if abs(t1 - t2) < 0.4:
                    continue
                _, loss = solve_betas(t1, t2)
                if loss < best_loss:
                    best_loss = loss
                    best_tau = (t1, t2)

        def obj(params: np.ndarray) -> float:
            tau1, tau2 = float(params[0]), float(params[1])
            _, loss = solve_betas(tau1, tau2)
            # Soft penalty if tau1 and tau2 collapse onto each other
            sep_pen = 1e-5 / (abs(tau1 - tau2) + 0.1)
            return loss + sep_pen

        res = minimize(
            obj,
            x0=np.array(best_tau, dtype=np.float64),
            bounds=[(0.2, 10.0), (0.5, 25.0)],
            method="L-BFGS-B",
        )
        tau1_opt, tau2_opt = float(res.x[0]), float(res.x[1])
        betas_opt, _ = solve_betas(tau1_opt, tau2_opt)

        f0, f1, f2, f3 = cls._basis(tenors, tau1_opt, tau2_opt)
        pred = betas_opt[0] * f0 + betas_opt[1] * f1 + betas_opt[2] * f2 + betas_opt[3] * f3
        rmse_bps = float(np.sqrt(np.mean((yields - pred) ** 2)) * 10000.0)

        return cls(
            beta0=float(betas_opt[0]),
            beta1=float(betas_opt[1]),
            beta2=float(betas_opt[2]),
            beta3=float(betas_opt[3]),
            tau1=tau1_opt,
            tau2=tau2_opt,
            rmse_bps=rmse_bps,
        )
