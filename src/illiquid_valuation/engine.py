"""Thread-safe end-to-end Illiquid Asset Valuation & Uncertainty Calibration Engine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from illiquid_valuation.cashflows import (
    build_future_cashflows,
    compute_risk_sensitivities,
    price_prepared_at_spread,
    solve_ytm_from_dirty_price,
)
from illiquid_valuation.conformal import MondrianConformalCalibrator
from illiquid_valuation.observable_filter import SanitizedObservation, sanitize_observations
from illiquid_valuation.schemas import (
    ConfidenceInterval,
    IlliquidInstrument,
    MarketSnapshot,
    ObservablePrint,
    UncertaintyBreakdown,
    ValuationOutput,
)
from illiquid_valuation.spread_model import FittedSpreadModel, fit_spread_model
from illiquid_valuation.yield_curve import NSSYieldCurve


DEFAULT_COVERAGE_LEVELS: Tuple[float, ...] = (0.50, 0.80, 0.90, 0.95, 0.99)


@dataclass(frozen=True)
class EngineState:
    curve: NSSYieldCurve
    market: MarketSnapshot
    spread_model: FittedSpreadModel
    calibrator: MondrianConformalCalibrator
    sanitized_prints: Dict[str, SanitizedObservation]
    audit_flags: Tuple[str, ...]


class IlliquidValuationEngine:
    """
    Production inference engine for illiquid fixed-income pricing and calibrated uncertainty.
    Uses out-of-fold / split-conformal residuals so conformal quantiles are strictly non-overfitted.
    """

    def __init__(self, state: EngineState, coverage_levels: Sequence[float] = DEFAULT_COVERAGE_LEVELS) -> None:
        self._state = state
        self._coverage_levels = tuple(sorted(set(float(c) for c in coverage_levels)))

    @property
    def state(self) -> EngineState:
        return self._state

    @classmethod
    def fit_from_market(
        cls,
        market: MarketSnapshot,
        instruments: List[IlliquidInstrument],
        prints: List[ObservablePrint],
        coverage_levels: Sequence[float] = DEFAULT_COVERAGE_LEVELS,
        n_cv_folds: int = 5,
        seed: int = 42,
    ) -> "IlliquidValuationEngine":
        """
        Dynamically fit sovereign NSS curve, sanitize market tape, cross-fit spread & scale models,
        and calibrate Mondrian conformal intervals strictly on out-of-fold residuals.
        """
        curve = NSSYieldCurve.fit(market.sovereign_curve)
        inst_by_id = {inst.instrument_id: inst for inst in instruments}

        sanitized, flags = sanitize_observations(
            prints=prints,
            instruments_by_id=inst_by_id,
            valuation_date=market.valuation_date,
            curve=curve,
            rate_vol_bps=market.rate_volatility_bps,
        )

        if len(sanitized) < 20:
            raise ValueError(
                f"Insufficient valid market observations ({len(sanitized)}) after sanitization; need >= 20."
            )

        # Keep latest highest-weight observation per instrument for cross-sectional calibration
        best_obs: Dict[str, SanitizedObservation] = {}
        for obs in sanitized:
            prev = best_obs.get(obs.instrument_id)
            if prev is None or (obs.age_days < prev.age_days) or (obs.age_days == prev.age_days and obs.weight > prev.weight):
                best_obs[obs.instrument_id] = obs

        train_insts: List[IlliquidInstrument] = []
        train_spreads: List[float] = []
        train_weights: List[float] = []
        for inst_id, obs in best_obs.items():
            train_insts.append(inst_by_id[inst_id])
            train_spreads.append(obs.spread_bps)
            train_weights.append(obs.weight)

        y_arr = np.asarray(train_spreads, dtype=np.float64)
        w_arr = np.asarray(train_weights, dtype=np.float64)
        n = len(train_insts)

        # Deterministic K-fold cross-fitting so conformal residuals are strictly out-of-sample
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        k_folds = min(max(n_cv_folds, 2), max(2, n // 15))
        folds = np.array_split(perm, k_folds)

        oof_preds = np.zeros(n, dtype=np.float64)
        oof_scales = np.zeros(n, dtype=np.float64)

        for val_idx in folds:
            val_set = set(int(i) for i in val_idx)
            tr_idx = [i for i in range(n) if i not in val_set]
            fold_model = fit_spread_model(
                instruments=[train_insts[i] for i in tr_idx],
                spreads_bps=y_arr[tr_idx],
                market=market,
                curve=curve,
                sample_weights=w_arr[tr_idx],
                seed=seed,
            )
            val_insts = [train_insts[i] for i in val_idx]
            # Evaluate pure structural/cross-sectional prior without leaking own print into OOF residuals
            preds = fold_model.predict_batch(val_insts, market, curve, own_prints_by_id=None)
            for idx_pos, pred in zip(val_idx, preds):
                oof_preds[idx_pos] = pred.point_spread_bps
                oof_scales[idx_pos] = pred.total_scale_bps

        # Fit final production spread model on all sanitized observations
        full_model = fit_spread_model(
            instruments=train_insts,
            spreads_bps=y_arr,
            market=market,
            curve=curve,
            sample_weights=w_arr,
            seed=seed,
        )

        # Calibrate Mondrian conformal quantiles using strictly out-of-fold residuals
        calibrator = MondrianConformalCalibrator.fit(
            instruments=train_insts,
            residuals_bps=y_arr - oof_preds,
            scale_estimates_bps=oof_scales,
            weights=w_arr,
        )

        state = EngineState(
            curve=curve,
            market=market,
            spread_model=full_model,
            calibrator=calibrator,
            sanitized_prints=best_obs,
            audit_flags=tuple(flags),
        )
        return cls(state=state, coverage_levels=coverage_levels)

    def value(
        self,
        instrument: IlliquidInstrument,
        use_own_print: bool = True,
        coverage_levels: Optional[Iterable[float]] = None,
    ) -> ValuationOutput:
        """Value a single instrument with point estimates, risk sensitivities, and calibrated intervals."""
        return self.value_batch(
            [instrument],
            use_own_print=use_own_print,
            coverage_levels=coverage_levels,
            max_workers=1,
        )[0]

    def _price_single(
        self,
        instrument: IlliquidInstrument,
        pred,
        levels: Tuple[float, ...],
    ) -> ValuationOutput:
        state = self._state
        val_date = state.market.valuation_date
        curve = state.curve
        vol_bps = state.market.rate_volatility_bps

        cashflows, _, accrued = build_future_cashflows(instrument, val_date)
        ttm = cashflows[-1].time_years
        rf_zero = float(curve.zero_rate(ttm))
        ytm_guess = rf_zero + pred.point_spread_bps / 10000.0

        point_dirty, point_clean = price_prepared_at_spread(
            instrument, val_date, cashflows, accrued, curve, pred.point_spread_bps, rate_vol_bps=vol_bps
        )
        point_ytm = solve_ytm_from_dirty_price(cashflows, point_dirty, initial_guess=ytm_guess)
        risk = compute_risk_sensitivities(
            instrument,
            val_date,
            curve,
            pred.point_spread_bps,
            rate_vol_bps=vol_bps,
            prepared_cashflows=(cashflows, accrued),
        )

        mults, eff_n = state.calibrator.multi_level_multipliers(instrument, levels)
        intervals: Dict[str, ConfidenceInterval] = {}
        for cov in levels:
            half_width_bps = mults[cov] * pred.total_scale_bps
            s_low = pred.point_spread_bps - half_width_bps
            s_high = pred.point_spread_bps + half_width_bps

            # Monotonic inverse mapping: higher spread -> lower price
            d_high, c_high = price_prepared_at_spread(
                instrument, val_date, cashflows, accrued, curve, s_low, rate_vol_bps=vol_bps
            )
            d_low, c_low = price_prepared_at_spread(
                instrument, val_date, cashflows, accrued, curve, s_high, rate_vol_bps=vol_bps
            )
            y_low = solve_ytm_from_dirty_price(cashflows, d_high, initial_guess=rf_zero + s_low / 10000.0)
            y_high = solve_ytm_from_dirty_price(cashflows, d_low, initial_guess=rf_zero + s_high / 10000.0)

            # Enforce strict ordering invariants numerically
            d_low = min(d_low, point_dirty)
            d_high = max(d_high, point_dirty)
            c_low = min(c_low, point_clean)
            c_high = max(c_high, point_clean)

            key = f"{int(round(cov * 100))}%"
            intervals[key] = ConfidenceInterval(
                coverage_level=cov,
                spread_low_bps=float(s_low),
                spread_high_bps=float(s_high),
                dirty_price_low=float(d_low),
                dirty_price_high=float(d_high),
                clean_price_low=float(c_low),
                clean_price_high=float(c_high),
                yield_low=float(min(y_low, point_ytm)),
                yield_high=float(max(y_high, point_ytm)),
            )

        flags: List[str] = []
        if pred.mahalanobis_ood_distance > state.spread_model.maha_median_dist * 1.8:
            flags.append("OOD_HIGH_EPISTEMIC_UNCERTAINTY")
        if eff_n < 20.0:
            flags.append("LOW_EFFECTIVE_CALIBRATION_SAMPLE")
        if instrument.days_since_last_trade >= 90.0:
            flags.append("HIGH_STALENESS_REGIME")

        return ValuationOutput(
            instrument_id=instrument.instrument_id,
            valuation_date=val_date,
            point_spread_bps=float(pred.point_spread_bps),
            point_ytm=float(point_ytm),
            point_clean_price=float(point_clean),
            point_dirty_price=float(point_dirty),
            accrued_interest=float(accrued),
            benchmark_zero_yield=rf_zero,
            risk=risk,
            uncertainty=UncertaintyBreakdown(
                epistemic_std_bps=pred.epistemic_std_bps,
                aleatoric_std_bps=pred.aleatoric_std_bps,
                staleness_std_bps=pred.staleness_std_bps,
                total_scale_bps=pred.total_scale_bps,
                mahalanobis_ood_distance=pred.mahalanobis_ood_distance,
                peer_weight=pred.peer_weight,
                own_print_weight=pred.own_print_weight,
                effective_calibration_n=eff_n,
            ),
            intervals=intervals,
            flags=flags,
        )

    def value_batch(
        self,
        instruments: List[IlliquidInstrument],
        use_own_print: bool = True,
        coverage_levels: Optional[Iterable[float]] = None,
        max_workers: int = 4,
    ) -> List[ValuationOutput]:
        """Thread-safe batch valuation with vectorized feature scoring and parallel cash-flow pricing."""
        if not instruments:
            return []

        levels = tuple(sorted(set(float(c) for c in coverage_levels))) if coverage_levels else self._coverage_levels

        own_map: Optional[Dict[str, Tuple[float, float]]] = None
        if use_own_print:
            own_map = {
                inst.instrument_id: (obs.spread_bps, obs.age_days)
                for inst in instruments
                if (obs := self._state.sanitized_prints.get(inst.instrument_id)) is not None
            }

        preds = self._state.spread_model.predict_batch(
            instruments=instruments,
            market=self._state.market,
            curve=self._state.curve,
            own_prints_by_id=own_map,
        )

        if max_workers <= 1 or len(instruments) < 16:
            return [self._price_single(inst, pred, levels) for inst, pred in zip(instruments, preds)]

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(self._price_single, instruments, preds, [levels] * len(instruments)))
