"""Hybrid structural-peer + heteroskedastic ensemble spread inference and OOD scoring."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from illiquid_valuation.schemas import (
    BondStructure,
    IlliquidInstrument,
    LiquidityTier,
    MarketSnapshot,
    RatingBucket,
    Seniority,
)
from illiquid_valuation.yield_curve import NSSYieldCurve


_RATING_ORDINAL: Dict[RatingBucket, float] = {
    RatingBucket.AAA: 1.0,
    RatingBucket.AA: 2.0,
    RatingBucket.A: 3.0,
    RatingBucket.BBB: 4.0,
    RatingBucket.BB: 5.0,
    RatingBucket.B_OR_BELOW: 6.0,
}

_SENIORITY_ORDINAL: Dict[Seniority, float] = {
    Seniority.SECURED: 0.0,
    Seniority.SENIOR_UNSECURED: 1.0,
    Seniority.SUBORDINATED: 2.0,
}

_LIQUIDITY_ORDINAL: Dict[LiquidityTier, float] = {
    LiquidityTier.TIER_1_LIQUID: 1.0,
    LiquidityTier.TIER_2_SEMI_LIQUID: 2.0,
    LiquidityTier.TIER_3_ILLIQUID: 3.0,
    LiquidityTier.TIER_4_DISTRESSED_STALE: 4.0,
}

_KNOWN_SECTORS = (
    "Financials",
    "NBFC",
    "Infrastructure",
    "Energy",
    "Manufacturing",
    "Technology",
    "RealEstate",
)

_STRUCTURES = (
    BondStructure.BULLET,
    BondStructure.ZERO_COUPON,
    BondStructure.AMORTIZING,
    BondStructure.CALLABLE,
    BondStructure.PUTTABLE,
)


def extract_feature_vector(
    instrument: IlliquidInstrument,
    market: MarketSnapshot,
    curve: NSSYieldCurve,
) -> np.ndarray:
    """Extract deterministic, fixed-width numerical feature vector with missing-value imputation."""
    val_date = market.valuation_date
    ttm = max((instrument.maturity_date - val_date).days / 365.0, 1e-3)
    log_ttm = float(np.log1p(ttm))

    rating_ord = _RATING_ORDINAL[instrument.rating]
    sen_ord = _SENIORITY_ORDINAL[instrument.seniority]
    liq_ord = _LIQUIDITY_ORDINAL[instrument.liquidity_tier]

    # Impute missing credit ratios using rating-implied sensible structural priors
    lev = instrument.leverage_ratio if instrument.leverage_ratio is not None else (1.2 + 0.85 * rating_ord)
    cov = instrument.interest_coverage if instrument.interest_coverage is not None else max(1.0, 11.0 - 1.5 * rating_ord)

    rf_short = float(curve.zero_rate(0.5))
    rf_long = float(curve.zero_rate(10.0))
    rf_tenor = float(curve.zero_rate(ttm))
    curve_slope = rf_long - rf_short

    feats: List[float] = [
        ttm,
        log_ttm,
        instrument.coupon_rate * 100.0,
        float(instrument.coupon_frequency),
        rating_ord,
        rating_ord ** 2,
        sen_ord,
        liq_ord,
        float(lev),
        float(cov),
        float(np.log1p(instrument.issue_size_mm)),
        float(np.log1p(instrument.days_since_last_trade)),
        float(instrument.dealer_quote_count_30d),
        float(np.log1p(instrument.bid_ask_proxy_bps)),
        rf_tenor * 100.0,
        curve_slope * 100.0,
        market.rate_volatility_bps,
        market.macro_credit_regime_index,
        market.vix_proxy,
        rating_ord * market.macro_credit_regime_index,
    ]

    for sec in _KNOWN_SECTORS:
        feats.append(1.0 if instrument.sector.lower() == sec.lower() else 0.0)
    feats.append(1.0 if instrument.sector.lower() not in {s.lower() for s in _KNOWN_SECTORS} else 0.0)

    for st in _STRUCTURES:
        feats.append(1.0 if instrument.structure == st else 0.0)

    return np.asarray(feats, dtype=np.float64)


@dataclass(frozen=True)
class SpreadPrediction:
    point_spread_bps: float
    epistemic_std_bps: float
    aleatoric_std_bps: float
    staleness_std_bps: float
    total_scale_bps: float
    mahalanobis_ood_distance: float
    peer_weight: float
    own_print_weight: float


@dataclass(frozen=True)
class FittedSpreadModel:
    """Immutable fitted hybrid spread and heteroskedastic uncertainty model."""

    scaler: StandardScaler
    ridge_model: Ridge
    gbm_mean: GradientBoostingRegressor
    gbm_q16: GradientBoostingRegressor
    gbm_q84: GradientBoostingRegressor
    maha_mean: np.ndarray
    maha_prec: np.ndarray
    maha_median_dist: float
    peer_features_scaled: np.ndarray
    peer_spreads: np.ndarray
    peer_ratings: np.ndarray
    blend_alpha_ridge: float
    residual_scale_floor_bps: float

    def _raw_ml_components(self, X_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_scaled = self.scaler.transform(X_raw)
        pred_ridge = self.ridge_model.predict(X_scaled)
        pred_gbm = self.gbm_mean.predict(X_raw)
        pred_ml = self.blend_alpha_ridge * pred_ridge + (1.0 - self.blend_alpha_ridge) * pred_gbm

        q16 = self.gbm_q16.predict(X_raw)
        q84 = self.gbm_q84.predict(X_raw)
        quant_std = np.maximum((q84 - q16) / 2.0, self.residual_scale_floor_bps)
        disagreement_std = np.abs(pred_ridge - pred_gbm) * 0.65

        # Mahalanobis distance in standardized feature space
        diff = X_scaled - self.maha_mean
        maha_sq = np.einsum("ij,jk,ik->i", diff, self.maha_prec, diff)
        maha_dist = np.sqrt(np.maximum(maha_sq, 0.0))

        return pred_ml, quant_std, disagreement_std, maha_dist

    def _peer_kernel_estimate(self, X_scaled: np.ndarray, ratings_ord: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Nadaraya-Watson comparable-bond kernel estimate and local peer dispersion."""
        if len(self.peer_spreads) == 0:
            return np.zeros(len(X_scaled)), np.full(len(X_scaled), 50.0)

        # Pairwise squared Euclidean distance in standardized space + strong rating penalty
        diff = X_scaled[:, None, :] - self.peer_features_scaled[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=2)
        rating_diff = np.abs(ratings_ord[:, None] - self.peer_ratings[None, :])
        dist_sq = dist_sq + 4.0 * (rating_diff ** 2)

        bandwidth = max(float(X_scaled.shape[1]) * 0.55, 4.0)
        logits = -0.5 * dist_sq / bandwidth
        logits -= np.max(logits, axis=1, keepdims=True)
        weights = np.exp(logits)
        w_sum = np.sum(weights, axis=1, keepdims=True)
        norm_w = weights / np.maximum(w_sum, 1e-12)

        peer_mean = norm_w @ self.peer_spreads
        peer_var = np.sum(norm_w * ((self.peer_spreads[None, :] - peer_mean[:, None]) ** 2), axis=1)
        peer_std = np.sqrt(np.maximum(peer_var, 0.0))
        return peer_mean, peer_std

    def predict_batch(
        self,
        instruments: List[IlliquidInstrument],
        market: MarketSnapshot,
        curve: NSSYieldCurve,
        own_prints_by_id: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> List[SpreadPrediction]:
        """
        Predict point spread and decomposed epistemic/aleatoric/staleness uncertainty.
        own_prints_by_id maps instrument_id -> (observed_spread_bps, age_days).
        """
        X_raw = np.vstack([extract_feature_vector(inst, market, curve) for inst in instruments])
        X_scaled = self.scaler.transform(X_raw)
        ratings_ord = np.array([_RATING_ORDINAL[inst.rating] for inst in instruments], dtype=np.float64)

        pred_ml, quant_std, disagreement_std, maha_dist = self._raw_ml_components(X_raw)
        peer_mean, peer_std = self._peer_kernel_estimate(X_scaled, ratings_ord)

        # Structural prior blends ML ensemble (75%) and local comparable kernel (25%)
        prior_spread = 0.75 * pred_ml + 0.25 * peer_mean

        results: List[SpreadPrediction] = []
        for i, inst in enumerate(instruments):
            # OOD inflation factor increases smoothly when Mahalanobis distance exceeds calibration median
            ood_excess = max(0.0, float(maha_dist[i]) - self.maha_median_dist)
            ood_factor = float(np.sqrt(1.0 + 0.18 * (ood_excess ** 2)))

            epistemic = float(
                np.sqrt(disagreement_std[i] ** 2 + (0.25 * peer_std[i]) ** 2) * ood_factor
            )
            aleatoric = float(
                np.sqrt(quant_std[i] ** 2 + (0.30 * inst.bid_ask_proxy_bps) ** 2)
            )

            # Staleness diffusion: brownian spread variance sigma_diff^2 * (age_days / 252)
            # Uses actual print age if own print is supplied, else instrument.days_since_last_trade
            own_info = own_prints_by_id.get(inst.instrument_id) if own_prints_by_id else None
            effective_age = own_info[1] if own_info is not None else inst.days_since_last_trade
            daily_vol_bps = max(aleatoric * 0.28, 8.0) * (1.0 + 0.15 * max(market.macro_credit_regime_index, 0.0))
            staleness_std = float(daily_vol_bps * np.sqrt(max(effective_age, 0.0) / 30.0))

            # Kalman / precision-weighted fusion if instrument has its own sanitized print
            prior_var = max(epistemic ** 2 + aleatoric ** 2, 25.0)
            if own_info is not None:
                own_spread, own_age = own_info
                # Observation variance grows with staleness and quote microstructure noise
                obs_var = max((0.25 * inst.bid_ask_proxy_bps) ** 2 + (daily_vol_bps ** 2) * (own_age / 30.0), 9.0)
                k_own = prior_var / (prior_var + obs_var)
                k_prior = 1.0 - k_own
                fused_spread = k_prior * float(prior_spread[i]) + k_own * float(own_spread)
                posterior_aleatoric = float(np.sqrt(k_prior * prior_var + (k_own ** 2) * obs_var))
                # Ensure total scale still reflects staleness risk cleanly
                total_scale = float(np.sqrt(posterior_aleatoric ** 2 + (0.35 * staleness_std) ** 2 + (0.4 * epistemic) ** 2))
                own_w = float(k_own)
                peer_w = float(k_prior)
            else:
                fused_spread = float(prior_spread[i])
                total_scale = float(np.sqrt(epistemic ** 2 + aleatoric ** 2 + (0.55 * staleness_std) ** 2))
                own_w = 0.0
                peer_w = 1.0

            total_scale = max(total_scale, self.residual_scale_floor_bps)
            results.append(
                SpreadPrediction(
                    point_spread_bps=float(fused_spread),
                    epistemic_std_bps=epistemic,
                    aleatoric_std_bps=aleatoric,
                    staleness_std_bps=staleness_std,
                    total_scale_bps=total_scale,
                    mahalanobis_ood_distance=float(maha_dist[i]),
                    peer_weight=peer_w,
                    own_print_weight=own_w,
                )
            )
        return results


def fit_spread_model(
    instruments: List[IlliquidInstrument],
    spreads_bps: np.ndarray,
    market: MarketSnapshot,
    curve: NSSYieldCurve,
    sample_weights: Optional[np.ndarray] = None,
    seed: int = 42,
) -> FittedSpreadModel:
    """Fit hybrid Ridge + GBDT + Quantile GBDT + Mahalanobis OOD + Peer Kernel model."""
    if len(instruments) < 15:
        raise ValueError("Need at least 15 labeled observations to fit spread model.")

    X_raw = np.vstack([extract_feature_vector(inst, market, curve) for inst in instruments])
    y = np.asarray(spreads_bps, dtype=np.float64)
    w = np.ones(len(y), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    ridge = Ridge(alpha=5.0, random_state=seed)
    ridge.fit(X_scaled, y, sample_weight=w)

    common_gbm_kwargs = dict(
        n_estimators=85,
        max_depth=3,
        learning_rate=0.07,
        subsample=0.85,
        min_samples_leaf=max(4, min(12, len(y) // 18)),
        random_state=seed,
    )
    gbm_mean = GradientBoostingRegressor(loss="squared_error", **common_gbm_kwargs)
    gbm_mean.fit(X_raw, y, sample_weight=w)

    gbm_q16 = GradientBoostingRegressor(loss="quantile", alpha=0.16, **common_gbm_kwargs)
    gbm_q16.fit(X_raw, y, sample_weight=w)

    gbm_q84 = GradientBoostingRegressor(loss="quantile", alpha=0.84, **common_gbm_kwargs)
    gbm_q84.fit(X_raw, y, sample_weight=w)

    # Regularized covariance for Mahalanobis OOD detection
    mean_vec = np.mean(X_scaled, axis=0)
    cov = np.cov(X_scaled, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    reg_cov = cov + 0.15 * np.eye(cov.shape[0])
    prec = np.linalg.pinv(reg_cov)
    diff = X_scaled - mean_vec
    maha_sq = np.einsum("ij,jk,ik->i", diff, prec, diff)
    maha_median = float(np.median(np.sqrt(np.maximum(maha_sq, 0.0))))

    ratings_ord = np.array([_RATING_ORDINAL[inst.rating] for inst in instruments], dtype=np.float64)

    return FittedSpreadModel(
        scaler=scaler,
        ridge_model=ridge,
        gbm_mean=gbm_mean,
        gbm_q16=gbm_q16,
        gbm_q84=gbm_q84,
        maha_mean=mean_vec,
        maha_prec=prec,
        maha_median_dist=maha_median,
        peer_features_scaled=X_scaled.copy(),
        peer_spreads=y.copy(),
        peer_ratings=ratings_ord,
        blend_alpha_ridge=0.22,
        residual_scale_floor_bps=8.0,
    )
