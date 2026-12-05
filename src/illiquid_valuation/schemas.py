"""Domain schemas and validation boundaries for fixed-income valuation and calibration."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DayCountConvention(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"


class BondStructure(str, Enum):
    BULLET = "bullet"
    ZERO_COUPON = "zero_coupon"
    AMORTIZING = "amortizing"
    CALLABLE = "callable"
    PUTTABLE = "puttable"


class Seniority(str, Enum):
    SECURED = "secured"
    SENIOR_UNSECURED = "senior_unsecured"
    SUBORDINATED = "subordinated"


class RatingBucket(str, Enum):
    AAA = "AAA"
    AA = "AA"
    A = "A"
    BBB = "BBB"
    BB = "BB"
    B_OR_BELOW = "B_OR_BELOW"


class LiquidityTier(str, Enum):
    TIER_1_LIQUID = "tier_1_liquid"
    TIER_2_SEMI_LIQUID = "tier_2_semi_liquid"
    TIER_3_ILLIQUID = "tier_3_illiquid"
    TIER_4_DISTRESSED_STALE = "tier_4_distressed_stale"


class VenueType(str, Enum):
    EXCHANGE_TRADE = "exchange_trade"
    CONFIRMED_RFQ = "confirmed_rfq"
    DEALER_QUOTE = "dealer_quote"
    INTERNAL_MARK = "internal_mark"


class YieldCurvePoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenor_years: float = Field(..., gt=0.0, le=50.0)
    zero_yield: float = Field(..., ge=-0.10, le=1.0)


class ObservablePrint(BaseModel):
    """Historical or indicative market observation (trade print or dealer quote)."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    issuer_id: str
    quote_date: date
    observed_clean_price: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    observed_yield: Optional[float] = Field(default=None, ge=-0.15, le=3.0)
    observed_spread_bps: Optional[float] = Field(default=None, ge=-500.0, le=15000.0)
    bid_price: Optional[float] = Field(default=None)
    ask_price: Optional[float] = Field(default=None)
    trade_size_mm: float = Field(default=1.0, ge=0.0)
    venue: VenueType = VenueType.DEALER_QUOTE

    @model_validator(mode="after")
    def _validate_at_least_one_observable(self) -> "ObservablePrint":
        if (
            self.observed_clean_price is None
            and self.observed_yield is None
            and self.observed_spread_bps is None
            and (self.bid_price is None or self.ask_price is None)
        ):
            raise ValueError("ObservablePrint must provide price, yield, spread, or bid/ask.")
        return self


class IlliquidInstrument(BaseModel):
    """Complete fixed-income instrument specification for point valuation and interval calibration."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    issuer_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(..., ge=0.0, le=0.50)
    coupon_frequency: int = Field(default=2, ge=0, le=12)
    face_value: float = Field(default=100.0, gt=0.0)
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    structure: BondStructure = BondStructure.BULLET
    seniority: Seniority = Seniority.SENIOR_UNSECURED
    rating: RatingBucket = RatingBucket.A
    sector: str = Field(default="Financials")
    liquidity_tier: LiquidityTier = LiquidityTier.TIER_3_ILLIQUID

    # Optional structural & embedded option terms
    amortization_periods: int = Field(default=0, ge=0)
    call_date: Optional[date] = None
    call_price: Optional[float] = Field(default=None, gt=0.0)
    put_date: Optional[date] = None
    put_price: Optional[float] = Field(default=None, gt=0.0)

    # Credit & liquidity covariates (supports missing values via defaults/imputation)
    leverage_ratio: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    interest_coverage: Optional[float] = Field(default=None, ge=-10.0, le=100.0)
    issue_size_mm: float = Field(default=250.0, gt=0.0)
    days_since_last_trade: float = Field(default=30.0, ge=0.0)
    dealer_quote_count_30d: int = Field(default=2, ge=0)
    bid_ask_proxy_bps: float = Field(default=45.0, ge=0.0, le=5000.0)

    @model_validator(mode="after")
    def _validate_dates_and_structure(self) -> "IlliquidInstrument":
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.structure == BondStructure.ZERO_COUPON and self.coupon_rate > 0.0:
            raise ValueError("Zero-coupon bond must have coupon_rate == 0.0")
        if self.structure != BondStructure.ZERO_COUPON and self.coupon_frequency == 0 and self.coupon_rate > 0.0:
            raise ValueError("Coupon-bearing bond requires coupon_frequency in {1, 2, 4, 12}")
        if self.coupon_frequency not in {0, 1, 2, 4, 12}:
            raise ValueError("coupon_frequency must be 0, 1, 2, 4, or 12")
        if self.call_date is not None and (self.call_date <= self.issue_date or self.call_date >= self.maturity_date):
            raise ValueError("call_date must lie strictly between issue_date and maturity_date")
        if self.put_date is not None and (self.put_date <= self.issue_date or self.put_date >= self.maturity_date):
            raise ValueError("put_date must lie strictly between issue_date and maturity_date")
        return self


class MarketSnapshot(BaseModel):
    """Point-in-time market state containing sovereign curve and macro indicators."""

    model_config = ConfigDict(frozen=True)

    valuation_date: date
    sovereign_curve: List[YieldCurvePoint] = Field(..., min_length=3)
    rate_volatility_bps: float = Field(default=65.0, gt=0.0, le=500.0)
    macro_credit_regime_index: float = Field(default=0.0, ge=-5.0, le=10.0)
    vix_proxy: float = Field(default=16.0, ge=5.0, le=120.0)


class ConfidenceInterval(BaseModel):
    model_config = ConfigDict(frozen=True)

    coverage_level: float = Field(..., gt=0.0, lt=1.0)
    spread_low_bps: float
    spread_high_bps: float
    dirty_price_low: float
    dirty_price_high: float
    clean_price_low: float
    clean_price_high: float
    yield_low: float
    yield_high: float


class UncertaintyBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True)

    epistemic_std_bps: float = Field(..., ge=0.0)
    aleatoric_std_bps: float = Field(..., ge=0.0)
    staleness_std_bps: float = Field(..., ge=0.0)
    total_scale_bps: float = Field(..., gt=0.0)
    mahalanobis_ood_distance: float = Field(..., ge=0.0)
    peer_weight: float = Field(..., ge=0.0, le=1.0)
    own_print_weight: float = Field(..., ge=0.0, le=1.0)
    effective_calibration_n: float = Field(..., ge=0.0)


class RiskSensitivities(BaseModel):
    model_config = ConfigDict(frozen=True)

    modified_duration: float
    macaulay_duration: float
    effective_duration: float
    convexity: float
    dv01_per_100: float
    cs01_per_100: float


class ValuationOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    instrument_id: str
    valuation_date: date
    point_spread_bps: float
    point_ytm: float
    point_clean_price: float
    point_dirty_price: float
    accrued_interest: float
    benchmark_zero_yield: float
    risk: RiskSensitivities
    uncertainty: UncertaintyBreakdown
    intervals: Dict[str, ConfidenceInterval]
    flags: List[str] = Field(default_factory=list)


class CalibrationLevelMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    nominal_coverage: float
    empirical_coverage: float
    coverage_gap: float
    mean_width_bps: float
    median_width_bps: float
    mean_price_width: float
    winkler_interval_score_bps: float


class CalibrationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_samples: int
    regime_name: str
    point_mae_bps: float
    point_rmse_bps: float
    point_mae_price: float
    expected_calibration_error: float
    crps_bps: float
    levels: List[CalibrationLevelMetrics]
    stratified_90_coverage: Dict[str, float]
