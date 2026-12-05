"""Unit and edge-case tests for day-count conventions, schedules, cashflows, and YTM solvers."""

from datetime import date

import numpy as np
import pytest

from illiquid_valuation.cashflows import (
    build_future_cashflows,
    price_instrument_at_spread,
    solve_spread_from_price,
    solve_ytm_from_dirty_price,
)
from illiquid_valuation.daycount import compute_accrued_interest, year_fraction
from illiquid_valuation.schemas import (
    BondStructure,
    DayCountConvention,
    IlliquidInstrument,
    YieldCurvePoint,
)
from illiquid_valuation.yield_curve import NSSYieldCurve


def _sample_curve() -> NSSYieldCurve:
    pts = [
        YieldCurvePoint(tenor_years=0.5, zero_yield=0.065),
        YieldCurvePoint(tenor_years=2.0, zero_yield=0.068),
        YieldCurvePoint(tenor_years=5.0, zero_yield=0.071),
        YieldCurvePoint(tenor_years=10.0, zero_yield=0.073),
    ]
    return NSSYieldCurve.fit(pts)


def test_daycount_conventions_and_leap_year():
    d1 = date(2024, 1, 1)  # 2024 is a leap year
    d2 = date(2025, 1, 1)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(366.0 / 365.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(366.0 / 360.0)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360) == pytest.approx(1.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(1.0)
    assert year_fraction(d1, d1, DayCountConvention.ACT_365F) == 0.0

    with pytest.raises(ValueError):
        year_fraction(d2, d1, DayCountConvention.ACT_365F)


def test_zero_coupon_and_amortizing_cashflows():
    val_date = date(2026, 6, 15)
    zcb = IlliquidInstrument(
        instrument_id="ZCB-1",
        issuer_id="ISS-1",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2029, 6, 15),
        coupon_rate=0.0,
        coupon_frequency=0,
        face_value=100.0,
        structure=BondStructure.ZERO_COUPON,
    )
    cfs, rem, acc = build_future_cashflows(zcb, val_date)
    assert len(cfs) == 1
    assert rem == 100.0
    assert acc == 0.0
    assert cfs[0].total_cf == 100.0

    amort = IlliquidInstrument(
        instrument_id="AMORT-1",
        issuer_id="ISS-1",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2028, 6, 15),
        coupon_rate=0.09,
        coupon_frequency=2,
        face_value=100.0,
        structure=BondStructure.AMORTIZING,
        amortization_periods=4,
    )
    cfs_a, rem_a, _ = build_future_cashflows(amort, val_date)
    assert sum(c.principal_cf for c in cfs_a) == pytest.approx(rem_a, rel=1e-9)
    assert all(c.coupon_cf > 0.0 for c in cfs_a)


def test_accrued_interest_boundary_and_ytm_spread_roundtrip():
    val_date = date(2026, 8, 10)
    bond = IlliquidInstrument(
        instrument_id="BULLET-1",
        issuer_id="ISS-2",
        issue_date=date(2024, 5, 10),
        maturity_date=date(2030, 5, 10),
        coupon_rate=0.085,
        coupon_frequency=2,
        face_value=100.0,
        day_count=DayCountConvention.ACT_365F,
        structure=BondStructure.BULLET,
    )
    acc_on_coupon = compute_accrued_interest(
        date(2026, 5, 10), bond.issue_date, bond.maturity_date, 0.085, 2, 100.0, DayCountConvention.ACT_365F
    )
    assert acc_on_coupon == pytest.approx(0.0, abs=1e-12)

    curve = _sample_curve()
    for target_spread in (-25.0, 120.0, 480.0, 1450.0):
        dirty, clean, accrued = price_instrument_at_spread(bond, val_date, curve, target_spread)
        assert dirty == pytest.approx(clean + accrued, abs=1e-6)
        cfs, _, _ = build_future_cashflows(bond, val_date)
        ytm = solve_ytm_from_dirty_price(cfs, dirty)
        re_pv = sum(c.total_cf * np.exp(-ytm * c.time_years) for c in cfs)
        assert re_pv == pytest.approx(dirty, abs=1e-5)

        recovered_spread = solve_spread_from_price(bond, val_date, curve, clean)
        assert recovered_spread == pytest.approx(target_spread, abs=1e-2)


def test_matured_instrument_rejected():
    bond = IlliquidInstrument(
        instrument_id="MAT-1",
        issuer_id="ISS-3",
        issue_date=date(2020, 1, 1),
        maturity_date=date(2025, 1, 1),
        coupon_rate=0.08,
        coupon_frequency=2,
    )
    with pytest.raises(ValueError):
        build_future_cashflows(bond, date(2026, 1, 1))
