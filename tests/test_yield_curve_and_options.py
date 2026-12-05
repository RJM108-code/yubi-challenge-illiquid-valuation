"""Tests for dynamic NSS curve fitting and embedded call/put option lattice invariants."""

from datetime import date

import pytest

from illiquid_valuation.cashflows import price_instrument_at_spread
from illiquid_valuation.schemas import BondStructure, IlliquidInstrument, YieldCurvePoint
from illiquid_valuation.yield_curve import NSSYieldCurve


@pytest.mark.parametrize(
    "yields",
    [
        [0.062, 0.064, 0.067, 0.070, 0.073, 0.075],  # Normal upward-sloping
        [0.076, 0.074, 0.069, 0.065, 0.064, 0.065],  # Inverted
        [0.068, 0.068, 0.068, 0.068, 0.068, 0.068],  # Flat
    ],
)
def test_nss_curve_dynamic_fit_accuracy(yields):
    tenors = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    pts = [YieldCurvePoint(tenor_years=t, zero_yield=y) for t, y in zip(tenors, yields)]
    curve = NSSYieldCurve.fit(pts)
    assert curve.rmse_bps < 4.0
    for t in tenors:
        df = curve.discount_factor(t)
        assert 0.0 < df <= 1.0


def test_callable_and_puttable_dominance_bounds():
    val_date = date(2026, 11, 15)
    pts = [
        YieldCurvePoint(tenor_years=0.5, zero_yield=0.065),
        YieldCurvePoint(tenor_years=2.0, zero_yield=0.068),
        YieldCurvePoint(tenor_years=5.0, zero_yield=0.071),
        YieldCurvePoint(tenor_years=10.0, zero_yield=0.073),
    ]
    curve = NSSYieldCurve.fit(pts)

    common = dict(
        issuer_id="ISS-OPT",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2031, 1, 15),
        coupon_rate=0.095,
        coupon_frequency=2,
        face_value=100.0,
    )
    bullet = IlliquidInstrument(instrument_id="OPT-BULLET", structure=BondStructure.BULLET, **common)
    callable_b = IlliquidInstrument(
        instrument_id="OPT-CALL",
        structure=BondStructure.CALLABLE,
        call_date=date(2028, 1, 15),
        call_price=101.0,
        **common,
    )
    puttable_b = IlliquidInstrument(
        instrument_id="OPT-PUT",
        structure=BondStructure.PUTTABLE,
        put_date=date(2028, 1, 15),
        put_price=99.5,
        **common,
    )

    for spread_bps in (-50.0, 80.0, 250.0, 600.0):
        p_bul, _, _ = price_instrument_at_spread(bullet, val_date, curve, spread_bps, rate_vol_bps=85.0)
        p_cal, _, _ = price_instrument_at_spread(callable_b, val_date, curve, spread_bps, rate_vol_bps=85.0)
        p_put, _, _ = price_instrument_at_spread(puttable_b, val_date, curve, spread_bps, rate_vol_bps=85.0)

        assert p_cal <= p_bul + 1e-9
        assert p_put >= p_bul - 1e-9

    # Zero-volatility limit on low-coupon callable far out of the money matches bullet closely
    low_cpn_call = IlliquidInstrument(
        instrument_id="OPT-CALL-LOW",
        issuer_id="ISS-OPT",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2031, 1, 15),
        coupon_rate=0.04,
        coupon_frequency=2,
        face_value=100.0,
        structure=BondStructure.CALLABLE,
        call_date=date(2028, 1, 15),
        call_price=105.0,
    )
    low_cpn_bul = low_cpn_call.model_copy(update={"structure": BondStructure.BULLET, "call_date": None, "call_price": None})
    p1, _, _ = price_instrument_at_spread(low_cpn_bul, val_date, curve, 150.0, rate_vol_bps=0.1)
    p2, _, _ = price_instrument_at_spread(low_cpn_call, val_date, curve, 150.0, rate_vol_bps=0.1)
    assert p1 == pytest.approx(p2, abs=1e-2)
