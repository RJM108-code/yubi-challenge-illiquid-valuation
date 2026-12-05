"""Deterministic cash-flow pricing, YTM inversion, risk sensitivities, and OAS option lattice."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq

from illiquid_valuation.daycount import compute_accrued_interest, generate_coupon_schedule, year_fraction
from illiquid_valuation.schemas import BondStructure, IlliquidInstrument, RiskSensitivities
from illiquid_valuation.yield_curve import NSSYieldCurve


@dataclass(frozen=True)
class CashFlowItem:
    payment_date: date
    time_years: float
    coupon_cf: float
    principal_cf: float
    total_cf: float


def build_future_cashflows(
    instrument: IlliquidInstrument,
    valuation_date: date,
) -> Tuple[List[CashFlowItem], float, float]:
    """
    Build future cash-flow schedule strictly after valuation_date.
    Returns (cashflows, remaining_principal, accrued_interest).
    """
    if valuation_date >= instrument.maturity_date:
        raise ValueError(
            f"Instrument {instrument.instrument_id} matured on {instrument.maturity_date} "
            f"<= valuation_date {valuation_date}"
        )

    periods = generate_coupon_schedule(
        instrument.issue_date,
        instrument.maturity_date,
        instrument.coupon_frequency,
    )
    future_periods = [(s, e) for (s, e) in periods if e > valuation_date]
    if not future_periods:
        raise ValueError("No future cash flows remain after valuation_date.")

    n_total = len(periods)
    n_future = len(future_periods)
    face = instrument.face_value

    # Determine principal schedule
    if instrument.structure == BondStructure.AMORTIZING:
        amort_n = instrument.amortization_periods if instrument.amortization_periods > 0 else n_total
        amort_n = max(1, min(amort_n, n_total))
        # Equal principal installments over final `amort_n` periods
        principal_per_period = face / amort_n
        principal_schedule = [0.0] * (n_total - amort_n) + [principal_per_period] * amort_n
    else:
        principal_schedule = [0.0] * (n_total - 1) + [face]

    # Compute remaining principal as of valuation_date
    settled_idx = n_total - n_future
    remaining_principal = face - sum(principal_schedule[:settled_idx])
    remaining_principal = max(remaining_principal, 0.0)

    accrued = compute_accrued_interest(
        valuation_date=valuation_date,
        issue_date=instrument.issue_date,
        maturity_date=instrument.maturity_date,
        coupon_rate=instrument.coupon_rate,
        coupon_frequency=instrument.coupon_frequency,
        remaining_principal=remaining_principal,
        day_count=instrument.day_count,
    )

    items: List[CashFlowItem] = []
    running_principal = remaining_principal
    for idx in range(settled_idx, n_total):
        p_start, p_end = periods[idx]
        prin_cf = principal_schedule[idx]
        accrual_yf = year_fraction(p_start, p_end, instrument.day_count)
        coup_cf = running_principal * instrument.coupon_rate * accrual_yf if instrument.coupon_rate > 0 else 0.0
        t_years = year_fraction(valuation_date, p_end, instrument.day_count)
        items.append(
            CashFlowItem(
                payment_date=p_end,
                time_years=max(t_years, 1e-6),
                coupon_cf=coup_cf,
                principal_cf=prin_cf,
                total_cf=coup_cf + prin_cf,
            )
        )
        running_principal = max(0.0, running_principal - prin_cf)

    return items, remaining_principal, accrued


def _price_cashflows_at_spread(
    cashflows: List[CashFlowItem],
    curve: NSSYieldCurve,
    spread_decimal: float,
) -> float:
    """Discount deterministic cashflows under continuous NSS curve + constant spread."""
    times = np.array([cf.time_years for cf in cashflows], dtype=np.float64)
    amounts = np.array([cf.total_cf for cf in cashflows], dtype=np.float64)
    zero_rates = np.atleast_1d(curve.zero_rate(times))
    total_rates = np.maximum(zero_rates + spread_decimal, -0.25)
    exponents = np.clip(-total_rates * times, -60.0, 20.0)
    return float(np.sum(amounts * np.exp(exponents)))


def _price_option_lattice(
    instrument: IlliquidInstrument,
    valuation_date: date,
    cashflows: List[CashFlowItem],
    curve: NSSYieldCurve,
    spread_decimal: float,
    rate_vol_bps: float,
    n_steps: int = 36,
) -> float:
    """
    Ho-Lee / Hull-White normal short-rate binomial lattice calibrated exactly to NSS zero prices,
    handling callable and puttable embedded options while guaranteeing option dominance bounds:
      V_callable <= V_bullet and V_puttable >= V_bullet.
    """
    bullet_pv = _price_cashflows_at_spread(cashflows, curve, spread_decimal)
    is_callable = instrument.structure == BondStructure.CALLABLE and instrument.call_date is not None
    is_puttable = instrument.structure == BondStructure.PUTTABLE and instrument.put_date is not None
    if not (is_callable or is_puttable):
        return bullet_pv

    # If exercise date already passed or at/after maturity, no active option value remains
    T = cashflows[-1].time_years
    if T <= 1e-4:
        return bullet_pv

    ex_date = instrument.call_date if is_callable else instrument.put_date
    assert ex_date is not None
    if ex_date <= valuation_date:
        t_exercise = 0.0
    else:
        t_exercise = year_fraction(valuation_date, ex_date, instrument.day_count)
    if t_exercise >= T - 1e-4:
        return bullet_pv

    strike_clean = (
        (instrument.call_price if is_callable else instrument.put_price)
        or instrument.face_value
    )
    sigma = max(rate_vol_bps / 10000.0, 1e-5)
    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)

    # Map each cashflow to nearest lattice step >= 1
    cf_by_step = np.zeros(n_steps + 1, dtype=np.float64)
    for cf in cashflows:
        step_idx = int(np.clip(np.round(cf.time_years / dt), 1, n_steps))
        cf_by_step[step_idx] += cf.total_cf

    # Ho-Lee drift calibration so risk-neutral expected discount equals exact curve+spread DF(t_i)
    # Under normal short-rate lattice r_{i,j} = theta_i + (2j - i)*sigma*sqrt(dt):
    # DF_tree(i+1) = sum_j P_{i,j} * exp(-r_{i,j} * dt) -> calibrated exactly via log-ratio
    times_grid = np.linspace(0.0, T, n_steps + 1)
    zero_r = np.atleast_1d(curve.zero_rate(np.maximum(times_grid, 1e-6))) + spread_decimal
    zero_r = np.maximum(zero_r, -0.25)
    target_dfs = np.exp(-zero_r * times_grid)
    target_dfs[0] = 1.0

    # Forward Arrow-Debreu calibration for exact zero-coupon bond matching
    ad_probs = np.array([1.0], dtype=np.float64)
    step_drifts = np.zeros(n_steps, dtype=np.float64)
    for i in range(n_steps):
        j_idx = np.arange(i + 1, dtype=np.float64)
        spread_nodes = (2.0 * j_idx - i) * sigma * sqrt_dt
        # Solve exp(-theta_i * dt) * sum(ad_probs * exp(-spread_nodes * dt)) = target_dfs[i+1]
        base_sum = float(np.sum(ad_probs * np.exp(-np.clip(spread_nodes * dt, -20.0, 20.0))))
        theta_i = -np.log(max(target_dfs[i + 1], 1e-12) / max(base_sum, 1e-12)) / dt
        step_drifts[i] = theta_i

        # Propagate Arrow-Debreu prices to step i+1
        rates_i = theta_i + spread_nodes
        disc_i = np.exp(-np.clip(rates_i * dt, -20.0, 20.0))
        next_ad = np.zeros(i + 2, dtype=np.float64)
        next_ad[:-1] += 0.5 * ad_probs * disc_i
        next_ad[1:] += 0.5 * ad_probs * disc_i
        ad_probs = next_ad

    # Backward induction
    values = np.full(n_steps + 1, cf_by_step[n_steps], dtype=np.float64)
    for i in range(n_steps - 1, -1, -1):
        t_i = i * dt
        j_idx = np.arange(i + 1, dtype=np.float64)
        rates_i = step_drifts[i] + (2.0 * j_idx - i) * sigma * sqrt_dt
        disc_i = np.exp(-np.clip(rates_i * dt, -20.0, 20.0))
        continuation = 0.5 * (values[:-1] + values[1:]) * disc_i

        if t_i >= t_exercise - 0.5 * dt and i > 0:
            # Approximate accrued at node date for clean-strike conversion
            node_date = date.fromordinal(min(instrument.maturity_date.toordinal(), valuation_date.toordinal() + int(round(t_i * 365.25))))
            node_accrued = compute_accrued_interest(
                node_date,
                instrument.issue_date,
                instrument.maturity_date,
                instrument.coupon_rate,
                instrument.coupon_frequency,
                instrument.face_value,
                instrument.day_count,
            )
            exercise_dirty = strike_clean + node_accrued
            if is_callable:
                continuation = np.minimum(continuation, exercise_dirty)
            elif is_puttable:
                continuation = np.maximum(continuation, exercise_dirty)

        values = continuation + cf_by_step[i]

    lattice_pv = float(values[0])
    # Enforce strict theoretical dominance invariants against discrete step quantization
    if is_callable:
        return min(lattice_pv, bullet_pv)
    if is_puttable:
        return max(lattice_pv, bullet_pv)
    return lattice_pv


def price_prepared_at_spread(
    instrument: IlliquidInstrument,
    valuation_date: date,
    cashflows: List[CashFlowItem],
    accrued: float,
    curve: NSSYieldCurve,
    spread_bps: float,
    rate_vol_bps: float = 65.0,
) -> Tuple[float, float]:
    """
    Fast path: price an instrument from a pre-built cashflow schedule.
    Returns (dirty_price, clean_price).
    """
    spread_dec = spread_bps / 10000.0
    dirty = _price_option_lattice(
        instrument=instrument,
        valuation_date=valuation_date,
        cashflows=cashflows,
        curve=curve,
        spread_decimal=spread_dec,
        rate_vol_bps=rate_vol_bps,
    )
    dirty = max(dirty, 1e-6)
    clean = max(dirty - accrued, 1e-6)
    return dirty, clean


def price_instrument_at_spread(
    instrument: IlliquidInstrument,
    valuation_date: date,
    curve: NSSYieldCurve,
    spread_bps: float,
    rate_vol_bps: float = 65.0,
) -> Tuple[float, float, float]:
    """
    Price an instrument at a given spread over the sovereign NSS curve.
    Returns (dirty_price, clean_price, accrued_interest).
    """
    cashflows, _, accrued = build_future_cashflows(instrument, valuation_date)
    dirty, clean = price_prepared_at_spread(
        instrument=instrument,
        valuation_date=valuation_date,
        cashflows=cashflows,
        accrued=accrued,
        curve=curve,
        spread_bps=spread_bps,
        rate_vol_bps=rate_vol_bps,
    )
    return dirty, clean, accrued


def solve_ytm_from_dirty_price(
    cashflows: List[CashFlowItem],
    target_dirty_price: float,
    initial_guess: float = 0.08,
) -> float:
    """Solve continuous-compounded YTM via warm-started Newton-Raphson with bracketed Brent fallback."""
    if target_dirty_price <= 0.0:
        raise ValueError("target_dirty_price must be positive")
    times = np.array([cf.time_years for cf in cashflows], dtype=np.float64)
    amounts = np.array([cf.total_cf for cf in cashflows], dtype=np.float64)

    # Fast warm-started Newton-Raphson (converges in 3-5 steps for monotonic bond cashflows)
    y = float(np.clip(initial_guess, -0.25, 3.0))
    for _ in range(12):
        exps = np.exp(np.clip(-y * times, -60.0, 20.0))
        pvs = amounts * exps
        pv = float(np.sum(pvs))
        err = pv - target_dirty_price
        if abs(err) < 1e-8:
            return y
        deriv = -float(np.sum(times * pvs))
        if abs(deriv) < 1e-12:
            break
        step = np.clip(err / deriv, -0.25, 0.25)
        y = float(np.clip(y - step, -0.80, 15.0))

    def pv_diff(yv: float) -> float:
        exponents = np.clip(-yv * times, -60.0, 20.0)
        return float(np.sum(amounts * np.exp(exponents))) - target_dirty_price

    try:
        return float(brentq(pv_diff, -0.30, 5.0, xtol=1e-9, maxiter=100))
    except ValueError:
        try:
            return float(brentq(pv_diff, -0.80, 15.0, xtol=1e-8, maxiter=150))
        except ValueError:
            total_cf = float(np.sum(amounts))
            avg_t = max(float(np.sum(times * amounts) / max(total_cf, 1e-8)), 1e-3)
            return float(np.log(max(total_cf, 1e-8) / target_dirty_price) / avg_t)


def solve_spread_from_price(
    instrument: IlliquidInstrument,
    valuation_date: date,
    curve: NSSYieldCurve,
    target_clean_price: float,
    rate_vol_bps: float = 65.0,
) -> float:
    """Invert clean price into spread (bps) over the NSS benchmark curve."""
    cashflows, _, accrued = build_future_cashflows(instrument, valuation_date)
    target_dirty = max(target_clean_price + accrued, 1e-4)

    def diff(s_bps: float) -> float:
        dirty, _, _ = price_instrument_at_spread(
            instrument, valuation_date, curve, s_bps, rate_vol_bps=rate_vol_bps
        )
        return dirty - target_dirty

    return float(brentq(diff, -1000.0, 15000.0, xtol=1e-4, maxiter=80))


def compute_risk_sensitivities(
    instrument: IlliquidInstrument,
    valuation_date: date,
    curve: NSSYieldCurve,
    spread_bps: float,
    rate_vol_bps: float = 65.0,
    prepared_cashflows: Tuple[List[CashFlowItem], float] | None = None,
) -> RiskSensitivities:
    """Compute analytical Macaulay/Modified duration & convexity plus finite-difference OAS duration/DV01/CS01."""
    if prepared_cashflows is None:
        cashflows, _, accrued = build_future_cashflows(instrument, valuation_date)
    else:
        cashflows, accrued = prepared_cashflows

    dirty_0, _ = price_prepared_at_spread(
        instrument, valuation_date, cashflows, accrued, curve, spread_bps, rate_vol_bps
    )
    ytm = solve_ytm_from_dirty_price(cashflows, dirty_0)

    times = np.array([cf.time_years for cf in cashflows], dtype=np.float64)
    amounts = np.array([cf.total_cf for cf in cashflows], dtype=np.float64)
    pvs = amounts * np.exp(-np.clip(ytm * times, -60.0, 20.0))
    pv_sum = max(float(np.sum(pvs)), 1e-8)

    mac_dur = float(np.sum(times * pvs) / pv_sum)
    # Under continuous compounding, convert to semi-annual equivalent modified duration
    freq = max(instrument.coupon_frequency, 2)
    mod_dur = mac_dur / (1.0 + ytm / freq) if (1.0 + ytm / freq) > 0.05 else mac_dur
    convexity = float(np.sum((times ** 2) * pvs) / pv_sum)

    # Effective duration & CS01 via central finite difference (+-5 bps)
    bump_bps = 5.0
    p_up, _ = price_prepared_at_spread(
        instrument, valuation_date, cashflows, accrued, curve, spread_bps + bump_bps, rate_vol_bps
    )
    p_dn, _ = price_prepared_at_spread(
        instrument, valuation_date, cashflows, accrued, curve, spread_bps - bump_bps, rate_vol_bps
    )
    eff_dur = float((p_dn - p_up) / (2.0 * dirty_0 * (bump_bps / 10000.0)))
    cs01 = float((p_dn - p_up) / (2.0 * bump_bps)) * (100.0 / instrument.face_value)
    dv01 = eff_dur * dirty_0 * 1e-4 * (100.0 / instrument.face_value)

    return RiskSensitivities(
        modified_duration=mod_dur,
        macaulay_duration=mac_dur,
        effective_duration=max(eff_dur, 0.0),
        convexity=convexity,
        dv01_per_100=max(dv01, 0.0),
        cs01_per_100=max(cs01, 0.0),
    )
