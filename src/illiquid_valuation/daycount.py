"""Fixed-income day-count conventions and coupon schedule generation."""

from __future__ import annotations

import calendar
from datetime import date
from typing import List, Tuple

from illiquid_valuation.schemas import DayCountConvention


def _is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def add_months(d: date, months: int) -> date:
    """Add an integer number of calendar months, clamping to end-of-month cleanly."""
    month_idx = d.month - 1 + months
    year = d.year + month_idx // 12
    month = month_idx % 12 + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, last_day))


def year_fraction(start: date, end: date, convention: DayCountConvention) -> float:
    """Compute exact year fraction between two dates under standard ISDA/bond conventions."""
    if end < start:
        raise ValueError(f"end date {end} precedes start date {start}")
    if end == start:
        return 0.0

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.THIRTY_360:
        d1 = min(start.day, 30)
        d2 = 30 if (start.day >= 30 and end.day == 31) else end.day
        return (
            360 * (end.year - start.year)
            + 30 * (end.month - start.month)
            + (d2 - d1)
        ) / 360.0

    if convention == DayCountConvention.ACT_ACT_ISDA:
        if start.year == end.year:
            denom = 366.0 if _is_leap_year(start.year) else 365.0
            return (end - start).days / denom
        total = 0.0
        first_jan_next = date(start.year + 1, 1, 1)
        denom_start = 366.0 if _is_leap_year(start.year) else 365.0
        total += (first_jan_next - start).days / denom_start
        for y in range(start.year + 1, end.year):
            total += 1.0
        jan_end = date(end.year, 1, 1)
        denom_end = 366.0 if _is_leap_year(end.year) else 365.0
        total += (end - jan_end).days / denom_end
        return total

    raise ValueError(f"Unsupported day count convention: {convention}")


def generate_coupon_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int,
) -> List[Tuple[date, date]]:
    """
    Generate backward-rolled coupon accrual periods (period_start, period_end)
    from maturity_date back to issue_date, supporting irregular front stubs.
    """
    if maturity_date <= issue_date:
        raise ValueError("maturity_date must be after issue_date")

    if frequency == 0:
        return [(issue_date, maturity_date)]

    months_step = 12 // frequency
    dates_rev: List[date] = [maturity_date]
    k = 1
    while True:
        prev_d = add_months(maturity_date, -k * months_step)
        if prev_d <= issue_date:
            dates_rev.append(issue_date)
            break
        dates_rev.append(prev_d)
        k += 1

    dates = list(reversed(dates_rev))
    return [(dates[i], dates[i + 1]) for i in range(len(dates) - 1)]


def compute_accrued_interest(
    valuation_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_rate: float,
    coupon_frequency: int,
    remaining_principal: float,
    day_count: DayCountConvention,
) -> float:
    """Compute exact accrued interest as of valuation_date."""
    if coupon_rate <= 0.0 or coupon_frequency == 0 or valuation_date <= issue_date:
        return 0.0
    if valuation_date >= maturity_date:
        return 0.0

    periods = generate_coupon_schedule(issue_date, maturity_date, coupon_frequency)
    for start, end in periods:
        if start <= valuation_date < end:
            accrued_yf = year_fraction(start, valuation_date, day_count)
            return remaining_principal * coupon_rate * accrued_yf
    return 0.0
