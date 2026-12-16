"""NYC public school calendar, encoded as deterministic date flags.

Dates are taken from the official NYC Public Schools calendars for 2025-26 and
2026-27 (as published on schools.nyc.gov and mirrored by nyschoolcalendar.com,
retrieved 2026-12-16). The calendar is public and known in advance, so using it
as a serving feature leaks nothing.

Only citywide no-school dates are modelled. Half-days, parent-teacher
conference evenings and school-specific pro days are kept out: they affect too
few trips and the exact dismissal times vary by school.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

TERMS = [
    (date(2025, 9, 4), date(2026, 6, 26)),
    (date(2026, 9, 10), date(2027, 6, 28)),
]

CLOSURES = {
    # 2025-26
    *pd.date_range("2025-09-23", "2025-09-24").date,
    date(2025, 10, 2),  # Yom Kippur
    date(2025, 10, 13),  # Italian Heritage / Indigenous Peoples' Day
    date(2025, 10, 20),  # Diwali
    date(2025, 11, 4),  # Election Day
    date(2025, 11, 11),  # Veterans Day
    *pd.date_range("2025-11-27", "2025-11-28").date,  # Thanksgiving Recess
    *pd.date_range("2025-12-24", "2026-01-02").date,  # Winter Recess
    date(2026, 1, 19),  # Martin Luther King Jr. Day
    *pd.date_range("2026-02-16", "2026-02-20").date,  # Midwinter Recess
    date(2026, 3, 20),  # Eid al-Fitr
    *pd.date_range("2026-04-02", "2026-04-10").date,  # Spring Recess
    date(2026, 5, 25),  # Memorial Day
    date(2026, 5, 27),  # Eid al-Adha
    date(2026, 6, 4),  # Anniversary / Chancellor Conference Day
    date(2026, 6, 5),  # Clerical Day
    date(2026, 6, 19),  # Juneteenth
    # 2026-27
    date(2026, 9, 21),  # Yom Kippur
    date(2026, 10, 12),  # Italian Heritage / Indigenous Peoples' Day
    date(2026, 11, 3),  # Election Day (remote learning)
    date(2026, 11, 11),  # Veterans Day
    *pd.date_range("2026-11-26", "2026-11-27").date,  # Thanksgiving Recess
    *pd.date_range("2026-12-24", "2027-01-01").date,  # Winter Recess
    date(2027, 1, 18),  # Martin Luther King Jr. Day
    *pd.date_range("2027-02-15", "2027-02-19").date,  # Midwinter Recess
    date(2027, 3, 9),  # Eid al-Fitr
    date(2027, 3, 26),  # Good Friday
    *pd.date_range("2027-04-22", "2027-04-30").date,  # Spring Recess
    date(2027, 5, 17),  # Eid al-Adha
    date(2027, 5, 31),  # Memorial Day
    date(2027, 6, 10),  # Anniversary / Chancellor Conference Day
}


def school_days(start, end):
    """Return (school_day, break_day) sets between two dates inclusive.

    ``school_day`` is a weekday inside a published term that is not closed.
    ``break_day`` is a weekday outside term time or on a published closure;
    weekends are neither school days nor break days (they already have their
    own calendar flags).
    """
    start = pd.Timestamp(start).date()
    end = pd.Timestamp(end).date()
    school, breaks = set(), set()
    day = start
    while day <= end:
        if day.weekday() < 5:
            in_term = any(first <= day <= last for first, last in TERMS)
            if day in CLOSURES:
                breaks.add(day)
            elif in_term:
                school.add(day)
            else:
                breaks.add(day)
        day += timedelta(days=1)
    return school, breaks


def add_school_features(frame):
    """Add is_school_day and is_school_break in place (NY local date)."""
    local = pd.DatetimeIndex(frame.window_start_utc).tz_convert("America/New_York")
    days = local.normalize()
    if len(days):
        school, breaks = school_days(days.min().date(), days.max().date())
    else:
        school, breaks = set(), set()
    codes, unique_days = pd.factorize(days)
    unique_dates = pd.DatetimeIndex(unique_days)
    flags_school = np.array(
        [1 if day in school else 0 for day in unique_dates.date], dtype="int8"
    )
    flags_break = np.array(
        [1 if day in breaks else 0 for day in unique_dates.date], dtype="int8"
    )
    frame["is_school_day"] = flags_school[codes]
    frame["is_school_break"] = flags_break[codes]
    return frame
