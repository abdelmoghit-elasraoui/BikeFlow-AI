"""One feature definition for training and serving.

Every feature belongs to a named group. Training builds the groups it is asked
for from the cached sources; serving builds the same groups from the live
weather archive and the station context stored in metadata. The column order is
derived from the group list, so a model artifact lists exactly what it needs and
the API cannot silently feed it a different matrix.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .progress import log
from .weather import WEATHER_FEATURES, add_weather_features

CALENDAR_FEATURES = [
    "station_code",
    "weekday",
    "hour",
    "minute_slot",
    "is_weekend",
    "day_of_year",
]
HOLIDAY_FEATURES = ["is_holiday", "is_day_before_holiday", "is_day_after_holiday"]
STATION_FEATURES = ["latitude", "longitude", "neighbours_500m"]
DAYLIGHT_FEATURES = ["sunrise_minute", "sunset_minute", "daylight_minutes", "is_dark"]
SCHOOL_FEATURES = ["is_school_day", "is_school_break"]
AREA_FEATURES = [
    "residents_500m",
    "residents_1000m",
    "jobs_500m",
    "jobs_1000m",
    "jobs_residents_ratio_500m",
    "office_sqft_500m",
    "subway_entrances_500m",
    "parks_500m",
    "waterfront_distance_m",
    "university_500m",
]
EVENT_FEATURES = ["event_within_500m", "event_within_1000m", "event_soon_1000m"]
GROUPS = {
    "calendar": CALENDAR_FEATURES,
    "weather": list(WEATHER_FEATURES),
    "holiday": HOLIDAY_FEATURES,
    "station": STATION_FEATURES,
    "daylight": DAYLIGHT_FEATURES,
    "school": SCHOOL_FEATURES,
    "area": AREA_FEATURES,
    "events": EVENT_FEATURES,
}
ALL_GROUPS = tuple(GROUPS)
NYC_LATITUDE = 40.7128
NYC_LONGITUDE = -74.0060


def feature_columns(groups):
    """Column order for a group list; unknown groups are a hard error."""
    columns = []
    for group in groups:
        if group not in GROUPS:
            raise ValueError(f"Unknown feature group {group!r}; expected one of {ALL_GROUPS}")
        columns.extend(GROUPS[group])
    return columns


def add_calendar(frame):
    """Calendar features derived from UTC instants; no future information."""
    log(f"Features: calendar columns for {len(frame):,} rows")
    local = pd.DatetimeIndex(frame.window_start_utc).tz_convert("America/New_York")
    frame["weekday"] = local.weekday.astype("int8")
    frame["hour"] = local.hour.astype("int8")
    frame["minute_slot"] = (local.hour * 60 + local.minute).astype("int16")
    frame["is_weekend"] = (local.weekday >= 5).astype("int8")
    frame["day_of_year"] = local.dayofyear.astype("int16")
    return frame


def _nth_weekday(year, month, weekday, n):
    day = date(year, month, 1)
    offset = (weekday - day.weekday()) % 7
    return day + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year, month, weekday):
    next_month = date(year + (month == 12), month % 12 + 1, 1)
    day = next_month - timedelta(days=1)
    offset = (day.weekday() - weekday) % 7
    return day - timedelta(days=offset)


def _observed(day):
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def us_holidays(year):
    """Federal holidays as observed in New York.

    A holiday Monday behaves like a Sunday, which is the one day-of-week signal
    the calendar cannot see. School breaks and local observances are not
    included; they need a source we do not have.
    """
    days = [
        _observed(date(year, 1, 1)),  # New Year
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King
        _nth_weekday(year, 2, 0, 3),  # Presidents
        _last_weekday(year, 5, 0),  # Memorial
        _observed(date(year, 6, 19)),  # Juneteenth
        _observed(date(year, 7, 4)),  # Independence
        _nth_weekday(year, 9, 0, 1),  # Labor
        _nth_weekday(year, 10, 0, 2),  # Columbus
        _observed(date(year, 11, 11)),  # Veterans
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),  # Christmas
    ]
    return sorted(set(days))


def holiday_index(years):
    days = sorted({day for year in years for day in us_holidays(year)})
    return pd.DatetimeIndex(pd.to_datetime(days)).tz_localize("America/New_York")


def add_holidays(frame, years=None):
    """Holiday flags by New York local date."""
    local = pd.DatetimeIndex(frame.window_start_utc).tz_convert("America/New_York")
    days = local.normalize()
    if years is None:
        years = range(int(days.min().year), int(days.max().year) + 2)
    holidays = holiday_index(years)
    before = holidays - pd.Timedelta(days=1)
    after = holidays + pd.Timedelta(days=1)
    frame["is_holiday"] = (holidays.get_indexer(days) >= 0).astype("int8")
    frame["is_day_before_holiday"] = (before.get_indexer(days) >= 0).astype("int8")
    frame["is_day_after_holiday"] = (after.get_indexer(days) >= 0).astype("int8")
    log(
        f"Features: holidays {int(frame.is_holiday.sum()):,} windows, "
        f"{len(holidays)} dates from {holidays.min().date()} to {holidays.max().date()}"
    )
    return frame


def add_daylight(frame):
    """Sunrise, sunset and darkness from the timestamp, computed offline.

    NOAA's fractional-year approximation; accurate to a couple of minutes for
    New York, which is all a demand feature needs. The station context keeps
    the actual coordinates, but one city-wide solar curve is enough: the five
    boroughs are within 0.25 degrees of latitude.
    """
    stamps_index = pd.DatetimeIndex(frame.window_start_utc).tz_convert("UTC")
    utc_day = stamps_index.normalize().tz_localize(None)
    day_of_year = stamps_index.dayofyear.to_numpy(np.float64)
    lat = np.radians(NYC_LATITUDE)
    gamma = 2 * np.pi / 365.0 * (day_of_year - 1 + 0.5)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    zenith = np.radians(90.833)
    cos_hour = (np.cos(zenith) - np.sin(lat) * np.sin(decl)) / (np.cos(lat) * np.cos(decl))
    hour_angle = np.degrees(np.arccos(np.clip(cos_hour, -1.0, 1.0)))
    solar_noon_utc_min = 720.0 - 4.0 * NYC_LONGITUDE - eqtime
    sunrise_utc_min = solar_noon_utc_min - 4.0 * hour_angle
    sunset_utc_min = solar_noon_utc_min + 4.0 * hour_angle
    # Build timestamps on the UTC calendar day, then convert to NY clock.
    sunrise = pd.DatetimeIndex(utc_day) + pd.to_timedelta(sunrise_utc_min, unit="m")
    sunset = pd.DatetimeIndex(utc_day) + pd.to_timedelta(sunset_utc_min, unit="m")
    sunrise_local = sunrise.tz_localize("UTC").tz_convert("America/New_York")
    sunset_local = sunset.tz_localize("UTC").tz_convert("America/New_York")
    frame["sunrise_minute"] = (
        (sunrise_local.hour * 60 + sunrise_local.minute).astype("int16").to_numpy()
    )
    frame["sunset_minute"] = (
        (sunset_local.hour * 60 + sunset_local.minute).astype("int16").to_numpy()
    )
    frame["daylight_minutes"] = (sunset - sunrise).total_seconds().to_numpy() / 60.0
    frame["daylight_minutes"] = frame["daylight_minutes"].astype("float32")
    stamps = pd.DatetimeIndex(frame.window_start_utc).tz_convert("UTC").tz_localize(None)
    frame["is_dark"] = ((stamps < sunrise) | (stamps >= sunset)).astype("int8")
    log(f"Features: daylight columns for {len(frame):,} rows")
    return frame


def station_context(mapping_path, min_distance_m=500.0, area_path=None):
    """Coordinates and nearby-station count for every matched trip station.

    A station's level is already in the per-key offset; coordinates matter
    through interactions (rain hurts a park station more than a subway one) and
    through cold start. Neighbour count is a cheap density proxy: stations in
    Midtown are 200m apart, outer-borough ones are not.
    """
    mapping = pd.read_csv(Path(mapping_path), dtype="string")
    matched = mapping[mapping.mapping_status == "matched"].copy()
    matched = matched.dropna(subset=["trip_lat_mean", "trip_lon_mean"])
    matched["trip_lat_mean"] = matched.trip_lat_mean.astype(float)
    matched["trip_lon_mean"] = matched.trip_lon_mean.astype(float)
    latitude = np.radians(matched.trip_lat_mean.to_numpy())
    longitude = np.radians(matched.trip_lon_mean.to_numpy())
    # Haversine, pairwise: 2,130 stations is ~4.5M distances, a few hundred MB
    # at float32 and fast enough to do once per training run.
    dlat = latitude[:, None] - latitude[None, :]
    dlon = longitude[:, None] - longitude[None, :]
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(latitude)[:, None] * np.cos(latitude)[None, :] * np.sin(dlon / 2) ** 2
    )
    distance = 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    neighbours = (distance <= min_distance_m).sum(axis=1) - 1
    context = pd.DataFrame(
        {
            "station_id": matched.trip_station_id.astype(str).to_numpy(),
            "latitude": matched.trip_lat_mean.to_numpy(np.float32),
            "longitude": matched.trip_lon_mean.to_numpy(np.float32),
            "neighbours_500m": neighbours.astype("int16"),
        }
    )
    if area_path is not None:
        area = pd.read_csv(Path(area_path), dtype={"station_id": str})
        area["station_id"] = area.station_id.astype(str)
        context = context.merge(area, on="station_id", how="left")
        for name in AREA_FEATURES:
            if name not in context:
                context[name] = np.nan
            context[name] = pd.to_numeric(context[name], errors="coerce").astype("float32")
    log(f"Features: station context for {len(context):,} stations")
    return context


def _context_positions(frame, context):
    context = context.sort_values("station_code")
    codes = context.station_code.to_numpy(np.int64)
    wanted = frame.station_code.to_numpy(np.int64)
    positions = np.searchsorted(codes, wanted)
    valid = positions < len(codes)
    valid[valid] = codes[positions[valid]] == wanted[valid]
    return context, positions, valid


def add_station_context(frame, context):
    """Assign coordinates and density by station code, in place."""
    context, positions, valid = _context_positions(frame, context)
    for name in STATION_FEATURES:
        values = np.full(len(frame), np.nan, dtype=np.float32)
        source = context[name].to_numpy(np.float32)
        values[valid] = source[positions[valid]]
        frame[name] = values
    if "neighbours_500m" in frame:
        frame["neighbours_500m"] = frame["neighbours_500m"].fillna(0).astype("int16")
    log(f"Features: station context joined, {int((~valid).sum()):,} rows without a match")
    return frame


def add_area_context(frame, context):
    """Assign static area features by station code; unseen stations get NaN."""
    if context is None:
        raise ValueError("The area group needs station context with area columns")
    context, positions, valid = _context_positions(frame, context)
    for name in AREA_FEATURES:
        if name not in context:
            raise ValueError(f"Station context is missing area feature {name!r}")
        values = np.full(len(frame), np.nan, dtype=np.float32)
        source = pd.to_numeric(context[name], errors="coerce").to_numpy(np.float32)
        values[valid] = source[positions[valid]]
        frame[name] = values
    log(f"Features: area context joined, {int((~valid).sum()):,} rows without a match")
    return frame


def _distance_from_point(lat1, lon1, lat2, lon2):
    """Haversine distances in metres from one point to arrays of points."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def add_events(frame, events, context):
    """Add event flags for nearby venues; events need context coordinates."""
    for name in EVENT_FEATURES:
        frame[name] = np.zeros(len(frame), dtype="int8")
    if events is None:
        raise ValueError("The events group needs an events frame")
    if events.empty or frame.empty:
        log("Features: events 0 windows")
        return frame
    if context is None or "latitude" not in context or "longitude" not in context:
        raise ValueError("The events group needs station coordinates in station context")
    required = {"venue", "latitude", "longitude", "start_utc", "end_utc"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Events frame is missing columns {sorted(missing)}")
    events = events.copy()
    events["start_utc"] = pd.to_datetime(events.start_utc, utc=True)
    events["end_utc"] = pd.to_datetime(events.end_utc, utc=True)
    windows_unique = np.sort(frame.window_start_utc.unique())
    window_index = np.searchsorted(windows_unique, frame.window_start_utc.to_numpy())
    context = context.sort_values("station_code")
    codes = context.station_code.to_numpy(np.int64)
    station_codes = frame.station_code.to_numpy(np.int64)
    max_code = int(max(codes.max(initial=0), station_codes.max(initial=0))) + 2
    code_lookup = np.full(max_code, -1, dtype=np.int64)
    code_lookup[codes] = np.arange(len(codes))
    positions = code_lookup[station_codes]
    valid = positions >= 0
    lat = np.nan_to_num(context.latitude.to_numpy(np.float64), nan=0.0)
    lon = np.nan_to_num(context.longitude.to_numpy(np.float64), nan=0.0)
    venues = events.groupby(["venue", "latitude", "longitude"], as_index=False)
    for (venue, vlat, vlon), group in venues:
        # distance from each context station to this venue
        dist = _distance_from_point(vlat, vlon, lat, lon)
        near500 = valid.copy()
        near500[valid] = dist[positions[valid]] <= 500
        near1000 = valid.copy()
        near1000[valid] = dist[positions[valid]] <= 1000
        active = np.zeros(len(windows_unique), dtype=bool)
        soon = np.zeros(len(windows_unique), dtype=bool)
        wins = pd.DatetimeIndex(windows_unique)
        for row in group.itertuples(index=False):
            start = pd.Timestamp(row.start_utc)
            end = pd.Timestamp(row.end_utc)
            active |= (wins >= start - pd.Timedelta(hours=1)) & (wins < end + pd.Timedelta(hours=1))
            soon |= (wins >= start - pd.Timedelta(hours=3)) & (wins < start)
        frame.loc[:, "event_within_500m"] |= (near500 & active[window_index]).astype("int8")
        frame.loc[:, "event_within_1000m"] |= (near1000 & active[window_index]).astype("int8")
        frame.loc[:, "event_soon_1000m"] |= (near1000 & soon[window_index]).astype("int8")
    log(
        f"Features: events {int(frame.event_within_1000m.sum()):,} active rows, "
        f"{events.venue.nunique()} venues"
    )
    return frame


def build(frame, groups, weather=None, context=None, events=None):
    """Apply every requested group, then check the matrix is complete."""
    groups = tuple(groups)
    if "calendar" in groups:
        add_calendar(frame)
    if "weather" in groups:
        if weather is None:
            raise ValueError("The weather group needs a weather frame")
        add_weather_features(frame, weather)
    if "holiday" in groups:
        add_holidays(frame)
    if "station" in groups:
        if context is None:
            raise ValueError("The station group needs station context")
        add_station_context(frame, context)
    if "daylight" in groups:
        add_daylight(frame)
    if "school" in groups:
        from .school_calendar import add_school_features

        add_school_features(frame)
    if "area" in groups:
        add_area_context(frame, context)
    if "events" in groups:
        add_events(frame, events, context)
    missing = [name for name in feature_columns(groups) if name not in frame.columns]
    if missing:
        raise ValueError(f"Feature groups produced no columns for {missing}")
    return frame


EVENT_COLUMNS = ["venue", "latitude", "longitude", "start_utc", "end_utc"]


def load_events(path=None):
    """Load an event schedule CSV, or an empty frame of the right schema."""
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    frame = pd.read_csv(path)
    missing = set(EVENT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Events file is missing columns {sorted(missing)}")
    return frame
