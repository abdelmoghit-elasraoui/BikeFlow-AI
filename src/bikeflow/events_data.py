"""Fetch major-venue sports events from ESPN's public schedule JSON.

Free, keyless, and covers the four venues that dominate Citi Bike event spikes:
Yankee Stadium, Citi Field, Madison Square Garden and Barclays Center. Concerts
and other non-sports events at these venues are not in this feed; the events
CSV schema accepts them if a maintained list is added later.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from .progress import log

VENUES = {
    "Yankee Stadium": (40.8296, -73.9262),
    "Citi Field": (40.7571, -73.8458),
    "Madison Square Garden": (40.7505, -73.9934),
    "Barclays Center": (40.6826, -73.9754),
}
FEEDS = [
    ("baseball/mlb", 10, "Yankee Stadium", (2025, 2026), 3.5),
    ("baseball/mlb", 21, "Citi Field", (2025, 2026), 3.5),
    ("basketball/nba", 18, "Madison Square Garden", (2026, 2027), 3.0),
    ("hockey/nhl", 13, "Madison Square Garden", (2026, 2027), 3.0),
    ("basketball/nba", 17, "Barclays Center", (2026, 2027), 3.0),
]
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/{pathway}/teams/{team}/schedule"


def fetch_espn_events(out_path):
    rows = []
    for pathway, team, venue, seasons, duration_hours in FEEDS:
        for season in seasons:
            url = ESPN_URL.format(pathway=pathway, team=team) + f"?season={season}"
            log(f"Events: ESPN {pathway} team {team} season {season}")
            payload = None
            for attempt in range(4):
                try:
                    request = Request(url, headers={"User-Agent": "BikeFlowAI/0.1 academic"})
                    with urlopen(request, timeout=60) as response:
                        payload = json.load(response)
                    break
                except Exception as error:
                    if attempt == 3:
                        log(f"Events: skipped {pathway} team {team} season {season}: {error}")
                    else:
                        time.sleep(2**attempt)
            if payload is None:
                continue
            count = 0
            for event in payload.get("events", []):
                competition = (event.get("competitions") or [{}])[0]
                name = (competition.get("venue") or {}).get("fullName")
                if name != venue:
                    continue
                try:
                    start = pd.Timestamp(event["date"]).tz_convert("UTC")
                except (KeyError, ValueError):
                    continue
                latitude, longitude = VENUES[venue]
                rows.append(
                    {
                        "venue": venue,
                        "latitude": latitude,
                        "longitude": longitude,
                        "start_utc": start.isoformat(),
                        "end_utc": (start + pd.Timedelta(hours=duration_hours)).isoformat(),
                        "event": event.get("name", ""),
                        "source": pathway,
                    }
                )
                count += 1
            log(f"Events: {venue} {season} -> {count} events")
    frame = pd.DataFrame(rows).drop_duplicates(
        subset=["venue", "start_utc", "event"]
    )
    frame = frame.sort_values("start_utc").reset_index(drop=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    log(f"Events: wrote {len(frame):,} events -> {out_path}")
    return frame
