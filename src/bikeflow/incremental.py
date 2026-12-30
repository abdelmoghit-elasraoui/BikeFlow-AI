"""Incremental target extension: add one new monthly trip archive to an existing build.

Rebuilding 13 months takes ~30 minutes; when a new archive lands, scan only the
new month, copy the previous partitions, and rewrite only the affected month
boundaries. Month spillover rows from the previous build (for example early
November windows created by late-October trips) are preserved when they fall
before the new archive's first timestamp, so no trip is double-counted.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from .gbfs import utc_now
from .progress import log
from .session2 import (
    matched_ids,
    merge_spans,
    scan_month,
    split_day,
    write_month_partition,
)


def extend_targets(
    previous_dir,
    archive,
    mapping_path,
    out_dir,
    month_tag,
):
    previous_dir, out_dir = Path(previous_dir), Path(out_dir)
    archive = Path(archive)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir}; choose a new directory")
    matched = matched_ids(mapping_path)
    log(f"Incremental: starting {month_tag} from {previous_dir}")
    if out_dir != previous_dir:
        shutil.copytree(previous_dir, out_dir)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    log(f"Incremental: scanning {archive.name}")
    evidence, events, spans = scan_month(archive, matched)
    manifest["months"].append(evidence)
    manifest["generated_at"] = utc_now()
    old_spans_frame = pd.read_csv(
        out_dir / "station_spans.csv", dtype={"first_day": str, "last_day": str}
    )
    old_spans = {
        str(row.station_id): (str(row.first_day), str(row.last_day))
        for row in old_spans_frame.itertuples()
    }
    spans = merge_spans([old_spans, spans])
    manifest["stations"] = len(spans)
    global_max = max(last for _, last in spans.values())
    manifest["test_start"] = split_day(global_max)
    pd.DataFrame(
        [{"station_id": s, "first_day": f, "last_day": la} for s, (f, la) in sorted(spans.items())]
    ).to_csv(out_dir / "station_spans.csv", index=False)
    log(f"Incremental: spans {len(spans):,} stations, test_start {manifest['test_start']}")

    # Month archives are disjoint by trip start date, but a trip from the old
    # month can end in the new month. Keep every old nonzero spillover row and
    # sum it with new events on matching (station, window) instead of dropping
    # or double-counting either one.
    log(f"Incremental: archive start {evidence['start_min_utc']}")

    # Month tags present in the new events (the archive's own month plus any
    # next-month spillover from arrivals/returns).
    month_tags = set()
    for frame in events.values():
        if frame.empty:
            continue
        naive = pd.DatetimeIndex(frame.window).tz_convert("UTC").tz_localize(None)
        for code in pd.unique(naive.values.astype("datetime64[M]").astype("int64")):
            month_tags.add((int(code) // 12 + 1970, int(code) % 12 + 1))
    month_tags = sorted(month_tags)
    log(f"Incremental: will rewrite months {month_tags}")

    # The partition being extended is the new archive's own month: previous
    # builds can contain spillover windows in that month created by the prior
    # archive's late trips (e.g. November trips ending on 1 December).
    new_year, new_month = int(str(month_tag)[:4]), int(str(month_tag)[4:6])
    for horizon in (30, 60):
        old_month_dir = (
            previous_dir / f"targets_{horizon}min" / f"year={new_year}" / f"month={new_month:02d}"
        )
        old_dep = old_arr = None
        if old_month_dir.is_dir():
            old = pd.concat(
                [pd.read_parquet(path) for path in sorted(old_month_dir.glob("*.parquet"))],
                ignore_index=True,
            )
            old["window_start_utc"] = pd.to_datetime(old.window_start_utc, utc=True)
            dep_rows = old.loc[old.departures > 0, ["station_id", "window_start_utc", "departures"]]
            arr_rows = old.loc[old.arrivals > 0, ["station_id", "window_start_utc", "arrivals"]]
            old_dep = pd.DataFrame(
                {
                    "station": dep_rows.station_id.astype("string").astype(
                        pd.CategoricalDtype(sorted(matched), ordered=False)
                    ),
                    "window": pd.DatetimeIndex(dep_rows.window_start_utc, tz="UTC"),
                    "n": dep_rows.departures.astype("int32"),
                }
            )
            old_arr = pd.DataFrame(
                {
                    "station": arr_rows.station_id.astype("string").astype(
                        pd.CategoricalDtype(sorted(matched), ordered=False)
                    ),
                    "window": pd.DatetimeIndex(arr_rows.window_start_utc, tz="UTC"),
                    "n": arr_rows.arrivals.astype("int32"),
                }
            )
        for year, month in month_tags:
            part_dir = out_dir / f"targets_{horizon}min" / f"year={year}" / f"month={month:02d}"
            if part_dir.exists():
                shutil.rmtree(part_dir)
            dep_frame = events[(horizon, "dep")]
            arr_frame = events[(horizon, "arr")]
            if year == new_year and month == new_month:
                if old_dep is not None and not old_dep.empty:
                    dep_frame = (
                        pd.concat([old_dep, dep_frame], ignore_index=True)
                        .groupby(["station", "window"], observed=True)
                        .n.sum()
                        .reset_index()
                    )
                    arr_frame = (
                        pd.concat([old_arr, arr_frame], ignore_index=True)
                        .groupby(["station", "window"], observed=True)
                        .n.sum()
                        .reset_index()
                    )
                    dep_frame["n"] = dep_frame.n.astype("int32")
                    arr_frame["n"] = arr_frame.n.astype("int32")
                    dep_frame["window"] = pd.DatetimeIndex(dep_frame.window, tz="UTC")
                    arr_frame["window"] = pd.DatetimeIndex(arr_frame.window, tz="UTC")
            # write_month_partition expects columns station, window, n.
            files = write_month_partition(
                dep_frame, arr_frame, spans, year, month, horizon, part_dir
            )
            log(f"Incremental: wrote {horizon}min {year}-{month:02d} in {files} files")
    # Keep the previous baseline file untouched; refresh manifest metadata.
    manifest["limitations"] = manifest.get("limitations", [])
    extended = list(manifest.get("extended_with") or [])
    if str(month_tag) not in extended:
        extended.append(str(month_tag))
    manifest["extended_with"] = extended
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"Incremental: manifest written to {manifest_path}")
    return manifest
