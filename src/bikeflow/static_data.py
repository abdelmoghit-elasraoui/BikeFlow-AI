"""Static area features for matched stations, built offline from free sources.

Every source is public, keyless and downloaded once on the Mac into
``data/static/sources``; serving only reads the resulting per-station table
stored in model metadata. Nothing here changes over time except events, which
live in their own optional group.

Sources
    PLUTO (NYC Open Data 64uk-42ks)        office floor area, tax-lot grid
    ACS population (Census Reporter)       tract population, 5 counties
    LEHD LODES WAC (Census)                jobs by workplace tract
    TIGER Gazetteer tracts                 tract centroids
    OpenStreetMap via Overpass             subway entrances, parks, universities,
                                           water/coastline geometry

Rings are approximated by including whole tracts whose *centroid* lies within
500 m / 1,000 m of the station. NYC tracts are small, and the approximation is
deliberate: it keeps the build pure numpy/scipy and reproducible without a GIS
stack. Job/LODES and population counts are therefore neighbourhood scale, not
exact catchments.
"""

from __future__ import annotations

import gzip
import json
import ssl
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .features import AREA_FEATURES
from .progress import log

PLUTO_URL = "https://data.cityofnewyork.us/resource/64uk-42ks.json"
PLUTO_COLUMNS = (
    "latitude,longitude,unitsres,unitstotal,officearea,comarea,resarea,landuse"
)
PLUTO_PAGE = 50_000
CENSUS_COUNTIES = ("36061", "36047", "36005", "36081", "36085")
CENSUS_REPORTER = "https://api.censusreporter.org/1.0/data/show/latest"
LODES_URL = "https://lehd.ces.census.gov/data/lodes/LODES8/ny/wac/ny_wac_S000_JT00_2022.csv.gz"
GAZETTEER_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/"
    "2023_gaz_tracts_36.txt"
)
OVERPASS_URLS = (
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)
NYC_BBOX = "40.49,-74.27,40.92,-73.68"
LAT0 = 40.7128
METERS_PER_DEG_LAT = 110_540.0
METERS_PER_DEG_LON = 111_320.0 * np.cos(np.radians(LAT0))


def _request(url, timeout=60, attempts=3, insecure=False):
    last_error = None
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"User-Agent": "BikeFlowAI/0.1 academic"})
            context = ssl._create_unverified_context() if insecure else None
            with urlopen(request, timeout=timeout, context=context) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise last_error


def _request_json(url, **kwargs):
    return json.loads(_request(url, **kwargs))


def _fetch_file(url, path, **kwargs):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _request(url, **kwargs)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return path


# -- downloads -----------------------------------------------------------------
def fetch_pluto(cache_dir):
    cache_dir = Path(cache_dir)
    path = cache_dir / "pluto.csv.gz"
    if path.exists():
        log(f"Static: PLUTO cache {path} ({path.stat().st_size / 1e6:.1f} MB)")
        return path
    log("Static: starting PLUTO download (50k rows per page)")
    rows = []
    offset = 0
    page = 0
    while True:
        url = (
            f"{PLUTO_URL}?$select={PLUTO_COLUMNS}"
            f"&$limit={PLUTO_PAGE}&$offset={offset}&$order=:id"
        )
        payload = _request_json(url, timeout=90, insecure=True)
        if not payload:
            break
        rows.extend(payload)
        page += 1
        log(f"Static: PLUTO page {page} ({len(rows):,} rows so far)")
        if len(payload) < PLUTO_PAGE:
            break
        offset += PLUTO_PAGE
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, compression="gzip")
    log(f"Static: PLUTO saved {len(frame):,} rows -> {path}")
    return path


def fetch_acs(cache_dir):
    cache_dir = Path(cache_dir)
    path = cache_dir / "acs_tracts.csv"
    if path.exists():
        log(f"Static: ACS cache {path}")
        return path
    log("Static: fetching ACS tract population from Census Reporter")
    rows = []
    for number, county in enumerate(CENSUS_COUNTIES, 1):
        url = f"{CENSUS_REPORTER}?table_ids=B01003&geo_ids=140|05000US{county}"
        payload = _request_json(url, timeout=60)
        for geoid, values in payload.get("data", {}).items():
            estimate = values.get("B01003", {}).get("estimate", {}).get("B01003001")
            if estimate is None:
                continue
            rows.append({"tract": geoid.split("US", 1)[1], "population": float(estimate)})
        log(f"Static: ACS county {county} ({number}/{len(CENSUS_COUNTIES)}), {len(rows):,} tracts so far")
    frame = pd.DataFrame(rows).drop_duplicates("tract")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    log(f"Static: ACS saved {len(frame):,} tracts -> {path}")
    return path


def fetch_lodes(cache_dir):
    cache_dir = Path(cache_dir)
    path = cache_dir / "lodes_tracts.csv"
    if path.exists():
        log(f"Static: LODES cache {path}")
        return path
    raw_path = _fetch_file(LODES_URL, cache_dir / "ny_wac_S000_JT00_2022.csv.gz", timeout=120)
    log("Static: LODES scanning NY WAC file")
    frames = []
    read = 0
    for chunk in pd.read_csv(raw_path, usecols=["w_geocode", "C000"], chunksize=250_000):
        chunk["tract"] = chunk.w_geocode.astype(str).str[:11]
        frames.append(chunk.groupby("tract").C000.sum())
        read += len(chunk)
        if len(frames) % 4 == 0:
            log(f"Static: LODES {read:,} blocks scanned")
    totals = pd.concat(frames).groupby(level=0).sum().reset_index(name="jobs")
    path.parent.mkdir(parents=True, exist_ok=True)
    totals.to_csv(path, index=False)
    log(f"Static: LODES saved {len(totals):,} tracts -> {path}")
    return path


def fetch_tract_centroids(cache_dir):
    cache_dir = Path(cache_dir)
    path = cache_dir / "tract_centroids.csv"
    if path.exists() and path.stat().st_size > 20:
        log(f"Static: tract centroids cache {path}")
        return path
    import io

    raw = _request(GAZETTEER_URL, timeout=90).decode("utf-8")
    gazetteer = pd.read_csv(io.StringIO(raw), sep="\t", dtype=str)
    gazetteer.columns = [str(column).strip() for column in gazetteer.columns]
    gazetteer = gazetteer.dropna(subset=["GEOID", "INTPTLAT", "INTPTLONG"])
    gazetteer["GEOID"] = gazetteer.GEOID.astype(str).str.strip()
    gazetteer = gazetteer[gazetteer.GEOID.str[:5].isin(CENSUS_COUNTIES)]
    frame = pd.DataFrame(
        {
            "tract": gazetteer.GEOID.to_numpy(),
            "latitude": pd.to_numeric(gazetteer.INTPTLAT, errors="coerce").to_numpy(),
            "longitude": pd.to_numeric(gazetteer.INTPTLONG, errors="coerce").to_numpy(),
        }
    ).dropna()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    log(f"Static: tract centroids {len(frame):,} NYC tracts -> {path}")
    return path


def _overpass(query, timeout=90):
    last_error = None
    for url in OVERPASS_URLS:
        for attempt in range(2):
            try:
                request = Request(
                    url,
                    data=b"data=" + query.encode("utf-8"),
                    headers={
                        "User-Agent": "BikeFlowAI/0.1 academic",
                        "Content-Type": "application/x-www-form-urlencoded",
                    },
                    method="POST",
                )
                with urlopen(request, timeout=timeout) as response:
                    payload = json.load(response)
                if "elements" in payload:
                    return payload
            except (HTTPError, URLError, TimeoutError, ValueError, OSError) as error:
                last_error = error
                time.sleep(2**attempt)
        log(f"Static: Overpass endpoint failed, trying next ({last_error})")
    raise last_error


def _osm_points(payload):
    rows = []
    for element in payload.get("elements", []):
        lat = element.get("lat")
        lon = element.get("lon")
        if lat is None or lon is None:
            center = element.get("center") or {}
            lat = center.get("lat")
            lon = center.get("lon")
        if lat is None or lon is None:
            continue
        rows.append({"latitude": float(lat), "longitude": float(lon)})
    return rows


def _osm_geometry_points(payload):
    points = []
    for element in payload.get("elements", []):
        geometry = element.get("geometry")
        if geometry:
            points.extend((p["lat"], p["lon"]) for p in geometry if "lat" in p and "lon" in p)
        for member in element.get("members", []):
            geometry = member.get("geometry")
            if geometry:
                points.extend((p["lat"], p["lon"]) for p in geometry if "lat" in p and "lon" in p)
    return points


def fetch_osm(cache_dir):
    cache_dir = Path(cache_dir)
    outputs = {}
    queries = {
        "subway": (
            f'[out:json][timeout:60];node["railway"="subway_entrance"]({NYC_BBOX});out;',
            "points",
        ),
        "parks": (
            f'[out:json][timeout:60];('
            f'way["leisure"="park"]({NYC_BBOX});'
            f'relation["leisure"="park"]({NYC_BBOX}););out center;',
            "points",
        ),
        "universities": (
            f'[out:json][timeout:60];('
            f'nwr["amenity"="university"]({NYC_BBOX});'
            f'nwr["amenity"="college"]({NYC_BBOX}););out center;',
            "points",
        ),
        "water": (
            f'[out:json][timeout:90];('
            f'way["natural"="coastline"]({NYC_BBOX});'
            f'way["natural"="water"]({NYC_BBOX});'
            f'relation["natural"="water"]({NYC_BBOX});'
            f'way["waterway"="riverbank"]({NYC_BBOX}););out geom;',
            "geometry",
        ),
    }
    for name, (query, kind) in queries.items():
        csv_path = cache_dir / f"osm_{name}.csv.gz"
        raw_path = cache_dir / f"osm_{name}.json.gz"
        if csv_path.exists():
            outputs[name] = csv_path
            log(f"Static: OSM {name} cache {csv_path}")
            continue
        if raw_path.exists():
            payload = json.loads(gzip.decompress(raw_path.read_bytes()))
        else:
            log(f"Static: OSM query {name}")
            payload = _overpass(query)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(gzip.compress(json.dumps(payload).encode("utf-8")))
        if kind == "points":
            frame = pd.DataFrame(_osm_points(payload), columns=["latitude", "longitude"])
        else:
            points = _osm_geometry_points(payload)
            frame = pd.DataFrame(points, columns=["latitude", "longitude"])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(csv_path, index=False, compression="gzip")
        log(f"Static: OSM {name} saved {len(frame):,} points -> {csv_path}")
        outputs[name] = csv_path
    return outputs


# -- aggregation ---------------------------------------------------------------
def _project(latitude, longitude):
    return np.column_stack(
        [np.asarray(longitude) * METERS_PER_DEG_LON, np.asarray(latitude) * METERS_PER_DEG_LAT]
    )


def _ring_sums(station_xy, source_xy, values, radius):
    """Sum source values within ``radius`` metres of each station (KD-tree)."""
    tree = cKDTree(source_xy)
    totals = np.zeros(len(station_xy), dtype=np.float64)
    for index, station in enumerate(station_xy):
        neighbours = tree.query_ball_point(station, radius)
        if neighbours:
            totals[index] = float(np.sum(values[neighbours]))
        if (index + 1) % 500 == 0:
            log(f"Static: ring sum {index + 1:,}/{len(station_xy):,} stations")
    return totals


def _nearest_distance(station_xy, source_xy):
    tree = cKDTree(source_xy)
    distances, _ = tree.query(station_xy, k=1)
    return distances


def build_area_features(mapping_path, cache_dir, out_path=None):
    """Compute the static AREA_FEATURES table for every matched station."""
    cache_dir = Path(cache_dir)
    pluto_path = fetch_pluto(cache_dir)
    acs_path = fetch_acs(cache_dir)
    lodes_path = fetch_lodes(cache_dir)
    centroids_path = fetch_tract_centroids(cache_dir)
    osm_paths = fetch_osm(cache_dir)

    mapping = pd.read_csv(Path(mapping_path), dtype="string")
    matched = mapping[mapping.mapping_status == "matched"].copy()
    matched = matched.dropna(subset=["trip_lat_mean", "trip_lon_mean"])
    matched["trip_lat_mean"] = matched.trip_lat_mean.astype(float)
    matched["trip_lon_mean"] = matched.trip_lon_mean.astype(float)
    station_xy = _project(matched.trip_lat_mean, matched.trip_lon_mean)
    log(f"Static: building area features for {len(matched):,} stations")

    centroids = pd.read_csv(centroids_path, dtype={"tract": str})
    acs = pd.read_csv(acs_path, dtype={"tract": str})
    lodes = pd.read_csv(lodes_path, dtype={"tract": str})
    tracts = centroids.merge(acs, on="tract", how="left").merge(lodes, on="tract", how="left")
    tracts["population"] = tracts.population.fillna(0.0)
    tracts["jobs"] = tracts.jobs.fillna(0.0)
    tract_xy = _project(tracts.latitude, tracts.longitude)
    log(f"Static: {len(tracts):,} tracts with centroids")

    features = pd.DataFrame({"station_id": matched.trip_station_id.astype(str).to_numpy()})
    residents_500 = _ring_sums(station_xy, tract_xy, tracts.population.to_numpy(), 500.0)
    residents_1000 = _ring_sums(station_xy, tract_xy, tracts.population.to_numpy(), 1000.0)
    jobs_500 = _ring_sums(station_xy, tract_xy, tracts.jobs.to_numpy(), 500.0)
    jobs_1000 = _ring_sums(station_xy, tract_xy, tracts.jobs.to_numpy(), 1000.0)
    features["residents_500m"] = residents_500.astype("float32")
    features["residents_1000m"] = residents_1000.astype("float32")
    features["jobs_500m"] = jobs_500.astype("float32")
    features["jobs_1000m"] = jobs_1000.astype("float32")
    features["jobs_residents_ratio_500m"] = (
        (jobs_500 + 1.0) / (residents_500 + 1.0)
    ).astype("float32")

    log("Static: PLUTO lots read")
    lots = pd.read_csv(
        pluto_path,
        dtype=str,
        usecols=["latitude", "longitude", "officearea", "unitsres", "resarea"],
        low_memory=False,
    )
    for column in ("latitude", "longitude", "officearea", "unitsres", "resarea"):
        lots[column] = pd.to_numeric(lots[column], errors="coerce")
    lots = lots.dropna(subset=["latitude", "longitude"])
    lot_xy = _project(lots.latitude.to_numpy(), lots.longitude.to_numpy())
    office = lots.officearea.fillna(0).to_numpy(np.float64)
    features["office_sqft_500m"] = _ring_sums(station_xy, lot_xy, office, 500.0).astype("float32")

    def poi(name, feature_name, metric="count", radius=500.0):
        frame = pd.read_csv(osm_paths[name])
        if frame.empty:
            features[feature_name] = np.zeros(len(features), dtype="float32")
            return
        xy = _project(frame.latitude.to_numpy(), frame.longitude.to_numpy())
        if metric == "nearest":
            features[feature_name] = _nearest_distance(station_xy, xy).astype("float32")
        else:
            values = np.ones(len(xy), dtype=np.float64)
            features[feature_name] = _ring_sums(station_xy, xy, values, radius).astype(
                "float32"
            )
        log(f"Static: feature {feature_name} from {len(frame):,} {name} points")

    poi("subway", "subway_entrances_500m")
    poi("parks", "parks_500m")
    poi("universities", "university_500m")
    poi("water", "waterfront_distance_m", metric="nearest")

    missing = [name for name in AREA_FEATURES if name not in features]
    if missing:
        raise ValueError(f"Area feature build missing columns: {missing}")
    features = features[["station_id", *AREA_FEATURES]]
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(out_path, index=False)
        log(f"Static: wrote {len(features):,} rows -> {out_path}")
    return features
