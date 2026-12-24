"""Same-origin live map tile proxy with on-disk caching.

Browsers on the public tunnel had their direct OpenStreetMap tile requests
rejected by the OSM tile policy (403 "Access blocked"). This lightweight proxy
fetches standard OSM raster tiles server-side with an identifying User-Agent,
caches them on disk so repeat views do not hit the upstream volunteer servers,
and serves them same-origin to Leaflet. An alternate upstream can be selected
with ``BIKEFLOW_TILE_UPSTREAM`` (e.g. a mirror) without changing the UI.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

USER_AGENT = (
    "BikeFlowAI/0.1 academic dashboard (+https://github.com/abdelmoghit-elasraoui/BikeFlow-AI)"
)
DEFAULT_UPSTREAMS = (
    "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    "https://a.tile.openstreetmap.fr/osmfr/{z}/{x}/{y}.png",
)
MAX_TILE_BYTES = 2 * 1024 * 1024


class TileError(RuntimeError):
    pass


class TileProxy:
    def __init__(self, cache_dir, upstream=None, timeout=12):
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout
        configured = upstream or os.getenv("BIKEFLOW_TILE_UPSTREAM")
        self.upstreams = (configured,) if configured else DEFAULT_UPSTREAMS
        self._lock = threading.Lock()

    @staticmethod
    def validate(z, x, y):
        z, x, y = int(z), int(x), int(y)
        if not 0 <= z <= 19:
            raise ValueError("Tile zoom must be between 0 and 19")
        limit = 1 << z
        if not (0 <= x < limit and 0 <= y < limit):
            raise ValueError("Tile coordinates are out of range for zoom")
        return z, x, y

    def cache_path(self, z, x, y):
        return self.cache_dir / str(z) / str(x) / f"{y}.png"

    def download(self, url):
        request = Request(
            url, headers={"User-Agent": USER_AGENT, "Accept": "image/png,image/jpeg,image/*"}
        )
        with urlopen(request, timeout=self.timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            data = response.read(MAX_TILE_BYTES + 1)
        if len(data) > MAX_TILE_BYTES or not data:
            raise TileError("Unexpected tile payload size")
        if content_type and not content_type.startswith("image/"):
            raise TileError(f"Unexpected tile content type: {content_type}")
        return data

    def get(self, z, x, y):
        z, x, y = self.validate(z, x, y)
        path = self.cache_path(z, x, y)
        if path.exists() and path.stat().st_size > 0:
            return path.read_bytes()
        last_error = None
        for template in self.upstreams:
            url = template.format(z=z, x=x, y=y)
            try:
                data = self.download(url)
            except (HTTPError, URLError, TimeoutError, OSError, TileError) as error:
                last_error = error
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(data)
            temporary.replace(path)
            return data
        raise TileError(f"All tile upstreams failed: {last_error}")
