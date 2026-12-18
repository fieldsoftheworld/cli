"""Place names to bounding boxes, with OpenStreetMap's Nominatim service.

Nominatim's usage policy allows about one request per second and asks clients to
cache answers. So every match is kept in ``places.json`` in the cache folder, and
a matching name is only sent once. Misses aren't cached, so a typo doesn't stick.
"""

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

from ftw_cli.areas import USER_AGENT, BBox, Place
from ftw_cli.errors import NotFoundError, RemoteError
from ftw_cli.models import cache_dir

SEARCH_URL = "https://nominatim.openstreetmap.org/search"
# Villages geocode to a few hundred meters, which is too small to hold fields.
# They are widened to at least this many km a side.
MIN_SIDE_KM = 5.0


def geocode(query: str) -> Place:
    """The best Nominatim match for ``query``.

    Names that differ only in case or spacing share one cache entry. Raises
    ``NotFoundError`` when nothing matches, and ``RemoteError`` when Nominatim can't
    be reached or sends something other than JSON.
    """
    key = " ".join(query.lower().split())
    path = cache_dir() / "places.json"
    cache = _read_cache(path)
    if key not in cache:
        url = f"{SEARCH_URL}?" + urllib.parse.urlencode(
            {"q": query, "format": "jsonv2", "limit": 1}
        )
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                hits = json.load(response)
        # urllib's errors, timeouts included, are OSErrors. Bad JSON is a ValueError.
        except (OSError, ValueError) as e:
            raise RemoteError(f"can't look up {query!r}: {e}", url=SEARCH_URL) from e
        if not hits:
            raise NotFoundError(f"no place matches {query!r}")
        south, north, west, east = (float(v) for v in hits[0]["boundingbox"])
        cache[key] = {
            "name": hits[0]["display_name"],
            "bbox": [west, south, east, north],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=1))
    hit = cache[key]
    return Place(hit["name"], _widen(*hit["bbox"]))


def _read_cache(path: Path) -> dict:
    """The cached answers, or none if the file is missing or damaged.

    It is only a cache. A damaged one, such as from an interrupted write, is
    replaced on the next lookup.
    """
    try:
        cache = json.loads(path.read_text())
    # ValueError covers bad JSON and bad UTF-8.
    except (FileNotFoundError, ValueError):
        return {}
    return cache if isinstance(cache, dict) else {}


def _widen(xmin: float, ymin: float, xmax: float, ymax: float) -> BBox:
    """The bounds, widened to at least ``MIN_SIDE_KM`` a side.

    It takes bare numbers rather than a ``BBox``, because a place can be a single
    point, and a ``BBox`` can't have zero width.
    """
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half_y = MIN_SIDE_KM / 2 / 111.32
    half_x = half_y / max(math.cos(math.radians(cy)), 0.01)
    return BBox(
        max(-180.0, min(xmin, cx - half_x)),
        max(-90.0, min(ymin, cy - half_y)),
        min(180.0, max(xmax, cx + half_x)),
        min(90.0, max(ymax, cy + half_y)),
    )
