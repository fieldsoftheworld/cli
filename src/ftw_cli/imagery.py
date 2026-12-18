"""Pick and download the two Sentinel-2 scenes FTW models take, using the crop calendar.

Selects scenes as ftw-baselines' ``download_img.py`` does, with rasterio warped reads
in place of odc-stac, dask, and xarray.
"""

from __future__ import annotations

import http.client
import json
import math
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import duckdb

from ftw_cli import cog, vectors
from ftw_cli.areas import USER_AGENT, BBox, envelope
from ftw_cli.errors import (
    NotFoundError,
    NotFoundReason,
    OutputError,
    RemoteError,
    ValidationError,
)
from ftw_cli.extras import needs
from ftw_cli.progress import OnProgress, ProgressEvent, Stage, Unit, started
from ftw_cli.records import Record

if TYPE_CHECKING:
    import numpy as np

CROP_CALENDAR = "https://data.source.coop/ftw/ftw-inference-input/global-crop-calendar/"
SEASON_START = CROP_CALENDAR + "sc-sos-3x3-v2-cog.tiff"
SEASON_END = CROP_CALENDAR + "sc-eos-3x3-v2-cog.tiff"


class Window(StrEnum):
    """Which end of the growing season a scene is for."""

    EARLY = "early"  # season start; planting
    LATE = "late"  # season end; harvest


class Host(StrEnum):
    """The STAC API scenes come from."""

    MSPC = "mspc"  # Planetary Computer, collection sentinel-2-l2a
    EARTHSEARCH = "earthsearch"  # Element 84 Earth Search, collection sentinel-2-c1-l2a

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        raise ValidationError(
            f"unknown host {value!r}; use one of: {', '.join(cls)}",
            param="host",
            expected=tuple(cls),
            actual=value,
        )


HOSTS = {
    Host.MSPC: (
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        "sentinel-2-l2a",
    ),
    Host.EARTHSEARCH: (
        "https://earth-search.aws.element84.com/v1",
        "sentinel-2-c1-l2a",
    ),
}
# Red, green, blue, NIR, in the order the models were trained on.
BANDS = {
    Host.MSPC: ["B04", "B03", "B02", "B08"],
    Host.EARTHSEARCH: ["red", "green", "blue", "nir"],
}
RESOLUTION = 10.0
# GDAL options for the remote band reads, set per call so an importer's own are kept:
# skip directory listings and sidecar probes, and fetch the header in the first
# request (16 KiB holds a Sentinel-2 band COG's header on both hosts).
GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_INGESTED_BYTES_AT_OPEN": 16384,
}
# Scenes with more of the AOI than this outside their footprint are skipped.
MAX_AOI_NODATA = 50.0


@dataclass(frozen=True)
class Scene(Record):
    """A Sentinel-2 L2A scene: its STAC item and how it was picked."""

    id: str
    date: str  # ISO YYYY-MM-DD
    cloud_cover: float
    href: str  # the STAC item's https self href
    host: Host
    target_date: str | None = None  # ISO; the date searched around
    aoi_nodata: float | None = None  # % of the bbox outside the scene's footprint
    window: Window | None = None

    @classmethod
    @needs("imagery")
    def from_href(
        cls, href: str, *, bbox: BBox | None = None, window: Window | None = None
    ) -> Scene:
        """The scene whose STAC item is at the https URL ``href``, from either host.

        ``href`` must be an item in a host's Sentinel-2 collection (see ``HOSTS``),
        ``<api root>/collections/<collection>/items/<id>``; ``host`` is inferred from
        it. ``aoi_nodata`` is computed only when ``bbox`` is given; ``target_date``
        stays ``None``. A bare item id is not accepted: build its URL first.

        Raises ``ValidationError`` before fetching when ``href`` isn't https or isn't
        an item in a known host's Sentinel-2 collection. It is also raised after
        fetching when the host has no item there (404 or 410) or the response isn't a
        STAC item. Raises ``RemoteError`` when the fetch fails for any other reason.
        """
        host = _host_of(href)
        item = _fetch_item(href)
        return cls(
            id=item.id,
            date=item.datetime.date().isoformat(),
            cloud_cover=float(item.properties["eo:cloud_cover"]),
            href=href,
            host=host,
            aoi_nodata=(
                _aoi_nodata(vectors.connect(), item.geometry, bbox) if bbox else None
            ),
            window=window,
        )


def _host_of(href: str) -> Host:
    """The host whose Sentinel-2 collection holds the item at ``href``."""
    if not href.startswith("https://"):
        raise ValidationError(
            f"{href!r} is not an https URL to a STAC item",
            param="href",
            expected="https://...",
            actual=href,
        )
    items = {
        host: f"{root}/collections/{collection}/items/"
        for host, (root, collection) in HOSTS.items()
    }
    for host, prefix in items.items():
        if href.startswith(prefix) and len(href) > len(prefix):
            return host
    raise ValidationError(
        f"{href!r} is not an item in a known host's Sentinel-2 collection; use a URL "
        "under one of: " + ", ".join(items.values()),
        param="href",
        expected=tuple(items.values()),
        actual=href,
    )


def _fetch_item(href: str):
    """The STAC item at ``href``, with a date, a footprint and a cloud cover."""
    import pystac

    request = urllib.request.Request(href, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):  # retrying won't help, so blame the href
            raise ValidationError(
                f"there is no STAC item at {href} (HTTP {e.code})",
                param="href",
                expected="the URL of an existing STAC item",
                actual=href,
            ) from e
        raise RemoteError(f"can't fetch the STAC item {href}: {e}", url=href) from e
    # urllib's other errors are OSErrors. A broken response, such as an
    # IncompleteRead from read(), is an http.client error instead.
    except (OSError, http.client.HTTPException) as e:
        raise RemoteError(f"can't fetch the STAC item {href}: {e}", url=href) from e
    try:
        document = json.loads(body)
        if not (
            isinstance(document, dict)
            and document.get("type") == "Feature"
            and "stac_version" in document
        ):
            raise ValueError("not a GeoJSON Feature with a stac_version")
        item = pystac.Item.from_dict(document)
        if not (item.datetime and item.geometry):
            raise ValueError("no datetime or geometry")
        float(item.properties["eo:cloud_cover"])  # present and numeric
    # JSONDecodeError is a ValueError; pystac's STACTypeError is neither.
    except (ValueError, KeyError, TypeError, pystac.STACTypeError) as e:
        raise ValidationError(
            f"{href} is not a Sentinel-2 STAC item: {e}",
            param="href",
            expected="a STAC item",
            actual=href,
        ) from e
    return item


@needs("imagery")
def find_scenes(
    bbox: BBox,
    year: int,
    *,
    host: Host = Host.MSPC,
    buffer_days: int = 14,
    cloud_cover_max: float = 20.0,
    on_progress: OnProgress | None = None,
) -> list[Scene]:
    """The least cloudy scenes near the start and end of ``year``'s growing season.

    Each is within ``buffer_days`` of the crop calendar's date and covers at least
    half of ``bbox``. Returns ``[early, late]``, each with its ``window`` set.

    Raises ``NotFoundError`` when there is no season or no usable scene. Its
    ``reason`` says which, and for a scene its ``window`` says which end of the
    season. Raises ``ValidationError`` when a search window reaches into the future,
    and ``RemoteError`` when the crop calendar or STAC API fails.
    """
    host = Host(host)
    started(on_progress, Stage.FIND_SCENES)
    return [
        _search(bbox, when, host, buffer_days, cloud_cover_max, window)
        for window, when in zip(Window, _season(bbox, year), strict=True)
    ]


@needs("imagery")
def season_dates(
    bbox: BBox, year: int, *, on_progress: OnProgress | None = None
) -> tuple[date, date]:
    """Start and end of ``year``'s growing season over ``bbox`` from the crop calendar.

    A season that ends before it starts runs into the next year (southern
    hemisphere). Raises ``NotFoundError`` when the calendar has no season there and
    ``RemoteError`` when it can't be read.
    """
    started(on_progress, Stage.SEASON_DATES)
    return _season(bbox, year)


@needs("imagery")
def search_scene(
    bbox: BBox,
    when: date,
    *,
    host: Host = Host.MSPC,
    buffer_days: int = 14,
    cloud_cover_max: float = 20.0,
    on_progress: OnProgress | None = None,
) -> Scene:
    """The least cloudy scene within ``buffer_days`` of ``when`` that covers most of ``bbox``.

    Raises ``NotFoundError`` when no scene qualifies, ``ValidationError`` when the
    window reaches into the future, and ``RemoteError`` when the STAC API fails.
    """
    host = Host(host)
    started(on_progress, Stage.SEARCH_SCENE)
    return _search(bbox, when, host, buffer_days, cloud_cover_max)


def _season(bbox: BBox, year: int) -> tuple[date, date]:
    start, end = _day_of_year(SEASON_START, bbox), _day_of_year(SEASON_END, bbox)
    # A season that ends before it starts runs into the next year (southern hemisphere).
    end_year = year + 1 if end < start else year
    return _from_day(year, start), _from_day(end_year, end)


def _search(
    bbox: BBox,
    when: date,
    host: Host,
    buffer_days: int,
    cloud_cover_max: float,
    window: Window | None = None,
) -> Scene:
    import pystac_client
    from pystac_client.exceptions import APIError

    start, end = when - timedelta(days=buffer_days), when + timedelta(days=buffer_days)
    if end > date.today():
        raise ValidationError(
            f"{start}..{end} reaches into the future; try an earlier year",
            param="when",
            expected=f"on or before {date.today() - timedelta(days=buffer_days)}",
            actual=when,
        )
    url, collection = HOSTS[host]
    try:
        items = (
            pystac_client.Client.open(url)
            .search(
                collections=[collection],
                bbox=list(bbox.bounds),
                datetime=f"{start}T00:00:00Z/{end}T23:59:59Z",
                query={"eo:cloud_cover": {"lt": cloud_cover_max}},
            )
            .item_collection()
        )
    except (APIError, OSError) as e:  # requests' errors are OSErrors
        raise RemoteError(f"{host} STAC search failed: {e}", url=url) from e
    con = vectors.connect()
    scenes = [
        Scene(
            id=item.id,
            date=item.datetime.date().isoformat(),
            cloud_cover=float(item.properties["eo:cloud_cover"]),
            href=href,
            host=host,
            target_date=when.isoformat(),
            aoi_nodata=_aoi_nodata(con, item.geometry, bbox),
            window=window,
        )
        for item in items
        if item.datetime and item.geometry and (href := item.get_self_href())
    ]
    usable = [s for s in scenes if (s.aoi_nodata or 0) <= MAX_AOI_NODATA]
    if not usable:
        raise NotFoundError(
            f"no {host} scene within {buffer_days} days of {when} has under "
            f"{cloud_cover_max}% cloud and covers the area ({len(scenes)} found)",
            reason=NotFoundReason.SCENE,
            window=window,
            found=len(scenes),
            buffer_days=buffer_days,
            cloud_cover_max=cloud_cover_max,
        )
    return min(usable, key=lambda s: s.cloud_cover)


@dataclass(frozen=True)
class DownloadResult(Record):
    """``download_scenes``' COG, the grid it computed, and its scene ids in stack order."""

    path: Path
    width: int
    height: int
    crs: str  # e.g. "EPSG:32615"
    scenes: tuple[str, ...]


@needs("imagery")
def download_scenes(
    scenes: Sequence[Scene],
    bbox: BBox,
    out: Path,
    *,
    on_progress: OnProgress | None = None,
) -> DownloadResult:
    """Stack the RGBN bands of an early and a late scene over ``bbox`` into one uint16 COG at 10 m.

    ``scenes`` must hold exactly one ``Window.EARLY`` and one ``Window.LATE`` scene;
    the early one's bands come first whatever the input order. Each scene is read by
    its own ``host`` (band names, Planetary Computer signing), so the two may come
    from different hosts, and a scene on processing baseline 4.0 or later has its
    +1000 offset removed. The grid is the early scene's UTM zone.

    The bands are read at once on threads, since each is a separate remote COG.
    ``on_progress`` gets a ``download_scenes`` event from the calling thread as each
    band completes.

    Raises ``ValidationError`` for any other set of windows, ``RemoteError`` when an
    item or band can't be read, and ``OutputError`` when ``out`` can't be written.
    """
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds

    ordered = _early_then_late(scenes)
    out = Path(out)
    items = [_item(s) for s in ordered]
    crs = _crs(ordered[0], items[0])
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox.bounds)
    left, bottom = (
        math.floor(left / RESOLUTION) * RESOLUTION,
        math.floor(bottom / RESOLUTION) * RESOLUTION,
    )
    width, height = (
        math.ceil((right - left) / RESOLUTION),
        math.ceil((top - bottom) / RESOLUTION),
    )
    transform = from_origin(left, bottom + height * RESOLUTION, RESOLUTION, RESOLUTION)

    def read(href: str) -> np.ndarray:
        # Options are per thread in rasterio, so each reader sets its own.
        try:
            with (
                rasterio.Env(**GDAL_OPTIONS),
                rasterio.open(href) as src,
                WarpedVRT(
                    src,
                    crs=crs,
                    transform=transform,
                    width=width,
                    height=height,
                    resampling=Resampling.bilinear,
                ) as vrt,
            ):
                return vrt.read(1)
        except rasterio.errors.RasterioError as e:
            raise RemoteError(f"can't read {href}: {e}", url=href) from e

    bands = [
        (scene, item, band)
        for scene, item in zip(ordered, items, strict=True)
        for band in BANDS[scene.host]
    ]
    hrefs = [_band_href(scene, item, band) for scene, item, band in bands]
    with ThreadPoolExecutor(max_workers=len(hrefs)) as pool:
        futures = [pool.submit(read, h) for h in hrefs]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()  # fail fast on the first bad band
            if on_progress:
                on_progress(
                    ProgressEvent(Stage.DOWNLOAD_SCENES, done, len(hrefs), Unit.ITEMS)
                )
        stack = [f.result() for f in futures]
    for i, (_, item, _) in enumerate(bands):
        if _baseline(item) >= 4:
            # Baseline 4.0 added a +1000 offset; the models were trained on baseline 3.
            stack[i] = (stack[i].astype(np.int32) - 1000).clip(min=0).astype(np.uint16)

    latest = max(i.datetime for i in items if i.datetime)
    try:
        cog.write(
            out,
            np.stack(stack),
            {"crs": crs, "transform": transform, "width": width, "height": height},
            tags={"TIFFTAG_DATETIME": latest.strftime("%Y:%m:%d %H:%M:%S")},
            descriptions=tuple(
                f"{band} {item.datetime:%Y-%m-%d}" for _, item, band in bands
            ),
        )
    except (OSError, rasterio.errors.RasterioError) as e:
        raise OutputError(f"can't write {out}: {e}", path=out) from e
    return DownloadResult(out, width, height, crs, tuple(s.id for s in ordered))


def _early_then_late(scenes: Sequence[Scene]) -> list[Scene]:
    windows = [s.window for s in scenes]
    if sorted(windows, key=str) != [Window.EARLY, Window.LATE]:
        raise ValidationError(
            "download_scenes needs exactly one early and one late scene; "
            f"got windows {[str(w) if w else None for w in windows]}",
            param="scenes",
            expected=(Window.EARLY, Window.LATE),
            actual=tuple(windows),
        )
    return sorted(scenes, key=lambda s: s.window != Window.EARLY)


def _item(scene: Scene):
    """The scene's STAC item, signed when its host needs it."""
    import pystac

    host = Host(scene.host)
    try:
        item = pystac.Item.from_file(scene.href)
        if host == Host.MSPC:
            import planetary_computer

            item = planetary_computer.sign(item)
    # requests' errors are OSErrors. Bad JSON is a ValueError. pystac raises KeyError
    # for a missing member and STACTypeError for a document that isn't an item.
    except (OSError, ValueError, KeyError, pystac.STACTypeError) as e:
        raise RemoteError(
            f"can't read the STAC item {scene.href}: {e}", url=scene.href
        ) from e
    return item


def _band_href(scene: Scene, item, band: str) -> str:
    try:
        return item.assets[band].href
    except KeyError as e:
        raise RemoteError(
            f"{scene.host} item {scene.id} has no {band!r} asset", url=scene.href
        ) from e


def _crs(scene: Scene, item) -> str:
    props = item.properties
    epsg = props.get("proj:epsg")
    if epsg is not None:
        return f"EPSG:{epsg}"
    code = props.get("proj:code")
    if code:
        return str(code)
    raise RemoteError(
        f"{scene.host} item {scene.id} has no proj:epsg or proj:code", url=scene.href
    )


def _day_of_year(url: str, bbox: BBox) -> int:
    import numpy as np
    from rasterio.errors import RasterioIOError

    try:
        values = _calendar_days(url, bbox)
    except RasterioIOError as e:
        raise RemoteError(f"can't read the crop calendar {url}: {e}", url=url) from e
    days = values.compressed()
    days = days[(days >= 1) & (days <= 366)]
    if days.size == 0:
        raise NotFoundError(
            f"the crop calendar has no growing season for {bbox}",
            reason=NotFoundReason.SEASON,
        )
    # Circular mean, so a season around new year averages to ~day 1, not ~day 183.
    angles = 2 * np.pi * (days - 1) / 365
    mean = math.atan2(np.sin(angles).mean(), np.cos(angles).mean()) % (2 * np.pi)
    return round(mean * 365 / (2 * np.pi)) + 1


def _calendar_days(url: str, bbox: BBox) -> np.ma.MaskedArray:
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(url) as src:
        window = from_bounds(*bbox.bounds, transform=src.transform)
        values = src.read(
            1,
            window=window.round_offsets().round_lengths(),
            boundless=True,
            masked=True,
        )
        if values.count() == 0:  # bbox smaller than a pixel: sample its center
            row, col = src.index(
                (bbox.xmin + bbox.xmax) / 2, (bbox.ymin + bbox.ymax) / 2
            )
            values = src.read(1, window=((row, row + 1), (col, col + 1)), masked=True)
    return values


def _from_day(year: int, day: int) -> date:
    return date(year, 1, 1) + timedelta(days=min(day, 365) - 1)


def _aoi_nodata(con: duckdb.DuckDBPyConnection, footprint: dict, bbox: BBox) -> float:
    """Percent of ``bbox`` outside the scene's footprint (planar in degrees, fine at AOI scale)."""
    [(covered,)] = con.execute(
        f"""select ST_Area(ST_Intersection(ST_GeomFromGeoJSON(?), {envelope(bbox)}))
                   / ST_Area({envelope(bbox)})""",
        [json.dumps(footprint)],
    ).fetchall()
    return round(100 * (1 - (covered or 0)), 1)


def _baseline(item) -> float:
    props = item.properties
    return float(
        props.get("processing:version") or props.get("s2:processing_baseline") or 0
    )
