"""FTW Global Data 2nd Edition on Source Coop, queried in place with DuckDB."""

import functools
import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import duckdb

from ftw_cli import fiboa, match, vectors
from ftw_cli.areas import BBox, envelope, overlaps
from ftw_cli.errors import NotFoundError, RemoteError, ValidationError
from ftw_cli.vectors import NO_FILTERS, Filters

BASE_URL = "https://data.source.coop/ftw/global-data-2e"
VECTOR_INDEX = f"{BASE_URL}/index/vector.parquet"
YEARS = re.compile(r"^\d{4}(\.\.\d{4}|(,\d{4})*)$")


def _remote[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Raise ``RemoteError`` when DuckDB can't read the 2nd Edition.

    Every file these functions read is remote, so any I/O error while reading is the
    host's or the network's. Errors in our own SQL are not I/O errors and pass through.
    """

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except duckdb.IOException as e:
            raise RemoteError(
                f"can't read the FTW 2nd Edition: {e}", url=BASE_URL
            ) from e

    return wrapper


@_remote
def info(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Per-year totals from the vector index."""
    return _records(
        con.execute(
            f"""
            select year, count(*) as files, sum(n_parcels) as parcels,
                   round(sum(area_km2)) as area_km2, round(sum(size_bytes) / 1e9, 1) as size_gb
            from {vectors.quote(VECTOR_INDEX)} group by year order by year
            """
        )
    )


@_remote
def years(con: duckdb.DuckDBPyConnection) -> list[int]:
    query = f"select distinct year from {vectors.quote(VECTOR_INDEX)} order by year"
    return [y for (y,) in con.execute(query).fetchall()]


def hrefs(con: duckdb.DuckDBPyConnection, bbox: BBox, year: int) -> list[str]:
    """The partition files a query over ``bbox`` and ``year`` reads."""
    query = f"select href from {vectors.quote(VECTOR_INDEX)} where year = ? and {overlaps(bbox)}"
    return [h for (h,) in con.execute(query, [year]).fetchall()]


# Size classes in hectares, as (key suffix, lower bound, upper bound).
SIZE_CLASSES = (
    ("lt_1ha", 0, 1),
    ("1_10ha", 1, 10),
    ("10_100ha", 10, 100),
    ("ge_100ha", 100, None),
)
QUANTILES = (
    ("p10_ha", 0.1),
    ("p25_ha", 0.25),
    ("median_ha", 0.5),
    ("p75_ha", 0.75),
    ("p90_ha", 0.9),
)


def summarize(
    con: duckdb.DuckDBPyConnection,
    bbox: BBox,
    year: int,
    filters: Filters = NO_FILTERS,
    stats: bool = False,
) -> dict:
    """Count, area, and mean score of the fields in ``bbox``.

    Returns a dict with ``year``, ``fields``, ``area_ha``, and ``mean_score``. With
    ``stats``, the quantiles and size-class counts and areas from ``size_stats`` are
    added to it.
    """
    files = hrefs(con, bbox, year)
    row = (0, 0, None)
    if files:
        # fetchall: DuckDB 2.0 refuses the next query while a result is still open.
        [row] = con.execute(
            f"""
            select count(*), round(sum("metrics:area") / 1e4, 1), round(avg(score), 1)
            from read_parquet(?) where {_in_bbox(bbox)} and {filters.sql()}
            """,
            [files],
        ).fetchall()
    count, area, score = row
    summary = {"year": year, "fields": count, "area_ha": area or 0, "mean_score": score}
    return summary | size_stats(con, bbox, files, filters) if stats else summary


def size_stats(
    con: duckdb.DuckDBPyConnection,
    bbox: BBox,
    files: list[str],
    filters: Filters = NO_FILTERS,
) -> dict:
    """Field-size quantiles, and the count and area of fields in each size class, in ha."""
    columns = [f"round(quantile_cont(ha, {q}), 2) as {name}" for name, q in QUANTILES]
    for name, lo, hi in SIZE_CLASSES:
        where = f"ha >= {lo}" + (f" and ha < {hi}" if hi else "")
        columns += [
            f"count(*) filter (where {where}) as fields_{name}",
            f"coalesce(round(sum(ha) filter (where {where}), 1), 0) as area_{name}_ha",
        ]
    source = (
        f'select "metrics:area" / 1e4 as ha from read_parquet(?) '
        f"where {_in_bbox(bbox)} and {filters.sql()}"
        if files
        else "select null::double as ha where false"
    )
    rel = con.execute(
        f"select {', '.join(columns)} from ({source})", [files] if files else []
    )
    return _records(rel)[0]


def parse_years(spec: str | None, published: list[int]) -> list[int]:
    """``2024``, ``2019..2024``, ``2018,2021,2024``, or ``all``; None means the latest."""
    if spec is None:
        return published[-1:]
    if spec == "all":
        return published
    if not YEARS.match(spec):
        raise ValidationError(
            f"year must be 2024, 2019..2024, 2018,2021, or all, not {spec!r}",
            param="year",
            expected="2024, 2019..2024, 2018,2021, or all",
            actual=spec,
        )
    if ".." in spec:
        start, end = (int(y) for y in spec.split(".."))
        chosen = list(range(start, end + 1))
    else:
        chosen = [int(y) for y in spec.split(",")]
    unpublished = sorted(set(chosen) - set(published))
    if not chosen or unpublished:
        span = f"{published[0]}..{published[-1]}"
        raise ValidationError(
            f"no FTW data for {unpublished or spec}; published years are {span}",
            param="year",
            expected=span,
            actual=spec,
        )
    return sorted(set(chosen))


def summaries(
    bbox: BBox,
    years: list[int],
    progress: Callable[[int, int | None], None] | None = None,
    filters: Filters = NO_FILTERS,
    stats: bool = False,
) -> list[dict]:
    """``summarize`` for each year, each on its own connection so the years run at once."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(summarize, vectors.connect(), bbox, year, filters, stats)
            for year in years
        ]
        for done, _ in enumerate(as_completed(futures), 1):
            if progress:
                progress(done, len(years))
    return [f.result() for f in futures]


@_remote
def query(
    bbox: BBox,
    years: list[int],
    out: Path | None = None,
    limit: int | None = None,
    crs: str = "4326",
    filters: Filters = NO_FILTERS,
    stats: bool = False,
    progress: Callable[[int, int | None], None] | None = None,
) -> list[dict] | dict:
    """A summary per year of the fields in ``bbox``, as ``summaries`` gives.

    With ``out``, writes the fields there instead and returns what ``export`` does;
    ``limit`` and ``crs`` apply only then, ``stats`` and ``progress`` only without it.
    """
    if out:
        return export(vectors.connect(), bbox, years, out, limit, crs, filters)
    return summaries(bbox, years, progress, filters, stats)


@_remote
def diff(
    bbox: BBox, start: int, end: int, iou: float = 0.5, out: Path | None = None
) -> tuple[list[dict], int | None]:
    """Fields kept, changed, split, merged, new, and lost from ``start`` to ``end``.

    Returns a row per kind of change, as ``match.changes`` labels them, and with ``out``
    the count of fields written there by ``match.write_changes``.
    """
    if out:
        vectors.check(out)
    con = vectors.connect()
    match.load(con, "a", *select(con, bbox, start))
    match.load(con, "b", *select(con, bbox, end))
    match.project(con, "a", "b")
    rows = [asdict(c) for c in match.changes(con, iou)]
    return rows, match.write_changes(con, out, start, end) if out else None


@_remote
def fields(
    con: duckdb.DuckDBPyConnection,
    bbox: BBox,
    year: int,
    limit: int,
    filters: Filters = NO_FILTERS,
) -> list[dict]:
    """Up to ``limit`` fields in ``bbox`` with GeoJSON geometry, largest first."""
    files = hrefs(con, bbox, year)
    if not files:
        return []
    rows = _records(
        con.execute(
            f"""
            select id, round("metrics:area" / 1e4, 2) as area_ha, score,
                   ST_AsGeoJSON(geometry) as geometry
            from read_parquet(?) where {_in_bbox(bbox)} and {filters.sql()}
            order by "metrics:area" desc limit {int(limit)}
            """,
            [files],
        )
    )
    return [r | {"geometry": json.loads(r["geometry"])} for r in rows]


def export(
    con: duckdb.DuckDBPyConnection,
    bbox: BBox,
    years: list[int],
    out: Path,
    limit: int | None,
    crs: str = "4326",
    filters: Filters = NO_FILTERS,
) -> dict:
    """Write the fields of ``years`` in ``bbox`` to ``out``, with a ``year`` column.

    The format follows the suffix. ``.parquet`` keeps the 2nd Edition's fiboa collection
    metadata; with several years, each row's ``collection`` says which year's it is.
    ``crs`` is an EPSG code, or ``utm`` for the UTM zone at the center of ``bbox``.

    Returns a dict with ``path``, the number of ``fields`` written, the ``years``
    included, and the target ``crs``.
    """
    vectors.check(out)
    target = vectors.crs(crs, utm=vectors.utm_zone(*bbox.center))
    files = {year: hrefs(con, bbox, year) for year in years}
    if not any(files.values()):
        raise NotFoundError(f"no FTW fields for {years} intersect {bbox}")
    files = {year: hrefs_ for year, hrefs_ in files.items() if hrefs_}
    metas = {
        year: fiboa.read_collection(con, hrefs_[0]) or {}
        for year, hrefs_ in files.items()
    }
    meta, varying = _collection(list(metas.values()))
    selects = []
    for year in files:
        extra = "".join(
            f', {vectors.quote(metas[year][key])} as "{key}"' for key in varying
        )
        selects.append(
            f"""
            select * exclude (bbox, zone)
                     replace (ST_Transform(geometry, 'EPSG:4326', {vectors.quote(target)}) as geometry),
                   {int(year)}::USMALLINT as year{extra}
            from read_parquet(?) where {_in_bbox(bbox)} and {filters.sql()}
            """
        )
    query = " union all by name ".join(selects)
    if limit:
        query = f"select * from ({query}) limit {int(limit)}"
    count = vectors.write(con, query, out, meta, list(files.values()), crs=target)
    return {"path": str(out), "fields": count, "years": list(files), "crs": target}


def _collection(metas: list[dict]) -> tuple[dict, list[str]]:
    """One file's collection metadata from per-year ones, and the keys that differ by year.

    Every year's schemas are kept, keyed by its collection id. A property with one value
    across the years stays in the metadata; one that differs becomes a column, except
    ``collection``, which the rows already carry.
    """
    meta: dict[str, Any] = {
        "schemas": {k: v for m in metas for k, v in m.get("schemas", {}).items()}
    }
    varying = []
    for key in dict.fromkeys(k for m in metas for k in m if k != "schemas"):
        values = [m.get(key) for m in metas]
        if all(v == values[0] for v in values):
            meta[key] = values[0]
        elif key != "collection":
            varying.append(key)
    custom = meta.setdefault("schemas:custom", {"properties": {}})
    custom["properties"]["year"] = {
        "type": "uint16",
        "description": "FTW 2nd Edition year the field was mapped for",
    }
    return meta, varying


def select(con: duckdb.DuckDBPyConnection, bbox: BBox, year: int) -> tuple[str, list]:
    """SQL for the fields in ``bbox`` in ``year``, and its parameters."""
    files = hrefs(con, bbox, year)
    if not files:
        raise NotFoundError(f"no FTW {year} fields intersect {bbox}")
    query = f"select * exclude (bbox, zone) from read_parquet(?) where {_in_bbox(bbox)}"
    return query, [files]


def _in_bbox(bbox: BBox) -> str:
    # The bbox struct lets Parquet skip row groups; ST_Intersects drops bbox-only hits.
    return f"{overlaps(bbox, 'bbox.')} and ST_Intersects(geometry, {envelope(bbox)})"


def _records(rel: duckdb.DuckDBPyConnection) -> list[dict]:
    columns = [d[0] for d in rel.description]
    return [dict(zip(columns, row, strict=True)) for row in rel.fetchall()]
