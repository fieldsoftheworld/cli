"""Read and write field polygons with DuckDB, in the format a file's suffix names."""

import math
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import duckdb

from ftw_cli import fiboa
from ftw_cli.errors import OutputError, ValidationError
from ftw_cli.files import replacing

DRIVERS = {".gpkg": "GPKG", ".geojson": "GeoJSON", ".fgb": "FlatGeobuf"}
FORMATS = (".parquet", *DRIVERS)


def connect() -> duckdb.DuckDBPyConnection:
    """A connection with httpfs and spatial loaded, downloading them on first use."""
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial")
    con.execute("SET geometry_always_xy = true; SET enable_progress_bar = false")
    # DuckDB 2.0.0 crashes ("Vector::Reference used on vector of different type")
    # on ORDER BY ... LIMIT over a filter on the bbox struct with this optimizer on.
    con.execute("SET disabled_optimizers = 'late_materialization'")
    return con


@contextmanager
def reading(path: Path, param: str, **details: object) -> Generator[None]:
    """Raise DuckDB's errors reading ``path`` as a ``ValidationError`` on ``param``.

    ``details`` are passed on to ``ValidationError``, such as ``expected``.
    """
    try:
        yield
    except (duckdb.IOException, duckdb.InvalidInputException) as e:
        raise ValidationError(
            f"can't read {path}: {e}", param=param, actual=str(path), **details
        ) from e


def quote(text: object) -> str:
    """``text`` as a SQL string literal."""
    return "'" + str(text).replace("'", "''") + "'"


def source(path: Path) -> str:
    """SQL for a vector file's rows, with its geometry as ``geometry``.

    GDAL's ``fid`` and fiboa's ``bbox`` are dropped; writers add their own.
    """
    if path.suffix.lower() == ".parquet":
        reader = f"read_parquet({quote(path)})"
    else:
        reader = f"(select * rename (geom as geometry) from ST_Read({quote(path)}))"
    return f"(select columns(lambda c: c not in ('bbox', 'fid')) from {reader})"


def check(out: Path) -> None:
    """Fail before any work starts if ``out`` names a format ftw-cli doesn't write."""
    if out.suffix.lower() not in FORMATS:
        raise ValidationError(
            f"unsupported format {out.suffix!r}; use {', '.join(FORMATS)}",
            param="out",
            expected=FORMATS,
            actual=out.suffix,
        )


def crs(text: str, utm: str) -> str:
    """``4326``, ``EPSG:3857``, or ``utm`` (returns ``utm``) as a code PROJ knows.

    Raises ``ValidationError`` for a code PROJ doesn't know.
    """
    if text.lower() == "utm":
        return utm
    code = f"EPSG:{text}" if text.isdigit() else text.upper()
    con = connect()
    try:
        con.execute(
            f"select ST_Transform(ST_Point(0, 0), 'EPSG:4326', {quote(code)}, true)"
        )
    except duckdb.InvalidInputException as e:
        raise ValidationError(
            f"unknown CRS {text!r}; use an EPSG code or utm",
            param="crs",
            expected="an EPSG code or utm",
            actual=text,
        ) from e
    return code


def utm_zone(lon: float, lat: float) -> str:
    return f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) % 60 + 1}"


def polygon(column: str = "geometry") -> str:
    """SQL for ``column`` as one Polygon: a multi-part geometry keeps its largest."""
    return (
        f"list_max(list_transform(list_filter(ST_Dump({column}), "
        "lambda d: ST_GeometryType(d.geom)::varchar = 'POLYGON'), "
        "lambda d: {'area': ST_Area(d.geom), 'geom': d.geom})).geom"
    )


def write(
    con: duckdb.DuckDBPyConnection,
    query: str,
    out: Path,
    meta: dict,
    params: list | None = None,
    crs: str = "EPSG:4326",
) -> int:
    """Write ``query``'s rows to ``out``, each geometry as one Polygon; returns the count.

    ``.parquet`` is fiboa GeoParquet with ``meta`` as its collection. The GDAL formats
    have nowhere to put it. A failed write leaves an existing ``out`` untouched.

    Raises ``OutputError`` if ``out`` can't be written. A DuckDB I/O error that
    doesn't name the file being written came from reading ``query``'s sources. It
    passes through, so a caller reading remote files can report it as remote.
    """
    check(out)
    query = (
        f"select * from (select * replace ({polygon()} as geometry) from ({query})) "
        "where geometry is not null"
    )
    staged = None
    try:
        with replacing(out) as staged:
            if out.suffix.lower() == ".parquet":
                return fiboa.copy(con, query, staged, meta, params, crs)
            driver = DRIVERS[out.suffix.lower()]
            sql = f"copy ({query}) to {quote(staged)} (FORMAT gdal, DRIVER '{driver}', SRS {quote(crs)})"
            [(count,)] = con.execute(sql, params or []).fetchall()
            return count
    except duckdb.IOException as e:
        # DuckDB both reads and writes here. Its write errors name the file, and
        # pyarrow, which writes Parquet, raises OSError.
        if staged is None or str(staged) not in str(e):
            raise
        raise OutputError(f"can't write {out}: {e}", path=out) from e
    except OSError as e:
        raise OutputError(f"can't write {out}: {e}", path=out) from e


@dataclass(frozen=True)
class Filters:
    """Keep fields within an area range (m²) and above a model score (0-100).

    Every command that reads or writes fields filters them with this. A limit that
    isn't a finite number raises ``ValidationError``.
    """

    min_area: float | None = None
    max_area: float | None = None
    min_score: float | None = None

    def __post_init__(self):
        for name in ("min_area", "max_area", "min_score"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValidationError(
                    f"{name} must be a finite number, not {value}",
                    param=name,
                    expected="a finite number",
                    actual=value,
                )

    def sql(self, area: str = '"metrics:area"') -> str:
        """A SQL condition over the ``area`` and ``score`` columns.

        With no filters set, it is ``true``.
        """
        terms = []
        if self.min_area is not None:
            terms.append(f"{area} >= {float(self.min_area)}")
        if self.max_area is not None:
            terms.append(f"{area} <= {float(self.max_area)}")
        if self.min_score is not None:
            terms.append(f"score >= {float(self.min_score)}")
        return " and ".join(terms) or "true"


NO_FILTERS = Filters()
