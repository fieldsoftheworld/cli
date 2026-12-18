"""Areas: a bbox in degrees, or the polygons in a vector file."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

from ftw_cli import vectors
from ftw_cli.errors import ValidationError

# Sent with ftw-cli's own HTTP requests. Nominatim's usage policy asks for a
# User-Agent that names the app. Source Coop refuses urllib's default one.
USER_AGENT = f"ftw-cli/{version('ftw-cli')} (https://github.com/fieldsoftheworld/cli)"


@dataclass(frozen=True)
class BBox:
    """An area in EPSG:4326 degrees; bad bounds raise ``ValidationError``."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    # The area's polygon (WKT, EPSG:4326) when it is not the whole box, as from a file.
    shape: str | None = field(default=None, repr=False)

    def __post_init__(self):
        # The bounds are written into SQL, so they are stored as plain floats.
        try:
            for name in ("xmin", "ymin", "xmax", "ymax"):
                object.__setattr__(self, name, float(getattr(self, name)))
        except (TypeError, ValueError) as e:
            raise ValidationError(
                "bbox bounds must be numbers: "
                f"{self.xmin},{self.ymin},{self.xmax},{self.ymax}",
                param="bbox",
                expected="4 numbers",
                actual=(self.xmin, self.ymin, self.xmax, self.ymax),
            ) from e
        # Written so NaN fails too: every comparison with it is false.
        if not (
            -180 <= self.xmin < self.xmax <= 180 and -90 <= self.ymin < self.ymax <= 90
        ):
            raise ValidationError(
                "bbox must be xmin<xmax in -180..180, ymin<ymax in -90..90: "
                f"{self.xmin},{self.ymin},{self.xmax},{self.ymax}",
                param="bbox",
                expected="xmin<xmax in -180..180, ymin<ymax in -90..90",
                actual=self.bounds,
            )

    @classmethod
    def parse(cls, text: str) -> BBox:
        """``xmin,ymin,xmax,ymax`` in degrees."""
        parts = text.split(",")
        try:
            if len(parts) != 4:
                raise ValueError
            xmin, ymin, xmax, ymax = (float(p) for p in parts)
        except ValueError as e:
            raise ValidationError(
                f"bbox needs 4 comma-separated numbers, got {text!r}",
                param="bbox",
                expected="xmin,ymin,xmax,ymax",
                actual=text,
            ) from e
        return cls(xmin, ymin, xmax, ymax)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.xmin, self.ymin, self.xmax, self.ymax

    @property
    def center(self) -> tuple[float, float]:
        return (self.xmin + self.xmax) / 2, (self.ymin + self.ymax) / 2

    def __str__(self) -> str:
        return ",".join(f"{v:g}" for v in self.bounds)

    def area_km2(self) -> float:
        lat = math.radians(self.center[1])
        return (
            (self.xmax - self.xmin)
            * (self.ymax - self.ymin)
            * 111.32**2
            * math.cos(lat)
        )


def overlaps(bbox: BBox, prefix: str = "") -> str:
    """SQL: rows whose ``{prefix}xmin..ymax`` bounds intersect ``bbox``."""
    p = prefix
    return (
        f"{p}xmax >= {bbox.xmin} and {p}xmin <= {bbox.xmax} "
        f"and {p}ymax >= {bbox.ymin} and {p}ymin <= {bbox.ymax}"
    )


def envelope(bbox: BBox) -> str:
    """SQL geometry of the area: its polygon if it has one, else the box."""
    if bbox.shape:
        return f"ST_GeomFromText({vectors.quote(bbox.shape)})"
    return f"ST_MakeEnvelope({bbox.xmin}, {bbox.ymin}, {bbox.xmax}, {bbox.ymax})"


@dataclass(frozen=True)
class Place:
    name: str
    bbox: BBox


def from_file(path: Path) -> Place:
    """The union of a vector file's polygons, in EPSG:4326. No CRS means EPSG:4326.

    Raises ``ValidationError`` for a missing or unreadable file, or one with no
    polygons.
    """

    def invalid(message: str) -> ValidationError:
        return ValidationError(
            message, param="area", expected="a polygon file", actual=str(path)
        )

    if not path.is_file():
        raise invalid(f"no such file: {path}")
    with vectors.reading(path, "area", expected="a polygon file"):
        rows = (
            vectors.connect()
            .execute(
                f"""
            with area as (
                select ST_Union_Agg(ST_Transform(
                    geometry, coalesce(ST_CRS(geometry), 'EPSG:4326'), 'EPSG:4326'
                )) as shape
                from {vectors.source(path)}
            )
            select ST_AsText(shape), ST_XMin(shape), ST_YMin(shape), ST_XMax(shape), ST_YMax(shape)
            from area where ST_Area(shape) > 0
            """
            )
            .fetchall()
        )
    if not rows:
        raise invalid(f"{path} has no polygons")
    [(wkt, *bounds)] = rows
    return Place(path.name, BBox(*bounds, shape=wkt))
