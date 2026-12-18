"""Arguments shared by the ``ftw`` commands."""

import re
from pathlib import Path
from typing import Annotated

from cyclopts import Parameter, validators

from ftw_cli import areas
from ftw_cli.areas import BBox
from ftw_cli.cli import output
from ftw_cli.cli.geocode import geocode

AreaArg = Annotated[
    str,
    Parameter(
        allow_leading_hyphen=True,
        help='Place name ("Story County, Iowa"), xmin,ymin,xmax,ymax in degrees, '
        "or a polygon file.",
    ),
]
YearArg = Annotated[int | None, Parameter(help="Year (2017-2025). Default: latest.")]
YearsArg = Annotated[
    str | None,
    Parameter(
        help="Year, range (2019..2024), list (2018,2021), or all. Default: latest."
    ),
]
CrsArg = Annotated[str, Parameter(help="Output CRS: an EPSG code, or utm.")]
FieldsOut = Annotated[
    Path, Parameter(help="Output fields: .parquet (fiboa), .gpkg, .geojson, or .fgb.")
]
FieldsFile = Annotated[
    Path,
    Parameter(
        validator=validators.Path(exists=True, dir_okay=False),
        help="Fields file: .parquet, .gpkg, .geojson, or .fgb.",
    ),
]
MinArea = Annotated[float | None, Parameter(help="Minimum field area, m².")]
MaxArea = Annotated[float | None, Parameter(help="Maximum field area, m².")]
MinScore = Annotated[float | None, Parameter(help="Minimum field score, 0-100.")]

LARGE_AREA_KM2 = 10_000
# Numbers and commas only. Such text is always a bbox, even a malformed one, and
# never a place name.
NUMBERS = re.compile(r"^[\d\s,.+-]+$")
VECTOR_SUFFIXES = {".geojson", ".json", ".gpkg", ".parquet", ".fgb", ".shp"}


def is_bbox(text: str) -> bool:
    return bool(NUMBERS.match(text))


def is_file(text: str) -> bool:
    """Whether AREA names a polygon file.

    A known suffix counts even when the file is missing. That way a typo in a file
    name fails as a missing file, instead of being sent to the geocoder.
    """
    path = Path(text)
    return path.suffix.lower() in VECTOR_SUFFIXES or path.is_file()


def parse_area(text: str) -> BBox:
    """Turn AREA into a ``BBox``.

    AREA can be a bbox, a polygon file, or a place name. For a file or a place name,
    this prints the name and its bbox to stderr. That way people can see when a
    place name matched the wrong place.

    Areas larger than ``LARGE_AREA_KM2`` also print a warning that the query may
    download several GB.
    """
    if is_bbox(text):
        return BBox.parse(text)
    place = areas.from_file(Path(text)) if is_file(text) else geocode(text)
    output.stderr.print(f"[dim]{place.name}  →  {place.bbox}[/dim]")
    if (km2 := place.bbox.area_km2()) > LARGE_AREA_KM2:
        output.stderr.print(f"[yellow]{km2:,.0f} km² may read several GB.[/yellow]")
    return place.bbox
