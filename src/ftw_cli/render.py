"""Draw field boundaries to an image, colored by score in the FTW palette."""

import math
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw

from ftw_cli import ftw2e, vectors
from ftw_cli.areas import BBox
from ftw_cli.errors import OutputError, ValidationError
from ftw_cli.vectors import NO_FILTERS, Filters

BACKGROUND = (0, 56, 56)  # a shade darker than FTW Cyprus
OUTLINE = (0, 71, 71)  # Cyprus
# Score ramp: dim meadow, Mountain Meadow, Yellow Green.
RAMP = [(0, (24, 104, 84)), (50, (34, 160, 112)), (100, (192, 216, 91))]
SUPERSAMPLE = 2


def score_color(score: float | None) -> tuple[int, int, int]:
    s = 0.0 if score is None else max(0.0, min(100.0, float(score)))
    for (s0, c0), (s1, c1) in pairwise(RAMP):
        if s <= s1:
            t = (s - s0) / (s1 - s0)
            r, g, b = (round(a + (b - a) * t) for a, b in zip(c0, c1, strict=True))
            return r, g, b
    return RAMP[-1][1]


def render(fields: list[dict], bbox: BBox, width: int = 800) -> Image.Image:
    """Fields with GeoJSON ``geometry`` and ``score``, drawn over ``bbox``."""
    lat = math.radians((bbox.ymin + bbox.ymax) / 2)
    aspect = (bbox.ymax - bbox.ymin) / ((bbox.xmax - bbox.xmin) * math.cos(lat))
    w, h = width * SUPERSAMPLE, max(1, round(width * aspect)) * SUPERSAMPLE

    def to_px(ring: list[list[float]]) -> list[tuple[float, float]]:
        return [
            (
                (x - bbox.xmin) / (bbox.xmax - bbox.xmin) * w,
                (bbox.ymax - y) / (bbox.ymax - bbox.ymin) * h,
            )
            for x, y, *_ in ring
        ]

    image = Image.new("RGB", (w, h), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for field in fields:
        exterior, *holes = field["geometry"]["coordinates"]
        fill = score_color(field.get("score"))
        draw.polygon(to_px(exterior), fill=fill, outline=OUTLINE, width=SUPERSAMPLE)
        for hole in holes:
            draw.polygon(
                to_px(hole), fill=BACKGROUND, outline=OUTLINE, width=SUPERSAMPLE
            )
    return image.resize((w // SUPERSAMPLE, h // SUPERSAMPLE), Image.Resampling.LANCZOS)


def view(
    bbox: BBox,
    out: Path,
    year: int,
    width: int = 1200,
    limit: int = 50_000,
    filters: Filters = NO_FILTERS,
) -> dict:
    """Draw the 2nd Edition's fields in ``bbox`` for ``year`` to the PNG ``out``.

    At most ``limit`` fields are drawn, largest first. Any image format Pillow writes
    works too, by suffix. Returns a dict with ``path``, the number of ``fields``
    drawn, and ``year``.

    Raises ``ValidationError`` for a suffix Pillow can't write, before reading any
    fields, and ``OutputError`` if ``out`` can't be written.
    """
    known = Image.registered_extensions()
    if out.suffix.lower() not in known:
        raise ValidationError(
            f"unsupported image format {out.suffix!r}; use .png",
            param="out",
            expected=".png",
            actual=out.suffix,
        )
    fields = ftw2e.fields(vectors.connect(), bbox, year, limit, filters)
    image = render(fields, bbox, width)
    try:
        image.save(out)
    except OSError as e:
        raise OutputError(f"can't write {out}: {e}", path=out) from e
    return {"path": str(out), "fields": len(fields), "year": year}
