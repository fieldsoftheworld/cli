"""The ``ftw compare`` and ``ftw stats`` commands.

Both work on field files you already have.
"""

from pathlib import Path
from typing import Annotated

from cyclopts import Parameter, validators

from ftw_cli import ValidationError, match
from ftw_cli.cli import output
from ftw_cli.cli.args import FieldsFile, FieldsOut
from ftw_cli.cli.bars import progress, spinner


def compare(
    reference: Annotated[FieldsFile, Parameter(help="Fields to score against.")],
    prediction: Annotated[FieldsFile, Parameter(help="Fields to score.")],
    *,
    iou: Annotated[float, Parameter(help="Minimum IoU for a match.")] = 0.5,
    out: Annotated[
        Path | None,
        Parameter(help="Write PREDICTION with match_iou and matched_id."),
    ] = None,
):
    """Score PREDICTION against REFERENCE with precision, recall, F1, and IoU.

    Fields match one to one by IoU, measured in the UTM zone at REFERENCE's center.
    """
    with progress() as on_progress:
        result = match.compare(
            reference, prediction, iou=iou, out=out, on_progress=on_progress
        )
    output.emit(result.to_dict(), title="Comparison")


def stats(
    fields: FieldsFile,
    *,
    raster: Annotated[
        list[Path],
        Parameter(
            validator=validators.Path(exists=True, dir_okay=False),
            help="Raster to summarize; repeat for more.",
        ),
    ],
    out: FieldsOut,
    bands: Annotated[
        str | None, Parameter(help="Bands to summarize, such as 1,2. Default: all.")
    ] = None,
):
    """Add each field's mean, stdev, min, max, and count from raster bands.

    Pixels are weighted by the share of them inside the field (exactextract).
    """
    from ftw_cli import zonal

    try:
        chosen = [int(b) for b in bands.split(",")] if bands else None
    except ValueError as e:
        raise ValidationError(
            f"bands must be numbers such as 1,2, not {bands!r}",
            param="bands",
            expected="1,2",
            actual=bands,
        ) from e
    with spinner("Summarizing rasters per field"):
        output.emit(zonal.add(fields, raster, out, chosen))
