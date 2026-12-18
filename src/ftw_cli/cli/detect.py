"""The detection, Sentinel-2, and model commands.

They find and download scenes, run the models, split the results into fields, and
list the released models.
"""

from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter, validators

from ftw_cli import imagery, inference, pipeline
from ftw_cli import models as registry
from ftw_cli.cli import output
from ftw_cli.cli.args import (
    AreaArg,
    CrsArg,
    FieldsOut,
    MaxArea,
    MinArea,
    parse_area,
)
from ftw_cli.cli.bars import progress
from ftw_cli.inference import DEFAULT_CRS

imagery_app = App(name="imagery", help="Sentinel-2 scenes from the crop calendar.")
models = App(name="models", help="Released FTW models.")
TABLE_COLUMNS = ("name", "title", "default", "cached", "license", "description")

OptionalModel = Annotated[
    registry.ModelName | None,
    Parameter(
        help=f"Model to run. Default: {registry.default_model()}.",
        show_default=False,
    ),
]
HostArg = Annotated[
    imagery.Host,
    Parameter(help="STAC API: Planetary Computer or EarthSearch."),
]
Year = Annotated[int, Parameter(help="Growing season year.")]
BufferDays = Annotated[int, Parameter(help="Days either side of the season dates.")]
CloudMax = Annotated[float, Parameter(help="Maximum scene cloud cover, %.")]
ImageryTif = Annotated[
    Path,
    Parameter(
        validator=validators.Path(exists=True, dir_okay=False),
        help="Imagery from `ftw imagery download`.",
    ),
]
ScoresTif = Annotated[
    Path,
    Parameter(
        validator=validators.Path(exists=True, dir_okay=False),
        help="Probabilities from `ftw predict`.",
    ),
]


def detect(
    area: AreaArg,
    *,
    year: Year,
    out: FieldsOut,
    crs: CrsArg = DEFAULT_CRS,
    min_area: MinArea = 500,
    max_area: MaxArea = None,
    model: OptionalModel = None,
    keep: Annotated[
        Path | None,
        Parameter(
            help="Keep the imagery and probabilities here (the library's rasters_dir)."
        ),
    ] = None,
    host: HostArg = imagery.Host.MSPC,
    buffer_days: BufferDays = 14,
    cloud_cover_max: CloudMax = 20,
):
    """Detect fields in AREA from Sentinel-2 scenes near YEAR's planting and harvest.

    The season comes from the crop calendar. For the 2nd Edition's fields (2017-2025),
    made with the quarterly model, use `ftw data query`.
    """
    box = parse_area(area)
    # The default model is looked up here only to name it in the progress label.
    # The library still picks the model itself when model is None.
    with progress(model=model or registry.default_model()) as on_progress:
        result = pipeline.detect(
            box,
            out,
            year=year,
            model=model,
            crs=crs,
            min_area=min_area,
            max_area=max_area,
            host=host,
            buffer_days=buffer_days,
            cloud_cover_max=cloud_cover_max,
            rasters_dir=keep,
            on_progress=on_progress,
        )
    output.emit(result.to_dict())


def predict(
    input: ImageryTif,
    *,
    out: Annotated[Path, Parameter(help="Field and boundary probabilities COG.")],
    model: OptionalModel = None,
    patch_size: Annotated[int | None, Parameter(help="Patch size, px.")] = None,
    batch_size: Annotated[int, Parameter(help="Patches per model call.")] = 4,
):
    """Predict field and boundary probabilities for INPUT."""
    with progress(model=model or registry.default_model()) as on_progress:
        result = inference.predict(
            input,
            out,
            model=model,
            patch_size=patch_size,
            batch_size=batch_size,
            on_progress=on_progress,
        )
    output.emit(result.to_dict())


def polygonize(
    input: ScoresTif,
    *,
    out: FieldsOut,
    crs: CrsArg = DEFAULT_CRS,
    simplify: Annotated[float, Parameter(help="Simplification tolerance, m.")] = 15,
    min_area: MinArea = 500,
    max_area: MaxArea = None,
):
    """Split INPUT into fields with BoundaryVote."""
    with progress() as on_progress:
        result = inference.polygonize(
            input,
            out,
            simplify=simplify,
            min_area=min_area,
            max_area=max_area,
            crs=crs,
            on_progress=on_progress,
        )
    output.emit(result.to_dict())


# href is long and truncates first, so it goes last.
SCENE_COLUMNS = (
    "id",
    "date",
    "window",
    "target_date",
    "cloud_cover",
    "aoi_nodata",
    "host",
    "href",
)


@imagery_app.command
def search(
    area: AreaArg,
    *,
    year: Year,
    host: HostArg = imagery.Host.MSPC,
    buffer_days: BufferDays = 14,
    cloud_cover_max: CloudMax = 20,
):
    """The least cloudy scenes near the start and end of AREA's growing season."""
    with progress() as on_progress:
        scenes = imagery.find_scenes(
            parse_area(area),
            year,
            host=host,
            buffer_days=buffer_days,
            cloud_cover_max=cloud_cover_max,
            on_progress=on_progress,
        )
    rows = [s.to_dict() for s in scenes]
    output.emit([{k: row[k] for k in SCENE_COLUMNS} for row in rows], title="Scenes")


@imagery_app.command
def download(
    area: AreaArg,
    *,
    year: Year,
    out: Annotated[Path, Parameter(help="COG to write: RGBN per scene, 10 m.")],
    host: HostArg = imagery.Host.MSPC,
    buffer_days: BufferDays = 14,
    cloud_cover_max: CloudMax = 20,
):
    """Download the two scenes over AREA as one COG."""
    box = parse_area(area)
    with progress() as on_progress:
        scenes = imagery.find_scenes(
            box,
            year,
            host=host,
            buffer_days=buffer_days,
            cloud_cover_max=cloud_cover_max,
            on_progress=on_progress,
        )
        result = imagery.download_scenes(scenes, box, out, on_progress=on_progress)
    output.emit(result.to_dict())


@models.command(name="list")
def list_models():
    """Models, their licenses, and which is the default."""
    rows = [model.to_dict() for model in registry.list_models()]
    if not output.JSON:
        # The URL and checksum are too wide for a terminal; JSON has every field.
        rows = [{k: row[k] for k in TABLE_COLUMNS} for row in rows]
    output.emit(rows, title="FTW models")
