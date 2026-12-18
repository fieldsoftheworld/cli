"""``detect``: a bbox and a year to field polygons, by composing the public primitives."""

import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from ftw_cli import imagery, inference, models, vectors
from ftw_cli.areas import BBox
from ftw_cli.extras import needs
from ftw_cli.imagery import Host
from ftw_cli.progress import OnProgress
from ftw_cli.records import Record


@dataclass(frozen=True)
class DetectResult(Record):
    """``detect``'s fields file, its field count and CRS, the model and scenes behind it.

    ``rasters_dir`` is the directory holding ``imagery.tif`` and ``scores.tif`` when the
    caller asked to keep them, and None otherwise.
    """

    path: Path
    fields: int
    crs: str
    model: models.ModelName
    scenes: tuple[str, ...]
    rasters_dir: Path | None


@needs("inference")
def detect(
    bbox: BBox,
    out: Path,
    *,
    year: int,
    model: models.ModelName | None = None,
    crs: str = inference.DEFAULT_CRS,
    min_area: float | None = 500.0,
    max_area: float | None = None,
    simplify: float = 15.0,
    host: Host = Host.MSPC,
    buffer_days: int = 14,
    cloud_cover_max: float = 20.0,
    rasters_dir: Path | None = None,
    on_progress: OnProgress | None = None,
) -> DetectResult:
    """Detect fields in ``bbox`` from Sentinel-2 scenes near ``year``'s planting and harvest.

    Runs ``find_scenes``, ``download_scenes``, ``predict`` and ``polygonize`` in turn,
    keeping only fields that intersect ``bbox``. The options are those stages' own;
    ``model=None`` runs the roster's default model.

    The imagery and probabilities go to ``rasters_dir`` as ``imagery.tif`` and
    ``scores.tif`` when it is given; the caller owns that directory. Otherwise they go
    to a temporary directory that is removed afterwards, whether or not the run
    succeeds.

    ``on_progress`` gets each stage's events as it runs: ``find_scenes``,
    ``download_scenes``, ``download_model`` when the weights aren't cached,
    ``predict`` and ``polygonize``.

    Raises ``ValidationError`` before any network call for an unsupported ``out``
    suffix, an unknown ``crs`` or ``model``, or a ``min_area``, ``max_area`` or
    ``simplify`` that isn't a finite number (or a negative ``simplify``). Otherwise it
    raises the errors of the stages it runs.
    """
    out = Path(out)
    vectors.check(out)
    inference.check_crs(crs)
    vectors.Filters(min_area, max_area)  # fails now, not after the downloads
    inference.check_simplify(simplify)
    if model is not None:
        model = models.ModelName(model)
    rasters_dir = Path(rasters_dir) if rasters_dir is not None else None
    workspace = (
        nullcontext(rasters_dir)
        if rasters_dir is not None
        else tempfile.TemporaryDirectory(prefix="ftw-detect-")
    )
    with workspace as dir:
        work = Path(dir)
        scenes = imagery.find_scenes(
            bbox,
            year,
            host=host,
            buffer_days=buffer_days,
            cloud_cover_max=cloud_cover_max,
            on_progress=on_progress,
        )
        downloaded = imagery.download_scenes(
            scenes, bbox, work / "imagery.tif", on_progress=on_progress
        )
        predicted = inference.predict(
            downloaded.path, work / "scores.tif", model=model, on_progress=on_progress
        )
        fields = inference.polygonize(
            predicted.path,
            out,
            simplify=simplify,
            min_area=min_area,
            max_area=max_area,
            crs=crs,
            area=bbox,
            on_progress=on_progress,
        )
    return DetectResult(
        path=fields.path,
        fields=fields.fields,
        crs=fields.crs,
        model=predicted.model,
        scenes=downloaded.scenes,
        rasters_dir=rasters_dir,
    )
