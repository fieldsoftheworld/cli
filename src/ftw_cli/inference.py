"""Run FTW models with onnxruntime and split their probabilities into fields with BoundaryVote."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa

from ftw_cli import cog, fiboa, models, vectors
from ftw_cli.areas import BBox, envelope
from ftw_cli.errors import ModelError, OutputError, ValidationError
from ftw_cli.extras import needs
from ftw_cli.progress import OnProgress, ProgressEvent, Stage, Unit, started
from ftw_cli.records import Record
from ftw_cli.vectors import Filters

if TYPE_CHECKING:
    import numpy as np
    from rasterio.windows import Window

# Output CRS when none is asked for: an EPSG code, or ``utm`` for the raster's own.
DEFAULT_CRS = "4326"
# Score bands: field and boundary probability as uint8 (p * 255), like the 2nd Edition rasters.
BANDS = ("field", "boundary")
# Declared the way the 2nd Edition declares its own score column.
SCORE_SCHEMA = {
    "$schema": fiboa.SDL,
    "properties": {
        "score": {
            "type": "uint8",
            "description": "Mean model field probability inside the field, x 100 rounded (0-100)",
        },
        "field_prob": {
            "type": "float",
            "description": "Mean model field probability (0-1)",
        },
        "boundary_prob": {
            "type": "float",
            "description": "Mean model boundary probability (0-1)",
        },
    },
}


@dataclass(frozen=True)
class PredictResult(Record):
    """``predict``'s probability COG, the model that made it, and the patches it ran."""

    path: Path
    model: models.ModelName
    patches: int


@needs("inference")
def predict(
    input: Path,
    out: Path,
    *,
    model: models.ModelName | None = None,
    patch_size: int | None = None,
    batch_size: int = 4,
    on_progress: OnProgress | None = None,
) -> PredictResult:
    """Write field and boundary probabilities (uint8, p * 255) for ``input`` to a COG.

    The model's 3-class logits become ``softmax[:, 1:]``: a field band and a boundary
    band. ``model=None`` runs the roster's ``default`` model, looked up at call time.
    The weights download on first use. The session runs on CUDA when onnxruntime has
    it, and on the CPU when CUDA isn't available, fails to start, or fails mid-run.

    ``on_progress`` gets ``download_model`` events while the weights download, then a
    ``predict`` event per batch of patches.

    Raises ``ValidationError`` before any model work for an unknown ``model``, a
    ``patch_size`` or ``batch_size`` under 1, a missing or unreadable input, a band
    count other than the model's ``windows * 4``, imagery under 128 pixels per side
    when ``patch_size`` isn't given, a patch size larger than the imagery, or a patch
    size whose upsampled size isn't a multiple of 32. Raises ``ModelError`` when every
    provider fails to start or to run the model, with the last failure as its cause,
    ``OutputError`` when ``out`` can't be written, and ``download_model``'s errors as
    they come.
    """
    import numpy as np
    import rasterio
    from rasterio.windows import Window

    input, out = Path(input), Path(out)
    name = models.ModelName(model) if model else models.default_model()
    spec = models.MODELS[name]
    if patch_size is not None and patch_size <= 0:
        raise ValidationError(
            f"patch_size must be positive, not {patch_size}",
            param="patch_size",
            expected="a positive integer",
            actual=patch_size,
        )
    if batch_size < 1:
        raise ValidationError(
            f"batch_size must be at least 1, not {batch_size}",
            param="batch_size",
            expected="at least 1",
            actual=batch_size,
        )

    try:
        src = rasterio.open(input)
    except rasterio.errors.RasterioIOError as e:
        raise ValidationError(f"can't read {input}: {e}", param="input") from e
    with src:
        height, width = src.height, src.width
        bands = spec.windows * 4
        if src.count != bands:
            raise ValidationError(
                f"{input} has {src.count} bands; {name} needs {bands} "
                f"({spec.windows} Sentinel-2 scenes of 4 bands)",
                param="input",
                expected=bands,
                actual=src.count,
            )
        size = (
            patch_size
            if patch_size is not None
            else next(
                (s for s in (1024, 512, 256, 128) if s <= min(height, width)), None
            )
        )
        if size is None:
            raise ValidationError(
                f"{input} is {width}x{height}; it needs at least 128 pixels per side",
                param="input",
            )
        if size > min(height, width):
            raise ValidationError(
                f"patch size {size} is larger than {input} ({width}x{height})",
                param="patch_size",
                actual=size,
            )
        if size * spec.resize_factor % 32:
            raise ValidationError(
                f"patch size {size} times resize factor {spec.resize_factor} "
                "must be a multiple of 32",
                param="patch_size",
                actual=size,
            )

        runner = _Runner(name, on_progress)
        pad = math.ceil(min(1024, size) / 16)
        stride = size - 2 * pad
        # Rows go south to north, like torchgeo's sampler, since later patches overwrite overlaps.
        windows = [
            Window.from_slices(
                (height - size - row, height - row), (col, col + size), boundless=True
            )
            for row in _starts(height, size, stride)
            for col in _starts(width, size, stride)
        ]
        scores = np.zeros((2, height, width), dtype=np.uint8)
        for i in range(0, len(windows), batch_size):
            batch = windows[i : i + batch_size]
            images = np.stack(
                [
                    _prepare(src.read(window=w, boundless=True, fill_value=0), spec)
                    for w in batch
                ]
            )
            logits = runner.run(images)
            f = spec.resize_factor
            probs = _softmax(logits[:, :, ::f, ::f])[:, 1:]
            predictions = np.rint(probs * 255).astype(np.uint8)
            for j, w in enumerate(batch):
                _paste(scores, predictions[j], w, pad)
            if on_progress:
                done = i + len(batch)
                on_progress(
                    ProgressEvent(Stage.PREDICT, done, len(windows), Unit.ITEMS)
                )
        profile = src.profile | {"nodata": None}
        tags = src.tags()

    try:
        cog.write(
            out,
            scores,
            profile,
            tags={
                "FTW_MODEL": name,
                **{k: v for k, v in tags.items() if k == "TIFFTAG_DATETIME"},
            },
            descriptions=BANDS,
        )
    except (OSError, rasterio.errors.RasterioError) as e:
        raise OutputError(f"can't write {out}: {e}", path=out) from e
    return PredictResult(out, name, len(windows))


@dataclass(frozen=True)
class PolygonizeResult(Record):
    """``polygonize``'s written file, its field count, and the CRS it is in."""

    path: Path
    fields: int
    crs: str


@needs("inference")
def polygonize(
    input: Path,
    out: Path,
    *,
    simplify: float = 15.0,
    min_area: float | None = 500.0,
    max_area: float | None = None,
    crs: str = DEFAULT_CRS,
    area: BBox | None = None,
    on_progress: OnProgress | None = None,
) -> PolygonizeResult:
    """Split ``predict``'s probabilities into fields with ``fbp.FTW_2E`` and write them.

    ``simplify`` is in meters, ``min_area`` and ``max_area`` in m². ``crs`` is an EPSG
    code, or ``utm`` for the raster's own. With ``area``, only fields that intersect it
    are kept. That is its polygon when it has one, and its box otherwise. A field whose
    pixels form several pieces keeps the largest;
    holes are kept. The format is the one ``out``'s suffix names. ``on_progress`` gets
    one ``polygonize`` event when the work starts.

    Raises ``ValidationError`` before any work for an unsupported ``out`` suffix, an
    unknown ``crs``, a ``min_area``, ``max_area`` or ``simplify`` that isn't a finite
    number (or a negative ``simplify``), or an ``input`` that is missing, unreadable,
    not 2 bands or not in a projected CRS; ``OutputError`` if ``out`` can't be written.
    """
    import numpy as np
    from fbp import FTW_2E, run_windowed
    from rasterio.features import shapes

    input, out = Path(input), Path(out)
    vectors.check(out)
    check_crs(crs)
    filters = Filters(min_area, max_area)
    check_simplify(simplify)
    with _open_scores(input) as src:
        started(on_progress, Stage.POLYGONIZE)
        scores = src.read()
        native = src.crs.to_string()
        tags = src.tags()
        transform = src.transform
    target = vectors.crs(crs, utm=native)

    field, boundary = scores.astype(np.float32) / 255
    prob = np.stack([np.clip(1 - field - boundary, 0, 1), field, boundary])
    del field, boundary
    instances = run_windowed(
        FTW_2E,
        prob.argmax(0).astype(np.uint8),
        prob,
        pixel_area_m2=abs(transform.a * transform.e),
    )
    del prob
    pieces = list(shapes(instances, mask=instances > 0, transform=transform))
    con = vectors.connect()
    con.execute(
        "create table shapes as select unnest(?::varchar[]) as g, unnest(?::bigint[]) as label",
        [[json.dumps(g) for g, _ in pieces], [int(v) for _, v in pieces]],
    )
    con.register("probs", _mean_probs(instances, scores))
    source, dest = vectors.quote(native), vectors.quote(target)
    inside = "true"
    if area is not None:
        inside = f"ST_Intersects(ST_Transform(geom, {source}, 'EPSG:4326'), {envelope(area)})"
    query = f"""
        select concat({vectors.quote(input.stem + "-")}, row_number() over ()) as id,
               ST_Transform(ST_SimplifyPreserveTopology(geom, {float(simplify)}), {source}, {dest})
                   as geometry,
               area::float as "metrics:area", ST_Perimeter(geom)::float as "metrics:perimeter",
               least(100, greatest(0, round(field_prob * 100)))::utinyint as score,
               field_prob::float as field_prob, boundary_prob::float as boundary_prob
        from (
            select geom, ST_Area(geom) as area, label
            from (select ST_GeomFromGeoJSON(g) as geom, label from shapes)
            qualify row_number() over (partition by label order by area desc) = 1
        ) join probs using (label)
        where {filters.sql(area="area")} and {inside}
    """
    meta = collection(tags.get("FTW_MODEL", "an FTW model"), "Sentinel-2")
    if when := _iso(tags.get("TIFFTAG_DATETIME")):
        meta["determination:datetime"] = when
    count = vectors.write(con, query, out, meta, crs=target)
    return PolygonizeResult(path=out, fields=count, crs=target)


def _open_scores(input: Path):
    """``input`` opened with rasterio, once it is a 2-band raster in a projected CRS."""
    import rasterio
    from rasterio.errors import RasterioIOError

    if not input.is_file():
        raise ValidationError(
            f"input {input} is not a file", param="input", actual=str(input)
        )
    try:
        src = rasterio.open(input)
    except RasterioIOError as e:
        raise ValidationError(
            f"can't read input {input}: {e}", param="input", actual=str(input)
        ) from e
    problem = None
    if src.crs is None or not src.crs.is_projected:
        problem = ValidationError(
            f"{input} must be in a projected CRS (meters), not {src.crs}",
            param="input",
            expected="a projected CRS",
            actual=str(src.crs),
        )
    elif src.count != 2:
        problem = ValidationError(
            f"{input} has {src.count} bands; expected field and boundary "
            "probabilities from `ftw predict`",
            param="input",
            expected=2,
            actual=src.count,
        )
    if problem:
        src.close()
        raise problem
    return src


def check_crs(crs: str) -> None:
    """Raise ``ValidationError`` unless ``crs`` is an EPSG code PROJ knows, or utm."""
    vectors.crs(crs, utm="")


def check_simplify(simplify: float) -> None:
    """Raise ``ValidationError`` unless ``simplify`` is a finite number at least 0."""
    if not math.isfinite(simplify) or simplify < 0:
        raise ValidationError(
            f"simplify must be a finite number at least 0, not {simplify}",
            param="simplify",
            expected="a finite number >= 0",
            actual=simplify,
        )


class _Runner:
    """Runs ``model`` on CUDA when onnxruntime lists it, falling back to the CPU.

    onnxruntime lists the providers its wheel was built with, so a GPU wheel on a host
    without a usable GPU still lists CUDA. A CUDA session that fails to start, or that
    fails on a batch, is replaced by a CPU one and the batch retried. Raises
    ``ModelError`` when the CPU fails too, with that failure as its cause.
    """

    def __init__(self, model: models.ModelName, on_progress: OnProgress | None):
        import onnxruntime as ort

        self.model = model
        self.path = str(models.download_model(model, on_progress=on_progress))
        self.available = ort.get_available_providers()
        self.on_cuda = "CUDAExecutionProvider" in self.available
        self.errors = _ort_errors()
        if self.on_cuda:
            try:
                self.session = self._open(
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                )
                return
            except self.errors:
                self.on_cuda = False
        self._open_cpu()

    def run(self, images: np.ndarray) -> np.ndarray:
        """The model's logits for a batch of ``images``."""
        import numpy as np

        try:
            return np.asarray(self.session.run(None, {self.input: images})[0])
        except self.errors as e:
            if not self.on_cuda:
                raise self._error(e, "run") from e
        self.on_cuda = False
        self._open_cpu()
        return self.run(images)

    def _open(self, providers: list[str]):
        import onnxruntime as ort

        session = ort.InferenceSession(self.path, providers=providers)
        self.input = session.get_inputs()[0].name
        return session

    def _open_cpu(self) -> None:
        if "CPUExecutionProvider" not in self.available:
            raise self._error(None, "load")
        try:
            self.session = self._open(["CPUExecutionProvider"])
        except self.errors as e:
            raise self._error(e, "load") from e

    def _error(self, failure: Exception | None, verb: str) -> ModelError:
        return ModelError(
            f"onnxruntime couldn't {verb} {self.model} on "
            f"{', '.join(self.available) or 'any provider'}"
            + (f": {failure}" if failure else ""),
            model=self.model,
        )


def _ort_errors() -> tuple[type[Exception], ...]:
    """The exceptions onnxruntime raises when a model fails to load or run.

    Its own errors (Fail, EPFail, NoSuchFile, ...) share no base but Exception, so
    they are listed from the module that defines them. Errors from the C++ side
    that it doesn't map arrive as RuntimeError. Anything else is a bug and
    propagates.
    """
    from onnxruntime.capi import onnxruntime_pybind11_state as state

    own = (
        v
        for v in vars(state).values()
        if isinstance(v, type) and issubclass(v, Exception)
    )
    return (RuntimeError, *own)


def _mean_probs(
    instances: np.ndarray, scores: np.ndarray, rows: int = 1024
) -> pa.Table:
    """Each field's mean field and boundary probability over its pixels, a block at a time."""
    import numpy as np

    n = int(instances.max()) + 1
    sums = np.zeros((3, n))
    for r in range(0, instances.shape[0], rows):
        labels = instances[r : r + rows].ravel()
        sums[0] += np.bincount(labels, minlength=n)
        for i, band in enumerate(scores[:, r : r + rows], 1):
            sums[i] += np.bincount(labels, band.ravel(), n)
    field, boundary = sums[1:] / np.maximum(sums[0], 1) / 255
    return pa.table(
        {"label": np.arange(n), "field_prob": field, "boundary_prob": boundary}
    )


def collection(model: str, imagery: str) -> dict:
    details = (
        f"{model} on {imagery} with ftw-cli {version('ftw-cli')}, fields split with BoundaryVote "
        f"(fbp.FTW_2E, ftw-fbp {version('ftw-fbp')})"
    )
    return fiboa.collection(
        "ftw-cli",
        **{
            "determination:method": "auto-imagery",
            "determination:details": details,
            "schemas:custom": SCORE_SCHEMA,
        },
    )


def _starts(length: int, size: int, stride: int) -> list[int]:
    """Patch offsets from the low edge, matching torchgeo's ``GriddedPatchSampler``.

    The grid has ``ceil((length - size) / stride) + 1`` patches and is centered on the
    image, so its overhang is split between both ends.
    """
    count = math.ceil((length - size) / stride) + 1
    low = round(-(stride * (count - 1) + size - length) / 2)
    return [low + k * stride for k in range(count)]


def _prepare(pixels: np.ndarray, spec: models.Model) -> np.ndarray:
    import numpy as np

    image = np.nan_to_num(pixels.astype(np.float32) / spec.normalization)
    return image if spec.resize_factor == 1 else _upsample(image, spec.resize_factor)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Class probabilities from ``(batch, class, h, w)`` logits."""
    import numpy as np

    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _upsample(image: np.ndarray, factor: int) -> np.ndarray:
    """Bilinear upsampling with aligned corners, matching kornia's ``Resize`` used in training."""
    import numpy as np

    def axis(n: int) -> tuple[np.ndarray, np.ndarray]:
        src = np.arange(n * factor) * (n - 1) / (n * factor - 1)
        i0 = np.minimum(np.floor(src).astype(int), n - 2)
        return i0, (src - i0).astype(np.float32)

    (r0, rt), (c0, ct) = axis(image.shape[1]), axis(image.shape[2])
    rows = image[:, r0] * (1 - rt)[None, :, None] + image[:, r0 + 1] * rt[None, :, None]
    return rows[:, :, c0] * (1 - ct) + rows[:, :, c0 + 1] * ct


def _paste(scores: np.ndarray, pred: np.ndarray, w: Window, pad: int) -> None:
    """Copy ``pred`` into ``scores``, dropping ``pad`` pixels on sides not at the image edge.

    Patches can hang past the image; their outside part is clipped.
    """
    height, width = scores.shape[-2:]
    top, left = int(w.row_off), int(w.col_off)
    bottom, right = top + w.height, left + w.width
    pad_top = 0 if top <= 0 else pad
    pad_left = 0 if left <= 0 else pad
    inner_top, inner_left = top + pad_top, left + pad_left
    inner_bottom = bottom - (0 if bottom >= height else pad)
    inner_right = right - (0 if right >= width else pad)
    dst_top, dst_left = max(inner_top, 0), max(inner_left, 0)
    dst_bottom, dst_right = min(inner_bottom, height), min(inner_right, width)
    if dst_bottom <= dst_top or dst_right <= dst_left:
        return
    src_top, src_left = pad_top + dst_top - inner_top, pad_left + dst_left - inner_left
    scores[..., dst_top:dst_bottom, dst_left:dst_right] = pred[
        ...,
        src_top : src_top + dst_bottom - dst_top,
        src_left : src_left + dst_right - dst_left,
    ]


def _iso(stamp: str | None) -> str | None:
    """``2024:11:01 17:03:49`` (TIFFTAG_DATETIME) to ``2024-11-01T17:03:49Z``."""
    if stamp and len(stamp) >= 19:
        return f"{stamp[:4]}-{stamp[5:7]}-{stamp[8:10]}T{stamp[11:19]}Z"
    return None
