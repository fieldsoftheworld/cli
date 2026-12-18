import json
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("onnxruntime")

import numpy as np
from rasterio.windows import Window

from ftw_cli import (
    ModelName,
    OutputError,
    ProgressEvent,
    Stage,
    Unit,
    ValidationError,
    inference,
    vectors,
)


def test_patch_grid_is_centered_like_torchgeo():
    # 1118 px with 512 px patches and stride 448: ceil(606 / 448) + 1 = 3 patches spanning
    # 1408 px, so the 290 px overhang is split evenly between both ends.
    assert inference._starts(1118, 512, 448) == [-145, 303, 751]


def test_upsample_aligns_corners():
    # kornia's Resize (used in training) keeps the corner pixels and spaces samples evenly.
    image = np.array([[[0.0, 3.0]]], dtype=np.float32)
    assert np.allclose(inference._upsample(image, 2)[0, 0], [0.0, 1.0, 2.0, 3.0])


def _scores(path, field, boundary):
    """Write ``field`` and ``boundary`` (uint8, p * 255) as a 10 m UTM GeoTIFF."""
    height, width = field.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=2,
        dtype="uint8",
        crs="EPSG:32615",
        transform=rasterio.transform.from_origin(400_000, 4_650_000, 10, 10),
    ) as dst:
        dst.write(np.stack([field, boundary]))
    return path


def test_polygonize_measures_meters_and_writes_wgs84(tmp_path):
    field = np.zeros((40, 40), dtype=np.uint8)
    field[10:30, 10:30] = 230  # 20 x 20 pixels at 10 m = 40,000 m²
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))

    result = inference.polygonize(
        path, tmp_path / "fields.parquet", simplify=0, min_area=0
    )

    assert result.fields == 1
    table = pq.read_table(tmp_path / "fields.parquet")
    assert table.column("metrics:area")[0].as_py() == pytest.approx(40_000)
    geo = json.loads(table.schema.metadata[b"geo"])["columns"]["geometry"]
    assert "crs" not in geo  # GeoParquet's default, OGC:CRS84
    collection = json.loads(table.schema.metadata[b"collection"])
    assert (
        "https://fiboa.org/specification/v0.3.0/schema.yaml"
        in collection["schemas"]["ftw-cli"]
    )
    assert collection["determination:method"] == "auto-imagery"
    # The 2nd Edition's score: mean field probability (230/255) x 100, rounded.
    row = table.to_pylist()[0]
    assert row["score"] == 90
    assert row["field_prob"] == pytest.approx(230 / 255)
    assert row["boundary_prob"] == 0
    assert "score" in collection["schemas:custom"]["properties"]
    assert geo["geometry_types"] == ["Polygon"]


def test_a_field_in_pieces_keeps_its_largest_polygon(tmp_path, monkeypatch):
    instances = np.zeros((40, 40), dtype=np.int32)
    instances[0:20, 0:20] = 1  # 40,000 m²
    instances[30:35, 30:35] = 1  # the same field's 2,500 m² stray piece
    monkeypatch.setattr("fbp.run_windowed", lambda *args, **kwargs: instances)
    field = np.where(instances > 0, 255, 0).astype(np.uint8)
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))

    out = tmp_path / "fields.parquet"
    assert inference.polygonize(path, out, simplify=0, min_area=0).fields == 1
    row = pq.read_table(out).to_pylist()[0]
    assert row["metrics:area"] == pytest.approx(40_000)
    assert row["score"] == 100


def test_polygonize_filters_fields_by_area(tmp_path):
    field = np.zeros((40, 60), dtype=np.uint8)
    field[5:25, 5:25] = 230  # 20 x 20 px at 10 m = 40,000 m²
    field[30:35, 40:45] = 230  # 5 x 5 px = 2,500 m²
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))

    def count(**filters) -> int:
        out = tmp_path / "fields.parquet"
        return inference.polygonize(path, out, simplify=0, **filters).fields

    assert count() == 2
    assert count(min_area=10_000) == 1
    assert count(max_area=10_000) == 1
    assert count(min_area=50_000) == 0


def test_polygonize_splits_touching_fields_at_the_boundary(tmp_path):
    # Two fields share an edge; a one-pixel predicted boundary between them keeps them apart.
    field = np.zeros((40, 60), dtype=np.uint8)
    field[10:30, 10:50] = 230
    boundary = np.zeros_like(field)
    boundary[10:30, 30] = 230
    field[10:30, 30] = 20
    path = _scores(tmp_path / "scores.tif", field, boundary)

    result = inference.polygonize(
        path, tmp_path / "fields.parquet", simplify=0, min_area=0
    )

    assert result.fields == 2


def test_polygonize_rejects_a_single_band_raster(tmp_path):
    path = tmp_path / "classes.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=1,
        dtype="uint8",
        crs="EPSG:32615",
        transform=rasterio.transform.from_origin(0, 0, 10, 10),
    ) as dst:
        dst.write(np.zeros((1, 8, 8), dtype=np.uint8))
    with pytest.raises(ValidationError, match="expected field and boundary") as error:
        inference.polygonize(path, tmp_path / "fields.parquet")
    assert (error.value.param, error.value.expected, error.value.actual) == (
        "input",
        2,
        1,
    )


def test_softmax_and_paste_keep_both_score_bands():
    logits = np.zeros((1, 3, 4, 4), dtype=np.float32)
    logits[0, 1] = 10
    probs = inference._softmax(logits)
    assert np.allclose(probs.sum(axis=1), 1) and probs[0, 1].min() > 0.99
    scores = np.zeros((2, 4, 4), dtype=np.uint8)
    inference._paste(
        scores,
        np.full((2, 4, 4), 7, np.uint8),
        Window.from_slices((0, 4), (0, 4)),
        1,
    )
    assert (scores == 7).all()


@pytest.mark.parametrize("suffix", [".gpkg", ".geojson", ".fgb"])
def test_polygonize_writes_gdal_formats_in_wgs84(tmp_path, suffix):
    import duckdb

    field = np.zeros((40, 40), dtype=np.uint8)
    field[10:30, 10:30] = 230
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))
    out = tmp_path / f"fields{suffix}"
    out.write_text("stale")  # an existing file is replaced, not appended to

    assert inference.polygonize(path, out, simplify=0, min_area=0).fields == 1

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    [(rows, area)] = con.execute(
        'select count(*), any_value("metrics:area") from ST_Read(?)', [str(out)]
    ).fetchall()
    assert (rows, area) == (1, pytest.approx(40_000))
    [(srs,)] = con.execute(
        "select layers[1].geometry_fields[1].crs.auth_code from ST_Read_Meta(?)",
        [str(out)],
    ).fetchall()
    assert srs == "4326"


def test_polygonize_rejects_unknown_formats_before_reading(tmp_path):
    with pytest.raises(ValidationError, match="unsupported format '.shp'"):
        inference.polygonize(tmp_path / "missing.tif", tmp_path / "fields.shp")


@pytest.mark.parametrize(("crs", "code"), [("3857", 3857), ("utm", 32615)])
def test_polygonize_writes_the_requested_crs(tmp_path, crs, code):
    import duckdb

    field = np.zeros((40, 40), dtype=np.uint8)
    field[10:30, 10:30] = 230
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))

    parquet = inference.polygonize(
        path, tmp_path / "f.parquet", simplify=0, min_area=0, crs=crs
    )
    geo = json.loads(pq.read_schema(tmp_path / "f.parquet").metadata[b"geo"])
    assert parquet.crs == f"EPSG:{code}"
    assert geo["columns"]["geometry"]["crs"]["id"]["code"] == code

    inference.polygonize(path, tmp_path / "f.gpkg", simplify=0, min_area=0, crs=crs)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    [(srs,)] = con.execute(
        "select layers[1].geometry_fields[1].crs.auth_code from ST_Read_Meta(?)",
        [str(tmp_path / "f.gpkg")],
    ).fetchall()
    assert srs == str(code)


def test_polygonize_keeps_only_fields_in_the_area_polygon(tmp_path):
    import duckdb

    from ftw_cli.areas import BBox

    field = np.zeros((40, 80), dtype=np.uint8)
    field[10:30, 10:30] = 230  # x 400,100-400,300 m
    field[10:30, 50:70] = 230  # x 400,500-400,700 m
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; SET geometry_always_xy = true")
    [(wkt,)] = con.execute(
        "select ST_AsText(ST_Transform(ST_MakeEnvelope(400000, 4649600, 400400, "
        "4650000), 'EPSG:32615', 'EPSG:4326'))"
    ).fetchall()
    area = BBox(-180, -90, 180, 90, shape=wkt)

    kept = inference.polygonize(
        path, tmp_path / "f.parquet", simplify=0, min_area=0, area=area
    )
    every = inference.polygonize(path, tmp_path / "all.parquet", simplify=0, min_area=0)

    assert (kept.fields, every.fields) == (1, 2)


def test_polygonize_keeps_only_fields_in_a_plain_bbox(tmp_path):
    from ftw_cli.areas import BBox

    field = np.zeros((40, 80), dtype=np.uint8)
    field[10:30, 10:30] = 230  # x 400,100-400,300 m
    field[10:30, 50:70] = 230  # x 400,500-400,700 m
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))
    [bounds] = (
        vectors.connect()
        .execute(
            "select ST_XMin(g), ST_YMin(g), ST_XMax(g), ST_YMax(g) from (select "
            "ST_Transform(ST_MakeEnvelope(400000, 4649600, 400400, 4650000), "
            "'EPSG:32615', 'EPSG:4326') as g)"
        )
        .fetchall()
    )

    kept = inference.polygonize(
        path, tmp_path / "f.parquet", simplify=0, min_area=0, area=BBox(*bounds)
    )

    assert kept.fields == 1


def test_polygonize_rejects_a_bad_simplify_before_reading(tmp_path):
    for simplify in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValidationError) as caught:
            inference.polygonize(
                tmp_path / "missing.tif",
                tmp_path / "fields.parquet",
                simplify=simplify,
            )
        assert caught.value.param == "simplify"
        assert str(caught.value.actual) == str(simplify)


def test_polygonize_rejects_an_unknown_crs_before_reading(tmp_path):
    with pytest.raises(ValidationError) as error:
        inference.polygonize(
            tmp_path / "missing.tif", tmp_path / "f.parquet", crs="999999"
        )
    assert error.value.param == "crs"


def test_polygonize_rejects_a_raster_in_degrees(tmp_path):
    path = tmp_path / "scores.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=2,
        dtype="uint8",
        crs="EPSG:4326",
        transform=rasterio.transform.from_origin(-93, 42, 0.0001, 0.0001),
    ) as dst:
        dst.write(np.zeros((2, 8, 8), dtype=np.uint8))
    with pytest.raises(ValidationError, match="projected CRS") as error:
        inference.polygonize(path, tmp_path / "fields.parquet")
    assert error.value.param == "input"


def test_polygonize_rejects_a_missing_input(tmp_path):
    with pytest.raises(ValidationError, match="not a file") as error:
        inference.polygonize(tmp_path / "missing.tif", tmp_path / "f.parquet")
    assert error.value.param == "input"


def test_polygonize_rejects_an_input_that_is_not_a_raster(tmp_path):
    path = tmp_path / "scores.tif"
    path.write_text("not a raster")
    with pytest.raises(ValidationError, match="can't read") as error:
        inference.polygonize(path, tmp_path / "f.parquet")
    assert error.value.param == "input"


def test_polygonize_result_card_counts_the_written_fields(tmp_path):
    import duckdb

    field = np.zeros((40, 80), dtype=np.uint8)
    field[10:30, 10:30] = 230
    field[10:30, 50:70] = 230
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))
    out = tmp_path / "fields.geojson"
    events = []

    result = inference.polygonize(
        path, out, simplify=0, min_area=0, on_progress=events.append
    )

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    [(rows,)] = con.execute("select count(*) from ST_Read(?)", [str(out)]).fetchall()
    assert result == inference.PolygonizeResult(path=out, fields=2, crs="EPSG:4326")
    assert rows == 2
    assert result.to_dict() == {"path": str(out), "fields": 2, "crs": "EPSG:4326"}
    assert events == [ProgressEvent(Stage.POLYGONIZE, 0, None, Unit.ITEMS)]


def test_polygonize_reports_an_unwritable_out(tmp_path):
    field = np.zeros((40, 40), dtype=np.uint8)
    field[10:30, 10:30] = 230
    path = _scores(tmp_path / "scores.tif", field, np.zeros_like(field))
    blocker = tmp_path / "file"
    blocker.write_text("")
    with pytest.raises(OutputError) as caught:
        inference.polygonize(path, blocker / "fields.parquet", min_area=0)
    assert caught.value.path == blocker / "fields.parquet"


def _imagery(path, bands=8, size=128):
    """A ``bands``-band uint16 GeoTIFF, ``size`` px square, at 10 m in UTM."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=bands,
        dtype="uint16",
        crs="EPSG:32615",
        transform=rasterio.transform.from_origin(400_000, 4_650_000, 10, 10),
    ) as dst:
        dst.write(np.full((bands, size, size), 1000, dtype=np.uint16))
    return path


class _Session:
    """Stands in for an onnxruntime session: every pixel is a field.

    ``run`` raises when the session's first provider is in ``run_fails``.
    """

    def __init__(self, providers, run_fails=frozenset()):
        self.providers = providers
        self.run_fails = run_fails

    def get_inputs(self):
        return [SimpleNamespace(name="image")]

    def run(self, _, feeds):
        if self.providers[0] in self.run_fails:
            raise RuntimeError(f"{self.providers[0]} failed mid-run")
        images = feeds["image"]
        logits = np.zeros((images.shape[0], 3, *images.shape[2:]), np.float32)
        logits[:, 1] = 20
        return [logits]


@pytest.fixture
def onnx(monkeypatch, tmp_path):
    """Fake onnxruntime with CUDA and CPU listed.

    ``fails`` names providers whose sessions fail to start; ``run_fails`` those whose
    sessions start but fail when run.
    """
    import onnxruntime as ort

    weights = tmp_path / "weights.onnx"
    weights.write_bytes(b"")
    monkeypatch.setattr(
        "ftw_cli.models.download_model", lambda name, on_progress=None: weights
    )
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    state = SimpleNamespace(fails=set(), run_fails=set(), opened=[])

    def session(path, providers):
        state.opened.append(providers)
        if state.fails & set(providers[:1]):
            raise RuntimeError(f"{providers[0]} is unavailable")
        return _Session(providers, frozenset(state.run_fails))

    monkeypatch.setattr(ort, "InferenceSession", session)
    return state


def test_predict_rejects_a_four_band_stack_before_opening_a_session(tmp_path, onnx):
    imagery = _imagery(tmp_path / "imagery.tif", bands=4)

    with pytest.raises(ValidationError) as caught:
        inference.predict(imagery, tmp_path / "scores.tif")

    error = caught.value
    assert (error.param, error.expected, error.actual) == ("input", 8, 4)
    assert onnx.opened == []


@pytest.mark.parametrize("batch_size", [0, -2])
def test_predict_rejects_a_batch_size_below_one_before_opening_a_session(
    tmp_path, onnx, batch_size
):
    imagery = _imagery(tmp_path / "imagery.tif")
    with pytest.raises(ValidationError) as caught:
        inference.predict(imagery, tmp_path / "scores.tif", batch_size=batch_size)
    assert (caught.value.param, caught.value.actual) == ("batch_size", batch_size)
    assert onnx.opened == []


@pytest.mark.parametrize("patch_size", [0, -32])
def test_predict_rejects_a_non_positive_patch_size_before_opening_a_session(
    tmp_path, onnx, patch_size
):
    imagery = _imagery(tmp_path / "imagery.tif")
    with pytest.raises(ValidationError) as caught:
        inference.predict(imagery, tmp_path / "scores.tif", patch_size=patch_size)
    assert (caught.value.param, caught.value.actual) == ("patch_size", patch_size)
    assert onnx.opened == []


def test_predict_rejects_a_missing_input(tmp_path, onnx):
    with pytest.raises(ValidationError) as caught:
        inference.predict(tmp_path / "missing.tif", tmp_path / "scores.tif")
    assert caught.value.param == "input"
    assert onnx.opened == []


def test_predict_rejects_imagery_under_128_pixels(tmp_path, onnx):
    imagery = _imagery(tmp_path / "imagery.tif", size=100)
    with pytest.raises(ValidationError, match="at least 128 pixels"):
        inference.predict(imagery, tmp_path / "scores.tif")
    assert onnx.opened == []


def test_predict_runs_small_imagery_with_a_patch_size_that_fits(tmp_path, onnx):
    imagery = _imagery(tmp_path / "imagery.tif", size=100)
    result = inference.predict(imagery, tmp_path / "scores.tif", patch_size=96)
    assert result.patches > 0


def test_predict_rejects_a_patch_size_larger_than_the_imagery(tmp_path, onnx):
    imagery = _imagery(tmp_path / "imagery.tif")
    with pytest.raises(ValidationError) as caught:
        inference.predict(imagery, tmp_path / "scores.tif", patch_size=256)
    assert (caught.value.param, caught.value.actual) == ("patch_size", 256)
    assert onnx.opened == []


def test_predict_writes_field_and_boundary_scores(tmp_path, onnx):
    from ftw_cli.inference import PredictResult

    imagery = _imagery(tmp_path / "imagery.tif")
    events = []

    result = inference.predict(
        imagery,
        tmp_path / "scores.tif",
        model=ModelName.PRUE_CCBY_B3,
        on_progress=events.append,
    )

    assert result == PredictResult(tmp_path / "scores.tif", ModelName.PRUE_CCBY_B3, 1)
    assert result.to_dict() == {
        "path": str(tmp_path / "scores.tif"),
        "model": "prue-ccby-b3",
        "patches": 1,
    }
    with rasterio.open(result.path) as src:
        assert src.descriptions == ("field", "boundary")
        assert src.tags()["FTW_MODEL"] == "prue-ccby-b3"
        field, boundary = src.read()
    assert (field == 255).all() and (boundary == 0).all()
    assert [(e.stage, e.done, e.total, e.unit) for e in events] == [
        (Stage.PREDICT, 1, 1, Unit.ITEMS)
    ]


def test_predict_falls_back_to_cpu_when_cuda_fails(tmp_path, onnx):
    onnx.fails = {"CUDAExecutionProvider"}
    imagery = _imagery(tmp_path / "imagery.tif")

    result = inference.predict(imagery, tmp_path / "scores.tif")

    assert result.path.exists()
    assert onnx.opened[-1] == ["CPUExecutionProvider"]


def test_predict_retries_on_cpu_when_cuda_fails_mid_run(tmp_path, onnx):
    onnx.run_fails = {"CUDAExecutionProvider"}
    imagery = _imagery(tmp_path / "imagery.tif")

    result = inference.predict(imagery, tmp_path / "scores.tif")

    with rasterio.open(result.path) as src:
        field, _ = src.read()
    assert (field == 255).all()
    assert onnx.opened == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]


def test_a_bug_in_a_model_call_propagates_without_a_cpu_retry(
    tmp_path, onnx, monkeypatch
):
    def run(self, _, feeds):
        raise TypeError("a bug, not an onnxruntime failure")

    monkeypatch.setattr(_Session, "run", run)
    imagery = _imagery(tmp_path / "imagery.tif")

    with pytest.raises(TypeError):
        inference.predict(imagery, tmp_path / "scores.tif")
    assert onnx.opened == [["CUDAExecutionProvider", "CPUExecutionProvider"]]


def test_predict_raises_model_error_when_cpu_also_fails_mid_run(tmp_path, onnx):
    from ftw_cli import ModelError

    onnx.run_fails = {"CUDAExecutionProvider", "CPUExecutionProvider"}
    imagery = _imagery(tmp_path / "imagery.tif")

    with pytest.raises(ModelError) as caught:
        inference.predict(
            imagery, tmp_path / "scores.tif", model=ModelName.PRUE_CCBY_B3
        )

    assert caught.value.model == "prue-ccby-b3"
    assert "CPUExecutionProvider failed mid-run" in str(caught.value.__cause__)
    assert not (tmp_path / "scores.tif").exists()


def test_predict_raises_model_error_when_every_provider_fails(tmp_path, onnx):
    from ftw_cli import ModelError

    onnx.fails = {"CUDAExecutionProvider", "CPUExecutionProvider"}
    imagery = _imagery(tmp_path / "imagery.tif")

    with pytest.raises(ModelError) as caught:
        inference.predict(
            imagery, tmp_path / "scores.tif", model=ModelName.PRUE_CCBY_B7
        )

    assert caught.value.model == "prue-ccby-b7"
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert not (tmp_path / "scores.tif").exists()


def test_predict_without_a_model_uses_the_flagged_default(tmp_path, onnx, monkeypatch):
    from dataclasses import replace

    from ftw_cli import models

    for name, model in models.MODELS.items():
        flagged = replace(model, default=name == ModelName.PRUE_CCBY_B7)
        monkeypatch.setitem(models.MODELS, name, flagged)
    imagery = _imagery(tmp_path / "imagery.tif")

    assert inference.predict(imagery, tmp_path / "scores.tif").model == "prue-ccby-b7"


def test_predict_raises_output_error_when_out_cannot_be_written(tmp_path, onnx):
    imagery = _imagery(tmp_path / "imagery.tif")
    blocker = tmp_path / "file"
    blocker.write_text("")

    with pytest.raises(OutputError) as caught:
        inference.predict(imagery, blocker / "scores.tif")
    assert caught.value.path == blocker / "scores.tif"
