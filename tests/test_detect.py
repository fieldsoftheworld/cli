import pytest

from ftw_cli import (
    BBox,
    DetectResult,
    DownloadResult,
    Host,
    ModelName,
    PolygonizeResult,
    PredictResult,
    ProgressEvent,
    RemoteError,
    Scene,
    Stage,
    Unit,
    ValidationError,
    Window,
    detect,
    imagery,
    inference,
)
from ftw_cli.extras import missing

pytestmark = pytest.mark.skipif(
    bool(missing("inference")), reason="needs the inference extra"
)

BOX = BBox(-93.7, 42.0, -93.6, 42.1)
SCENES = [
    Scene(
        "S2A_early", "2024-05-01", 1.0, "https://stac/a", Host.MSPC, window=Window.EARLY
    ),
    Scene(
        "S2B_late", "2024-10-01", 2.0, "https://stac/b", Host.MSPC, window=Window.LATE
    ),
]


@pytest.fixture
def stages(monkeypatch):
    """Stub each primitive; record its call and send the event a real one would."""
    calls: list[tuple] = []

    def find_scenes(bbox, year, *, host, buffer_days, cloud_cover_max, on_progress):
        calls.append(("find_scenes", bbox, year, host, buffer_days, cloud_cover_max))
        if on_progress:
            on_progress(ProgressEvent(Stage.FIND_SCENES, 0, None, Unit.ITEMS))
        return SCENES

    def download_scenes(scenes, bbox, out, *, on_progress):
        calls.append(("download_scenes", scenes, bbox, out))
        if on_progress:
            on_progress(ProgressEvent(Stage.DOWNLOAD_SCENES, 8, 8, Unit.ITEMS))
        out.write_bytes(b"imagery")
        return DownloadResult(out, 10, 10, "EPSG:32615", ("S2A_early", "S2B_late"))

    def predict(input, out, *, model, on_progress):
        calls.append(("predict", input, out, model))
        if on_progress:
            on_progress(ProgressEvent(Stage.PREDICT, 1, 1, Unit.ITEMS))
        out.write_bytes(b"scores")
        return PredictResult(out, ModelName.PRUE_CCBY_B5, 1)

    def polygonize(input, out, **kwargs):
        on_progress = kwargs.pop("on_progress")
        calls.append(("polygonize", input, out, kwargs))
        if on_progress:
            on_progress(ProgressEvent(Stage.POLYGONIZE, 0, None, Unit.ITEMS))
        return PolygonizeResult(out, 42, "EPSG:4326")

    monkeypatch.setattr(imagery, "find_scenes", find_scenes)
    monkeypatch.setattr(imagery, "download_scenes", download_scenes)
    monkeypatch.setattr(inference, "predict", predict)
    monkeypatch.setattr(inference, "polygonize", polygonize)
    return calls


def test_detect_runs_each_stage_in_order_and_returns_its_card(stages, tmp_path):
    events: list[ProgressEvent] = []
    out = tmp_path / "fields.gpkg"
    result = detect(
        BOX,
        out,
        year=2024,
        min_area=100.0,
        max_area=1e6,
        simplify=5.0,
        host=Host.EARTHSEARCH,
        buffer_days=7,
        cloud_cover_max=10.0,
        on_progress=events.append,
    )

    assert [call[0] for call in stages] == [
        "find_scenes",
        "download_scenes",
        "predict",
        "polygonize",
    ]
    assert stages[0][1:] == (BOX, 2024, Host.EARTHSEARCH, 7, 10.0)
    _, scenes, bbox, imagery_tif = stages[1]
    assert (scenes, bbox) == (SCENES, BOX)
    assert stages[2][1:] == (imagery_tif, imagery_tif.with_name("scores.tif"), None)
    assert stages[3][1:] == (
        imagery_tif.with_name("scores.tif"),
        out,
        {
            "simplify": 5.0,
            "min_area": 100.0,
            "max_area": 1e6,
            "crs": "4326",
            "area": BOX,
        },
    )
    assert [e.stage for e in events] == [
        Stage.FIND_SCENES,
        Stage.DOWNLOAD_SCENES,
        Stage.PREDICT,
        Stage.POLYGONIZE,
    ]
    assert result == DetectResult(
        path=out,
        fields=42,
        crs="EPSG:4326",
        model=ModelName.PRUE_CCBY_B5,
        scenes=("S2A_early", "S2B_late"),
        rasters_dir=None,
    )


@pytest.mark.parametrize(
    ("out", "crs", "param"),
    [("fields.shp", "4326", "out"), ("fields.gpkg", "999999", "crs")],
)
def test_a_bad_out_or_crs_fails_before_any_network_call(
    stages, tmp_path, out, crs, param
):
    with pytest.raises(ValidationError) as caught:
        detect(BOX, tmp_path / out, year=2024, crs=crs)
    assert caught.value.param == param
    assert stages == []


@pytest.mark.parametrize("simplify", [float("nan"), float("inf"), -1.0])
def test_a_bad_simplify_fails_before_any_network_call(stages, tmp_path, simplify):
    with pytest.raises(ValidationError) as caught:
        detect(BOX, tmp_path / "fields.gpkg", year=2024, simplify=simplify)
    assert caught.value.param == "simplify"
    assert stages == []


@pytest.fixture
def scratch(monkeypatch, tmp_path):
    """The system temp directory, moved where the test can see what is left in it."""
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(tmp))
    return tmp


def test_without_rasters_dir_no_temp_files_remain_after_success(
    stages, scratch, tmp_path
):
    result = detect(BOX, tmp_path / "fields.gpkg", year=2024)
    _, _, _, imagery_tif = stages[1]
    assert imagery_tif.parent.parent == scratch
    assert list(scratch.iterdir()) == []
    assert result.rasters_dir is None


def test_without_rasters_dir_no_temp_files_remain_after_failure(
    stages, scratch, tmp_path, monkeypatch
):
    def fails(*args, **kwargs):
        raise RemoteError("STAC API down", url="https://stac")

    monkeypatch.setattr(inference, "predict", fails)
    with pytest.raises(RemoteError):
        detect(BOX, tmp_path / "fields.gpkg", year=2024)
    assert [call[0] for call in stages] == ["find_scenes", "download_scenes"]
    assert list(scratch.iterdir()) == []


def test_rasters_dir_keeps_imagery_and_scores_under_fixed_names(
    stages, scratch, tmp_path
):
    keep = tmp_path / "rasters"
    keep.mkdir()
    result = detect(BOX, tmp_path / "fields.gpkg", year=2024, rasters_dir=keep)
    assert sorted(p.name for p in keep.iterdir()) == ["imagery.tif", "scores.tif"]
    assert result.rasters_dir == keep
    assert result.to_dict()["rasters_dir"] == str(keep)
    assert list(scratch.iterdir()) == []
