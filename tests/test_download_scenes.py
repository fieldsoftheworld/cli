import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ftw_cli import (
    BBox,
    DownloadResult,
    Host,
    OutputError,
    ProgressEvent,
    RemoteError,
    Scene,
    Stage,
    Unit,
    ValidationError,
    Window,
    download_scenes,
)

pytest.importorskip("pystac")
rasterio = pytest.importorskip("rasterio")

AMES = BBox(-93.70, 41.95, -93.60, 42.05)


def test_scenes_given_late_first_stack_early_first(scenes, tmp_path):
    early = scenes("early", Window.EARLY, fill=100)
    late = scenes("late", Window.LATE, fill=200)
    out = tmp_path / "imagery.tif"

    result = download_scenes([late, early], AMES, out)

    assert result == DownloadResult(
        path=out,
        width=result.width,
        height=result.height,
        crs="EPSG:32615",
        scenes=("early", "late"),
    )
    with rasterio.open(out) as src:
        assert (src.count, src.dtypes[0]) == (8, "uint16")
        assert (src.width, src.height) == (result.width, result.height)
        assert src.res == (10.0, 10.0)
        centers = [
            int(src.read(b)[src.height // 2, src.width // 2]) for b in range(1, 9)
        ]
    assert centers == [100, 101, 102, 103, 200, 201, 202, 203]


@pytest.mark.parametrize(
    "windows",
    [(Window.EARLY,), (Window.EARLY, None), (Window.LATE, Window.LATE)],
    ids=["one-scene", "no-window", "two-late"],
)
def test_anything_but_one_early_and_one_late_scene_raises(scenes, tmp_path, windows):
    given = [scenes(f"s{i}", w, fill=100) for i, w in enumerate(windows)]
    with pytest.raises(ValidationError) as caught:
        download_scenes(given, AMES, tmp_path / "imagery.tif")
    assert caught.value.param == "scenes"
    assert not (tmp_path / "imagery.tif").exists()


def test_progress_counts_bands_on_the_calling_thread(scenes, tmp_path):
    pair = [scenes("early", Window.EARLY, fill=1), scenes("late", Window.LATE, fill=1)]
    events, threads = [], set()

    def record(event):
        events.append(event)
        threads.add(threading.get_ident())

    download_scenes(pair, AMES, tmp_path / "imagery.tif", on_progress=record)

    assert events == [
        ProgressEvent(Stage.DOWNLOAD_SCENES, done, 8, Unit.ITEMS)
        for done in range(1, 9)
    ]
    assert threads == {threading.get_ident()}


def test_gdal_options_do_not_outlive_the_call(scenes, tmp_path):
    from rasterio.env import get_gdal_config

    pair = [scenes("early", Window.EARLY, fill=1), scenes("late", Window.LATE, fill=1)]
    download_scenes(pair, AMES, tmp_path / "imagery.tif")

    for option in (
        "GDAL_DISABLE_READDIR_ON_OPEN",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS",
        "GDAL_INGESTED_BYTES_AT_OPEN",
    ):
        assert option not in os.environ
        assert get_gdal_config(option) is None


def test_a_mixed_host_pair_reads_each_host_band_names(scenes, signed, tmp_path):
    early = scenes("pc", Window.EARLY, fill=100, host=Host.MSPC)
    # Earth Search on baseline 5.0, with its +1000 offset.
    late = scenes(
        "e84", Window.LATE, fill=1200, host=Host.EARTHSEARCH, baseline="05.00"
    )
    out = tmp_path / "imagery.tif"

    download_scenes([early, late], AMES, out)

    with rasterio.open(out) as src:
        names = [d.split()[0] for d in src.descriptions]
        centers = [
            int(src.read(b)[src.height // 2, src.width // 2]) for b in range(1, 9)
        ]
    assert names == ["B04", "B03", "B02", "B08", "red", "green", "blue", "nir"]
    assert centers == [100, 101, 102, 103, 200, 201, 202, 203]
    assert signed == ["pc"]


def test_an_unreadable_band_raises_remote_error(scenes, tmp_path):
    early = scenes("early", Window.EARLY, fill=1)
    late = scenes("late", Window.LATE, fill=1)
    (tmp_path / "late-B08.tif").write_bytes(b"not a tiff")
    with pytest.raises(RemoteError) as caught:
        download_scenes([early, late], AMES, tmp_path / "imagery.tif")
    assert caught.value.url == str(tmp_path / "late-B08.tif")


def test_a_missing_item_raises_remote_error(scenes, tmp_path):
    early = scenes("early", Window.EARLY, fill=1)
    late = scenes("late", Window.LATE, fill=1)
    (tmp_path / "late.json").unlink()
    with pytest.raises(RemoteError) as caught:
        download_scenes([early, late], AMES, tmp_path / "imagery.tif")
    assert caught.value.url == late.href


def test_an_item_without_a_band_raises_remote_error_with_its_cause(scenes, tmp_path):
    from dataclasses import replace

    early = scenes("early", Window.EARLY, fill=1)
    # Earth Search names its bands red, green, ...; this item has MSPC's B04, B03, ...
    late = replace(scenes("late", Window.LATE, fill=1), host=Host.EARTHSEARCH)
    with pytest.raises(RemoteError, match="no 'red' asset") as caught:
        download_scenes([early, late], AMES, tmp_path / "imagery.tif")
    assert caught.value.url == late.href
    assert isinstance(caught.value.__cause__, KeyError)


def _edit_properties(scene, *, drop=(), **changes) -> None:
    path = Path(scene.href)
    document = json.loads(path.read_text())
    properties = document["properties"]
    for key in drop:
        properties.pop(key, None)
    properties.update(changes)
    path.write_text(json.dumps(document))


@pytest.mark.parametrize(
    "changes",
    [
        {"drop": ("proj:epsg", "proj:code")},
        {"proj:epsg": None},
        {"proj:epsg": None, "proj:code": None},
    ],
)
def test_an_item_without_projection_metadata_raises_remote_error(
    scenes, tmp_path, changes
):
    early = scenes("early", Window.EARLY, fill=1)
    late = scenes("late", Window.LATE, fill=1)
    _edit_properties(early, **changes)
    with pytest.raises(RemoteError, match="no proj:epsg or proj:code") as caught:
        download_scenes([early, late], AMES, tmp_path / "imagery.tif")
    assert caught.value.url == early.href


def test_an_item_with_only_a_proj_code_uses_it(scenes, tmp_path):
    early = scenes("early", Window.EARLY, fill=1)
    late = scenes("late", Window.LATE, fill=1)
    _edit_properties(early, **{"proj:epsg": None, "proj:code": "EPSG:32615"})
    result = download_scenes([early, late], AMES, tmp_path / "imagery.tif")
    assert result.crs == "EPSG:32615"


def test_an_unwritable_out_raises_output_error(scenes, tmp_path):
    pair = [scenes("early", Window.EARLY, fill=1), scenes("late", Window.LATE, fill=1)]
    blocker = tmp_path / "file"
    blocker.write_text("")
    with pytest.raises(OutputError) as caught:
        download_scenes(pair, AMES, blocker / "imagery.tif")
    assert caught.value.path == blocker / "imagery.tif"


def test_imagery_download_prints_the_result_keys(scenes, monkeypatch, tmp_path, capsys):
    import json

    from ftw_cli import imagery
    from ftw_cli.cli.main import app

    pair = [scenes("early", Window.EARLY, fill=1), scenes("late", Window.LATE, fill=1)]
    monkeypatch.setattr(imagery, "find_scenes", lambda *args, **kwargs: pair)
    out = tmp_path / "imagery.tif"
    with pytest.raises(SystemExit) as done:
        app.meta(
            [
                "--json",
                "imagery",
                "download",
                str(AMES),
                "--year",
                "2023",
                "--out",
                str(out),
            ]
        )
    assert done.value.code == 0
    printed = json.loads(capsys.readouterr().out)
    assert list(printed) == ["path", "width", "height", "crs", "scenes"]
    assert (printed["path"], printed["scenes"]) == (str(out), ["early", "late"])


@pytest.fixture
def signed(monkeypatch):
    """Ids of the items passed to Planetary Computer's signer, which returns them as is."""
    import planetary_computer

    ids: list[str] = []

    def sign(item):
        ids.append(item.id)
        return item

    monkeypatch.setattr(planetary_computer, "sign", sign)
    return ids


@pytest.fixture
def scenes(tmp_path, signed):
    """Make a scene whose bands are local rasters over AMES, band ``i`` filled with ``fill + i``.

    The STAC item is written beside them; ``host`` picks the asset names, and
    ``baseline`` sets its processing baseline.
    """
    import numpy as np
    import pystac
    from rasterio.transform import from_origin

    bands = {
        Host.MSPC: ["B04", "B03", "B02", "B08"],
        Host.EARTHSEARCH: ["red", "green", "blue", "nir"],
    }

    def make(
        id: str,
        window: Window | None,
        *,
        fill: int,
        host: Host = Host.MSPC,
        baseline: str = "03.01",
    ) -> Scene:
        xmin, ymin, xmax, ymax = AMES.bounds
        ring = [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]]
        when = datetime(2023, 4 if window == Window.EARLY else 10, 8, tzinfo=UTC)
        item = pystac.Item(
            id=id,
            geometry={"type": "Polygon", "coordinates": [ring]},
            bbox=list(AMES.bounds),
            datetime=when,
            properties={"proj:epsg": 32615, "s2:processing_baseline": baseline},
        )
        for i, band in enumerate(bands[host]):
            path = tmp_path / f"{id}-{band}.tif"
            # 20 km of UTM zone 15N around Ames, at 10 m.
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=2000,
                height=2000,
                count=1,
                dtype="uint16",
                crs="EPSG:32615",
                transform=from_origin(435000, 4660000, 10, 10),
            ) as dst:
                dst.write(np.full((1, 2000, 2000), fill + i, dtype="uint16"))
            item.add_asset(band, pystac.Asset(href=str(path)))
        href = tmp_path / f"{id}.json"
        item.set_self_href(str(href))
        item.save_object(include_self_link=False, dest_href=str(href))
        return Scene(
            id=id,
            date=when.date().isoformat(),
            cloud_cover=1.0,
            href=str(href),
            host=host,
            window=window,
        )

    return make
