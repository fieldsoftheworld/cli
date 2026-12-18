import json
from datetime import UTC, date, datetime, timedelta

import pytest

from ftw_cli import (
    BBox,
    Host,
    NotFoundError,
    NotFoundReason,
    ProgressEvent,
    RemoteError,
    Scene,
    Stage,
    Unit,
    ValidationError,
    Window,
    download_scenes,
    find_scenes,
    imagery,
    search_scene,
    season_dates,
)

pytest.importorskip("pystac_client")

AMES = BBox(-93.70, 41.95, -93.60, 42.05)


def test_find_scenes_returns_the_least_cloudy_early_and_late_scenes(stac, calendar):
    calendar(start=100, end=280)
    stac(
        _item("early-cloudy", date(2023, 4, 12), cloud=15),
        _item("early-clear", date(2023, 4, 8), cloud=3),
        _item("early-half", date(2023, 4, 9), cloud=1, covers=0.4),
        _item("late-clear", date(2023, 10, 5), cloud=8),
    )
    events: list[ProgressEvent] = []
    early, late = find_scenes(AMES, 2023, on_progress=events.append)
    assert early == Scene(
        id="early-clear",
        date="2023-04-08",
        cloud_cover=3,
        href="https://stac.test/early-clear.json",
        host=Host.MSPC,
        target_date="2023-04-10",
        aoi_nodata=0.0,
        window=Window.EARLY,
    )
    assert (late.id, late.window, late.target_date) == (
        "late-clear",
        Window.LATE,
        "2023-10-07",
    )
    assert events == [ProgressEvent(Stage.FIND_SCENES, 0, None, Unit.ITEMS)]


def test_scene_dict_has_every_field_in_order(stac, calendar):
    calendar(start=100, end=280)
    stac(_item("a", date(2023, 4, 10)), _item("b", date(2023, 10, 7)))
    early, _ = find_scenes(AMES, 2023, host=Host.EARTHSEARCH)
    assert early.to_dict() == {
        "id": "a",
        "date": "2023-04-10",
        "cloud_cover": 5,
        "href": "https://stac.test/a.json",
        "host": "earthsearch",
        "target_date": "2023-04-10",
        "aoi_nodata": 0.0,
        "window": "early",
    }


def test_imagery_search_prints_each_scene_dict(stac, calendar, capsys):
    from ftw_cli.cli.main import app

    calendar(start=100, end=280)
    stac(_item("a", date(2023, 4, 10)), _item("b", date(2023, 10, 7)))
    with pytest.raises(SystemExit) as done:
        app.meta(["--json", "imagery", "search", str(AMES), "--year", "2023"])
    assert done.value.code == 0
    early, late = json.loads(capsys.readouterr().out)
    assert list(early) == [
        "id",
        "date",
        "window",
        "target_date",
        "cloud_cover",
        "aoi_nodata",
        "host",
        "href",
    ]
    assert (early["host"], early["window"], late["window"]) == ("mspc", "early", "late")


def test_search_scene_finds_one_scene_with_no_window(stac):
    stac(_item("near", date(2023, 6, 3)))
    events: list[ProgressEvent] = []
    scene = search_scene(AMES, date(2023, 6, 1), on_progress=events.append)
    assert (scene.id, scene.window, scene.target_date) == ("near", None, "2023-06-01")
    assert events == [ProgressEvent(Stage.SEARCH_SCENE, 0, None, Unit.ITEMS)]


def test_search_scene_reports_an_integer_cloud_cover_as_a_float(stac):
    stac(_item("near", date(2023, 6, 3), cloud=3))
    scene = search_scene(AMES, date(2023, 6, 1))
    assert type(scene.cloud_cover) is float
    assert scene.to_dict()["cloud_cover"] == 3.0


def test_a_window_reaching_into_the_future_raises(stac):
    stac()
    with pytest.raises(ValidationError, match="future"):
        search_scene(AMES, date.today() - timedelta(days=3))


def test_no_usable_scene_raises_not_found(stac, calendar):
    calendar(start=100, end=280)
    stac(_item("half", date(2023, 4, 10), covers=0.4))
    with pytest.raises(NotFoundError, match="covers the area") as caught:
        find_scenes(AMES, 2023, buffer_days=10, cloud_cover_max=30)
    error = caught.value
    assert (error.reason, error.window, error.found) == (
        NotFoundReason.SCENE,
        Window.EARLY,
        1,
    )
    assert (error.buffer_days, error.cloud_cover_max) == (10, 30)


def test_a_missing_late_scene_says_it_is_the_late_one(stac, calendar):
    calendar(start=100, end=280)
    stac(_item("early", date(2023, 4, 10)), _item("late", date(2023, 10, 7), cloud=90))
    with pytest.raises(NotFoundError) as caught:
        find_scenes(AMES, 2023)
    assert (caught.value.window, caught.value.found) == (Window.LATE, 0)


def test_search_scene_raises_not_found_with_no_window(stac):
    stac()
    with pytest.raises(NotFoundError) as caught:
        search_scene(AMES, date(2023, 6, 1))
    assert (caught.value.reason, caught.value.window) == (NotFoundReason.SCENE, None)


def test_a_stac_failure_raises_remote_error(monkeypatch):
    import pystac_client

    def down(url, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(pystac_client.Client, "open", down)
    with pytest.raises(RemoteError) as caught:
        search_scene(AMES, date(2023, 6, 1))
    assert caught.value.url == imagery.HOSTS[Host.MSPC][0]
    assert isinstance(caught.value.__cause__, OSError)


def test_an_unknown_host_raises_validation_error():
    with pytest.raises(ValidationError, match="host") as caught:
        Host("nasa")
    assert (caught.value.param, caught.value.actual) == ("host", "nasa")
    assert caught.value.expected == tuple(Host)


def test_season_dates_reads_the_crop_calendar(calendar):
    calendar(start=100, end=280)
    events: list[ProgressEvent] = []
    assert season_dates(AMES, 2023, on_progress=events.append) == (
        date(2023, 4, 10),
        date(2023, 10, 7),
    )
    assert events == [ProgressEvent(Stage.SEASON_DATES, 0, None, Unit.ITEMS)]


def test_a_season_that_ends_before_it_starts_runs_into_next_year(calendar):
    calendar(start=300, end=60)
    assert season_dates(AMES, 2023) == (date(2023, 10, 27), date(2024, 2, 29))


def test_no_season_raises_not_found(calendar):
    calendar(start=0, end=0)
    with pytest.raises(NotFoundError, match="growing season") as caught:
        season_dates(AMES, 2023)
    assert caught.value.reason == NotFoundReason.SEASON
    assert caught.value.window is None


def test_an_unreadable_calendar_raises_remote_error(monkeypatch, tmp_path):
    missing = str(tmp_path / "missing.tif")
    monkeypatch.setattr(imagery, "SEASON_START", missing)
    with pytest.raises(RemoteError) as caught:
        season_dates(AMES, 2023)
    assert caught.value.url == missing


@pytest.fixture
def calendar(monkeypatch, tmp_path):
    """Point the crop calendar at local rasters of one start and one end day."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    def write(start: int, end: int):
        for name, day in (("SEASON_START", start), ("SEASON_END", end)):
            path = tmp_path / f"{name}.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=4,
                height=4,
                count=1,
                dtype="uint16",
                crs="EPSG:4326",
                transform=from_bounds(-94, 41, -93, 43, 4, 4),
            ) as dst:
                dst.write(np.full((1, 4, 4), day, dtype="uint16"))
            monkeypatch.setattr(imagery, name, str(path))

    return write


@pytest.fixture
def stac(monkeypatch):
    """A STAC API holding the given items, searched by date and cloud cover."""
    import pystac_client

    def serve(*items):
        class Search:
            def __init__(self, **kwargs):
                start, end = (
                    datetime.fromisoformat(t) for t in kwargs["datetime"].split("/")
                )
                limit = kwargs["query"]["eo:cloud_cover"]["lt"]
                self.items = [
                    i
                    for i in items
                    if start <= i.datetime <= end
                    and i.properties["eo:cloud_cover"] < limit
                ]

            def item_collection(self):
                return self.items

        class Client:
            def search(self, **kwargs):
                return Search(**kwargs)

        monkeypatch.setattr(pystac_client.Client, "open", lambda url, **kw: Client())

    return serve


def _item(id: str, day: date, cloud: float = 5, covers: float = 1.0):
    """A STAC item over ``covers`` of AMES's width."""
    import pystac

    xmin, ymin, xmax, ymax = AMES.bounds
    right = xmin + covers * (xmax - xmin)
    ring = [[xmin, ymin], [right, ymin], [right, ymax], [xmin, ymax], [xmin, ymin]]
    item = pystac.Item(
        id=id,
        geometry={"type": "Polygon", "coordinates": [ring]},
        bbox=[xmin, ymin, right, ymax],
        datetime=datetime(day.year, day.month, day.day, 17, tzinfo=UTC),
        properties={"eo:cloud_cover": cloud},
    )
    item.set_self_href(f"https://stac.test/{id}.json")
    return item


MSPC_ITEM = (
    "https://planetarycomputer.microsoft.com/api/stac/v1"
    "/collections/sentinel-2-l2a/items/S2B_MSIL2A_20230408"
)
EARTHSEARCH_ITEM = (
    "https://earth-search.aws.element84.com/v1"
    "/collections/sentinel-2-c1-l2a/items/S2B_T15TVG_20230408"
)


@pytest.mark.parametrize(
    ("href", "host"),
    [(MSPC_ITEM, Host.MSPC), (EARTHSEARCH_ITEM, Host.EARTHSEARCH)],
    ids=["mspc", "earthsearch"],
)
def test_from_href_reads_the_item_and_infers_its_host(served, href, host):
    served[href] = _item("S2B", date(2023, 4, 8), cloud=3.5).to_dict()
    scene = Scene.from_href(href, window=Window.EARLY)
    assert scene == Scene(
        id="S2B",
        date="2023-04-08",
        cloud_cover=3.5,
        href=href,
        host=host,
        window=Window.EARLY,
    )


def test_from_href_measures_the_aoi_only_when_given_a_bbox(served):
    served[MSPC_ITEM] = _item("half", date(2023, 4, 8), covers=0.4).to_dict()
    assert Scene.from_href(MSPC_ITEM).aoi_nodata is None
    scene = Scene.from_href(MSPC_ITEM, bbox=AMES)
    assert (scene.aoi_nodata, scene.target_date, scene.window) == (60.0, None, None)


@pytest.mark.parametrize(
    "href",
    [
        "http://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/x",
        "S2B_MSIL2A_20230408T165849_R069_T15TVG_20230409T000000",
        "https://stac.test/items/x.json",
        "https://planetarycomputer.microsoft.com/api/stac/v10/items/x",
        "https://earth-search.aws.element84.com.evil.test/v1/items/x",
        "https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2/items/x",
        "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/x",
        "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a",
    ],
    ids=[
        "http",
        "bare-item-id",
        "other-origin",
        "other-path",
        "lookalike-domain",
        "other-collection",
        "other-host-collection",
        "collection-not-item",
    ],
)
def test_from_href_rejects_anything_but_a_known_hosts_sentinel2_item(served, href):
    # Served, so a rejection can only come from the URL check before any fetch.
    served[href] = _item("S2B", date(2023, 4, 8)).to_dict()
    with pytest.raises(ValidationError) as caught:
        Scene.from_href(href)
    assert (caught.value.param, caught.value.actual) == ("href", href)


@pytest.mark.parametrize(
    "body",
    [
        b"<html>not json</html>",
        {"type": "FeatureCollection", "features": []},
        {"type": "Feature", "geometry": None, "properties": {}},
    ],
    ids=["html", "feature-collection", "plain-geojson"],
)
def test_from_href_rejects_a_response_that_is_not_a_stac_item(served, body):
    served[MSPC_ITEM] = body
    with pytest.raises(ValidationError) as caught:
        Scene.from_href(MSPC_ITEM)
    assert caught.value.param == "href"


@pytest.mark.parametrize("status", [404, 410])
def test_from_href_rejects_an_href_with_no_item(served, status):
    served[EARTHSEARCH_ITEM] = status
    with pytest.raises(ValidationError, match=f"HTTP {status}") as caught:
        Scene.from_href(EARTHSEARCH_ITEM)
    assert (caught.value.param, caught.value.actual) == ("href", EARTHSEARCH_ITEM)


@pytest.mark.parametrize("status", [403, 429, 503])
def test_from_href_raises_remote_error_when_the_host_fails(served, status):
    served[EARTHSEARCH_ITEM] = status
    with pytest.raises(RemoteError) as caught:
        Scene.from_href(EARTHSEARCH_ITEM)
    assert caught.value.url == EARTHSEARCH_ITEM


def test_from_href_raises_remote_error_when_the_host_is_unreachable(monkeypatch):
    import urllib.error
    import urllib.request

    def unreachable(request, timeout):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(urllib.request, "urlopen", unreachable)
    with pytest.raises(RemoteError) as caught:
        Scene.from_href(EARTHSEARCH_ITEM)
    assert caught.value.url == EARTHSEARCH_ITEM


def test_from_href_raises_remote_error_when_the_response_is_cut_short(monkeypatch):
    import http.client
    import urllib.request

    class Truncated:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            raise http.client.IncompleteRead(b"")

    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: Truncated())
    with pytest.raises(RemoteError) as caught:
        Scene.from_href(EARTHSEARCH_ITEM)
    assert caught.value.url == EARTHSEARCH_ITEM
    assert isinstance(caught.value.__cause__, http.client.IncompleteRead)


@pytest.mark.integration
def test_a_pair_from_href_stacks_through_download_scenes(tmp_path):
    import rasterio

    bbox = BBox(-93.66, 41.99, -93.64, 42.01)
    early = Scene.from_href(
        "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a"
        "/items/S2A_MSIL2A_20230406T165851_R069_T15TVG_20230407T033036",
        bbox=bbox,
        window=Window.EARLY,
    )
    late = Scene.from_href(
        "https://earth-search.aws.element84.com/v1/collections/sentinel-2-c1-l2a"
        "/items/S2B_T15TVG_20231001T171824_L2A",
        bbox=bbox,
        window=Window.LATE,
    )
    assert (early.host, early.date, early.aoi_nodata) == (
        Host.MSPC,
        "2023-04-06",
        0.0,
    )
    assert (late.host, late.date, late.aoi_nodata) == (
        Host.EARTHSEARCH,
        "2023-10-01",
        0.0,
    )

    result = download_scenes([late, early], bbox, tmp_path / "imagery.tif")

    assert result.scenes == (early.id, late.id)
    with rasterio.open(result.path) as src:
        assert (src.count, src.dtypes[0], src.crs.to_string()) == (
            8,
            "uint16",
            "EPSG:32615",
        )
        assert src.read().any()


@pytest.fixture
def served(monkeypatch):
    """Answer https GETs with the JSON documents stored under their URL.

    An int stored under a URL is answered as that HTTP error status. A URL with
    nothing stored gets a 404.
    """
    import io
    import urllib.error
    import urllib.request
    from email.message import Message

    documents: dict[str, object] = {}

    def urlopen(request, timeout):
        url = request.full_url
        body = documents.get(url, 404)
        if isinstance(body, int):
            raise urllib.error.HTTPError(url, body, "error", Message(), None)
        return io.BytesIO(
            body if isinstance(body, bytes) else json.dumps(body).encode()
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return documents
