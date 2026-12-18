import io
import json
from decimal import Decimal

import duckdb
import pytest

from ftw_cli import NotFoundError, RemoteError, ValidationError, areas, ftw2e, vectors
from ftw_cli.areas import BBox
from ftw_cli.cli import args
from ftw_cli.cli import geocode as places
from ftw_cli.cli.args import parse_area

# A triangle over part of Ames, Iowa: the lower-left half of its bbox.
TRIANGLE = [[-93.70, 41.95], [-93.60, 41.95], [-93.70, 42.05], [-93.70, 41.95]]


@pytest.fixture
def con():
    return vectors.connect()


@pytest.fixture
def geojson(tmp_path):
    path = tmp_path / "area.geojson"
    feature = {"type": "Polygon", "coordinates": [TRIANGLE]}
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "properties": {}, "geometry": feature}
                ],
            }
        )
    )
    return path


def test_polygon_files_read_to_the_same_wgs84_area(con, geojson, tmp_path):
    for suffix, options in [
        (".gpkg", "format gdal, driver 'GPKG', srs 'EPSG:3857'"),
        (".parquet", "format parquet"),
    ]:
        column = "geom" if suffix == ".gpkg" else "geometry"
        con.execute(
            f"""copy (select ST_SetCRS(ST_Transform(geom, 'EPSG:4326', 'EPSG:3857'), 'EPSG:3857')
                      as {column} from ST_Read('{geojson}'))
                to '{tmp_path / f"area{suffix}"}' ({options})"""
        )
    boxes = [
        areas.from_file(p).bbox
        for p in (geojson, tmp_path / "area.gpkg", tmp_path / "area.parquet")
    ]
    for box in boxes:
        assert box.bounds == pytest.approx((-93.70, 41.95, -93.60, 42.05), abs=1e-6)
        assert box.shape and box.shape.startswith("POLYGON")
    assert "ST_GeomFromText" in areas.envelope(boxes[0])


POINT = (
    '{"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},'
    ' "geometry": {"type": "Point", "coordinates": [1, 2]}}]}'
)


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("gone.geojson", None),
        ("bad.gpkg", "garbage"),
        ("bad.parquet", "garbage"),
        ("point.geojson", POINT),
    ],
)
def test_an_unusable_area_file_is_a_validation_error(tmp_path, name, content):
    path = tmp_path / name
    if content is not None:
        path.write_text(content)
    with pytest.raises(ValidationError) as caught:
        areas.from_file(path)
    assert caught.value.param == "area"


def test_area_arguments_pick_bbox_file_or_place(geojson, tmp_path, monkeypatch):
    monkeypatch.setattr(args, "geocode", lambda q: pytest.fail("geocoded a file"))
    assert parse_area(str(geojson)).shape
    assert parse_area("-93.7,41.95,-93.6,42.05").shape is None
    with pytest.raises(ValidationError, match="no such file"):
        parse_area(str(tmp_path / "missing.geojson"))


def test_queries_keep_only_fields_in_the_polygon(con, geojson):
    # One field inside the triangle, one inside its bbox but outside the triangle.
    con.execute(
        """create table fields as
           select id, geometry, struct_pack(xmin := ST_XMin(geometry), ymin := ST_YMin(geometry),
                                            xmax := ST_XMax(geometry), ymax := ST_YMax(geometry)) as bbox
           from (values ('inside', ST_MakeEnvelope(-93.69, 41.96, -93.68, 41.97)),
                        ('corner', ST_MakeEnvelope(-93.62, 42.03, -93.61, 42.04))) t(id, geometry)"""
    )
    area = areas.from_file(geojson).bbox
    box = BBox(*area.bounds)
    pick = "select id from fields where {} order by id"
    assert con.execute(pick.format(ftw2e._in_bbox(box))).fetchall() == [
        ("corner",),
        ("inside",),
    ]
    assert con.execute(pick.format(ftw2e._in_bbox(area))).fetchall() == [("inside",)]


@pytest.mark.parametrize(
    "text",
    [
        "-93.6,41.95,-93.7,42.05",  # xmin > xmax
        "41.95,-93.7,42.05,-93.6",  # lat/lon swapped
        "-93.7,41.95,-93.6",
    ],
)
def test_bbox_rejects_malformed(text: str):
    with pytest.raises(ValidationError):
        BBox.parse(text)


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FTW_CACHE_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("-93.7,41.95,-93.6,42.05", True),
        (" 1.55, 48.2 ,1.7,48.3 ", True),
        ("Ames, Iowa", False),
        ("1,2,3", True),  # malformed, but still a bbox, not a place
    ],
)
def test_is_bbox(text, expected):
    assert args.is_bbox(text) is expected


def test_geocode_reads_nominatim_axis_order_and_caches(cache, monkeypatch):
    # Nominatim's boundingbox is [south, north, west, east].
    hit = [
        {
            "display_name": "Story County",
            "boundingbox": ["41.86", "42.21", "-93.70", "-93.23"],
        }
    ]
    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(json.dumps(hit).encode())

    monkeypatch.setattr(places.urllib.request, "urlopen", urlopen)
    first = places.geocode("Story County,  Iowa")
    second = places.geocode("story county, iowa")

    assert (
        first
        == second
        == areas.Place("Story County", BBox(-93.70, 41.86, -93.23, 42.21))
    )
    assert len(calls) == 1  # the second lookup is served from the cache
    assert (cache / "places.json").exists()


@pytest.mark.parametrize("damaged", [b'{"story county": ', b"\xff\xfe", b"[]"])
def test_geocode_replaces_a_damaged_cache(cache, monkeypatch, damaged):
    (cache / "places.json").write_bytes(damaged)
    hit = [
        {
            "display_name": "Story County",
            "boundingbox": ["41.86", "42.21", "-93.70", "-93.23"],
        }
    ]
    monkeypatch.setattr(
        places.urllib.request,
        "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(hit).encode()),
    )

    assert places.geocode("Story County").name == "Story County"
    assert "story county" in json.loads((cache / "places.json").read_text())


def test_geocode_widens_a_village_to_a_useful_box(monkeypatch):
    hit = [
        {
            "display_name": "A village",
            "boundingbox": ["48.250", "48.251", "1.600", "1.601"],
        }
    ]
    monkeypatch.setattr(
        places.urllib.request,
        "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(hit).encode()),
    )
    box = places.geocode("a village").bbox
    assert box.ymax - box.ymin == pytest.approx(places.MIN_SIDE_KM / 111.32)
    assert box.xmin < 1.6 and box.xmax > 1.601


def test_unknown_place_raises(monkeypatch):
    monkeypatch.setattr(
        places.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(b"[]")
    )
    with pytest.raises(NotFoundError, match="no place matches"):
        parse_area("Nowhere At All")


@pytest.mark.parametrize("failure", [TimeoutError("timed out"), None])
def test_an_unreachable_or_garbled_geocoder_is_a_remote_error(monkeypatch, failure):
    def urlopen(request, timeout):
        if failure:
            raise failure
        return io.BytesIO(b"<html>busy</html>")

    monkeypatch.setattr(places.urllib.request, "urlopen", urlopen)
    with pytest.raises(RemoteError):
        places.geocode("Ames, Iowa")


def test_parse_area_takes_numbers_without_geocoding(monkeypatch):
    monkeypatch.setattr(args, "geocode", lambda q: pytest.fail("geocoded a bbox"))
    assert parse_area("-93.7,41.95,-93.6,42.05") == BBox(-93.7, 41.95, -93.6, 42.05)


@pytest.mark.parametrize(
    "bounds",
    [
        (-93.6, 41.95, -93.7, 42.05),  # xmin > xmax
        (-93.7, 42.05, -93.6, 41.95),  # ymin > ymax
        (-93.7, 41.95, -93.7, 42.05),  # no width
        (-181, 41.95, -93.6, 42.05),
        (-93.7, -91, -93.6, 42.05),
        (-93.7, 41.95, 181, 42.05),
        (float("nan"), 41.95, -93.6, 42.05),
    ],
)
def test_constructing_a_bad_bbox_raises(bounds):
    with pytest.raises(ValidationError, match="bbox"):
        BBox(*bounds)


@pytest.mark.parametrize("text", ["-93.7,41.95,-93.6", "a,b,c,d", ""])
def test_parsing_malformed_text_raises(text):
    with pytest.raises(ValidationError, match="bbox"):
        BBox.parse(text)


def test_a_quote_in_a_shape_cannot_inject_sql(con):
    # Unescaped, the quote ends the WKT string and the rest runs as SQL,
    # adding a second column.
    shape = "POINT (0 0)') as g, ('injected"
    box = BBox(0, 0, 1, 1, shape=shape)
    sql = f"select * from (select {areas.envelope(box)} as g)"
    try:
        rows = con.execute(sql).fetchall()
    except duckdb.InvalidInputException:
        return  # rejected as bad WKT, which is also safe
    assert [len(row) for row in rows] == [1]


def test_bbox_bounds_are_stored_as_floats():
    box = BBox("-93.7", 41, Decimal("-93.6"), 42)  # ty: ignore[invalid-argument-type]
    assert all(type(v) is float for v in box.bounds)
    with pytest.raises(ValidationError, match="bbox"):
        BBox("west", 41, -93.6, 42)  # ty: ignore[invalid-argument-type]


def test_bbox_is_an_input_with_no_dict():
    assert not hasattr(BBox(-93.70, 41.95, -93.60, 42.05), "to_dict")
