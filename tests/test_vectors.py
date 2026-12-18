import duckdb
import pytest

from ftw_cli import OutputError, ValidationError, vectors
from ftw_cli.vectors import NO_FILTERS, Filters


def test_utm_zone_in_both_hemispheres():
    assert vectors.utm_zone(-93.6, 42.0) == "EPSG:32615"  # Iowa
    assert vectors.utm_zone(30.3, -2.0) == "EPSG:32736"  # Rwanda


def test_crs_normalizes_codes_and_rejects_unknown_ones():
    assert vectors.crs("3857", utm="EPSG:32615") == "EPSG:3857"
    assert vectors.crs("UTM", utm="EPSG:32615") == "EPSG:32615"
    with pytest.raises(ValidationError, match="unknown CRS") as caught:
        vectors.crs("999999", utm="EPSG:32615")
    assert caught.value.param == "crs"


def test_write_to_an_unwritable_path_is_an_output_error(tmp_path):
    out = tmp_path / "taken.parquet"
    out.mkdir()
    query = "select 'a' as id, ST_MakeEnvelope(0, 0, 1, 1) as geometry"
    with pytest.raises(OutputError) as caught:
        vectors.write(vectors.connect(), query, out, {})
    assert caught.value.path == out


def test_write_keeps_the_largest_polygon_of_a_multipart_field(tmp_path):
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; SET geometry_always_xy = true")
    query = """
        select * from (values
            ('a', ST_GeomFromText('MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((5 5,8 5,8 8,5 8,5 5)))')),
            ('b', ST_GeomFromText('LINESTRING(0 0,1 1)'))
        ) t(id, geometry)
    """
    out = tmp_path / "fields.geojson"
    assert vectors.write(con, query, out, {}) == 1  # a line is not a field
    [(kind, area)] = con.execute(
        "select ST_GeometryType(geom), ST_Area(geom) from ST_Read(?)", [str(out)]
    ).fetchall()
    assert (str(kind), area) == ("POLYGON", 9)


ROWS = "select * from (values ('a', 1), ('b', 2)) t(id, n)"


def _fields(where: str) -> str:
    return f"select id, ST_MakeEnvelope(0, 0, n, n) as geometry from ({ROWS}) where {where}"


def _ids(con: duckdb.DuckDBPyConnection, path) -> list[str]:
    return [
        r[0] for r in con.execute(f"select id from {vectors.source(path)}").fetchall()
    ]


@pytest.mark.parametrize("suffix", vectors.FORMATS)
def test_a_failed_write_keeps_the_earlier_file(tmp_path, suffix):
    con = vectors.connect()
    out = tmp_path / f"fields{suffix}"
    vectors.write(con, _fields("id = 'a'"), out, {})
    failing = (
        f"select id, case when id = 'b' then error('boom') end as x, "
        f"ST_MakeEnvelope(0, 0, n, n) as geometry from ({ROWS})"
    )
    with pytest.raises(duckdb.Error, match="boom"):
        vectors.write(con, failing, out, {})
    assert _ids(con, out) == ["a"]
    assert list(tmp_path.iterdir()) == [out]


def test_a_parquet_write_failing_partway_keeps_the_earlier_file(tmp_path, monkeypatch):
    # ParquetWriter writes a footer even on error, so writing in place would leave a
    # valid file with too few rows.
    con = vectors.connect()
    out = tmp_path / "fields.parquet"
    vectors.write(con, _fields("id = 'a'"), out, {})

    def broken(self, table, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("pyarrow.parquet.ParquetWriter.write_table", broken)
    with pytest.raises(OutputError, match="disk full"):
        vectors.write(con, _fields("true"), out, {})
    assert _ids(con, out) == ["a"]
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("suffix", list(vectors.DRIVERS))
def test_a_gdal_write_that_fails_is_an_output_error(tmp_path, monkeypatch, suffix):
    # DuckDB raises IOException for these. It must name the file to be blamed on it.
    from contextlib import contextmanager

    @contextmanager
    def nowhere(out):
        yield tmp_path / "missing" / out.name

    monkeypatch.setattr(vectors, "replacing", nowhere)
    out = tmp_path / f"fields{suffix}"
    with pytest.raises(OutputError) as caught:
        vectors.write(vectors.connect(), _fields("true"), out, {})
    assert caught.value.path == out


@pytest.mark.parametrize("suffix", vectors.FORMATS)
def test_a_source_that_cant_be_read_is_not_an_output_error(tmp_path, suffix):
    missing = vectors.quote(tmp_path / "missing.parquet")
    query = f"select * from read_parquet({missing})"
    with pytest.raises(duckdb.IOException):
        vectors.write(vectors.connect(), query, tmp_path / f"fields{suffix}", {})


def test_no_filters_keep_everything():
    assert NO_FILTERS.sql() == "true"


def test_filters_select_rows_by_area_and_score():
    con = duckdb.connect()
    con.execute(
        "create table f as select * from (values (100.0, 50), (5000.0, 90), (90000.0, 70))"
        ' t("metrics:area", score)'
    )

    def kept(filters: Filters) -> list[float]:
        query = f'select "metrics:area" from f where {filters.sql()} order by 1'
        return [a for (a,) in con.execute(query).fetchall()]

    assert kept(Filters(min_area=1000)) == [5000.0, 90000.0]
    assert kept(Filters(max_area=5000)) == [100.0, 5000.0]
    assert kept(Filters(min_score=80)) == [5000.0]
    assert kept(Filters(1000, 10000, 60)) == [5000.0]


@pytest.mark.parametrize("param", ["min_area", "max_area", "min_score"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_filters_reject_a_limit_that_is_not_finite(param, value):
    with pytest.raises(ValidationError) as caught:
        Filters(**{param: value})
    assert caught.value.param == param


def test_area_column_can_be_renamed():
    assert Filters(min_area=10).sql(area="area") == "area >= 10.0"
