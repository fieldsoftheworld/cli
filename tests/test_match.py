import pyarrow.parquet as pq
import pytest

from ftw_cli import (
    CompareResult,
    OutputError,
    ProgressEvent,
    Stage,
    Unit,
    ValidationError,
    compare,
    fiboa,
    ftw2e,
    match,
    vectors,
)
from ftw_cli.areas import BBox

X0, Y0 = 450_000, 4_650_000  # near Ames, in UTM zone 15N
# (x0, x1) of 100 m tall squares
REFERENCE = [(0, 100), (200, 300), (400, 500), (520, 620), (700, 1050)]
PREDICTION = [(0, 100), (250, 350), (400, 620), (700, 850), (850, 1000), (2000, 2100)]


def boxes(spans: list[tuple[int, int]]) -> str:
    rows = ", ".join(f"({i}, {x0}, {x1})" for i, (x0, x1) in enumerate(spans, 1))
    return f"""
        select 'f' || i as id,
               ST_SetCRS(ST_MakeEnvelope({X0} + x0, {Y0}, {X0} + x1, {Y0} + 100), 'EPSG:32615') as geometry
        from (values {rows}) t(i, x0, x1)
    """


@pytest.fixture
def con():
    con = vectors.connect()
    match.load(con, "a", boxes(REFERENCE))
    match.load(con, "b", boxes(PREDICTION))
    assert match.project(con, "a", "b") == "EPSG:32615"
    return con


def test_scores_count_matches_merges_and_splits(con):
    result = match.score(con, iou=0.5)
    assert (result.reference, result.prediction, result.matched) == (5, 6, 1)
    assert result.precision == round(1 / 6, 4) and result.recall == 0.2
    assert result.mean_iou == 1.0
    assert result.matched_area == round(10_000 / 75_000, 4)
    assert (result.merges, result.splits) == (1, 1)


def test_lower_threshold_matches_greedily_one_to_one(con):
    # b2 (IoU 1/3), b3 (0.45 with a3 and a4: a3 wins the tie), b4 (0.43 with a5: b4 wins over b5)
    assert match.score(con, iou=0.3).matched == 4
    matched = con.execute("select ar, br from matches order by ar").fetchall()
    assert matched == [(1, 1), (2, 2), (3, 3), (5, 4)]


def test_a_set_matches_itself_exactly():
    con = vectors.connect()
    match.load(con, "a", boxes(REFERENCE))
    match.load(con, "b", boxes(REFERENCE))
    match.project(con, "a", "b")
    result = match.score(con)
    assert (result.precision, result.recall, result.f1, result.mean_iou) == (1, 1, 1, 1)
    assert (result.merges, result.splits) == (0, 0)


def test_files_in_different_crs_match(tmp_path):
    con = vectors.connect()
    geo, parquet = tmp_path / "a.geojson", tmp_path / "b.parquet"
    reproject = "select id, ST_Transform(geometry, '{}') as geometry from ({})"
    vectors.write(con, reproject.format("EPSG:4326", boxes(REFERENCE)), geo, {})
    vectors.write(
        con,
        reproject.format("EPSG:3857", boxes(REFERENCE)),
        parquet,
        fiboa.collection("t"),
        crs="EPSG:3857",
    )
    match.load(con, "a", f"select * from {vectors.source(geo)}")
    match.load(con, "b", f"select * from {vectors.source(parquet)}")
    match.project(con, "a", "b")
    result = match.score(con)
    assert (result.matched, result.merges, result.splits) == (5, 0, 0)
    assert result.mean_iou > 0.999


def test_write_prediction_adds_the_match(con, tmp_path):
    match.score(con, iou=0.5)
    out = tmp_path / "matches.parquet"
    assert match.write_prediction(con, out) == 6
    rows = {r["id"]: r for r in pq.read_table(out).to_pylist()}
    assert rows["f1"]["matched_id"] == "f1" and rows["f1"][
        "match_iou"
    ] == pytest.approx(1.0)
    assert rows["f6"]["matched_id"] is None and rows["f6"]["match_iou"] is None


@pytest.mark.integration
def test_changes_add_up_to_each_years_fields():
    con = vectors.connect()
    box = BBox(-93.70, 41.95, -93.60, 42.05)
    match.load(con, "a", *ftw2e.select(con, box, 2018))
    match.load(con, "b", *ftw2e.select(con, box, 2024))
    match.project(con, "a", "b")
    rows = match.changes(con)
    assert sum(r.fields_from for r in rows) == ftw2e.summarize(con, box, 2018)["fields"]
    assert sum(r.fields_to for r in rows) == ftw2e.summarize(con, box, 2024)["fields"]


def test_changes_label_every_field_of_both_years(tmp_path):
    con = vectors.connect()
    match.load(con, "a", boxes([*REFERENCE, (3000, 3100)]))  # the last overlaps nothing
    match.load(con, "b", boxes(PREDICTION))
    match.project(con, "a", "b")
    rows = {c.change: c for c in match.changes(con, iou=0.5)}
    counts = {name: (c.fields_from, c.fields_to) for name, c in rows.items()}
    assert counts == {
        "kept": (1, 1),
        "changed": (1, 1),
        "split": (1, 2),
        "merged": (2, 1),
        "new": (0, 1),
        "lost": (1, 0),
    }
    assert (rows["split"].area_from_ha, rows["split"].area_to_ha) == (3.5, 3.0)
    assert (rows["merged"].area_from_ha, rows["merged"].area_to_ha) == (2.0, 2.2)

    out = tmp_path / "changes.parquet"
    assert (
        match.write_changes(con, out, 2018, 2024) == 7
    )  # all of 2024, and 2018's lost
    table = pq.read_table(out).to_pylist()
    assert {(r["year"], r["change"]) for r in table if r["id"] == "f6"} == {
        (2024, "new"),
        (2018, "lost"),
    }


@pytest.fixture
def files(tmp_path):
    """REFERENCE and PREDICTION as fiboa GeoParquet in their own UTM zone."""
    con = vectors.connect()
    paths = tmp_path / "reference.parquet", tmp_path / "prediction.parquet"
    for spans, path in zip((REFERENCE, PREDICTION), paths, strict=True):
        vectors.write(con, boxes(spans), path, fiboa.collection("t"), crs="EPSG:32615")
    return paths


def test_compare_scores_two_files(files):
    events: list[ProgressEvent] = []
    result = compare(*files, on_progress=events.append)
    assert result == CompareResult(
        reference=5,
        prediction=6,
        matched=1,
        precision=0.1667,
        recall=0.2,
        f1=0.1818,
        mean_iou=1.0,
        matched_area=0.1333,
        merges=1,
        splits=1,
        path=None,
        written=None,
    )
    assert events == [ProgressEvent(Stage.COMPARE, 0, None, Unit.ITEMS)]
    assert compare(*files, iou=0.3).matched == 4


def test_compare_writes_the_matched_prediction(files, tmp_path):
    out = tmp_path / "matches.gpkg"
    result = compare(*files, out=out)
    assert (result.path, result.written) == (out, 6)
    assert result.to_dict()["path"] == str(out)


def test_a_bad_suffix_fails_before_reading_the_inputs(tmp_path):
    missing = tmp_path / "missing.parquet"
    with pytest.raises(ValidationError) as caught:
        compare(missing, missing, out=tmp_path / "matches.csv")
    assert caught.value.param == "out"


@pytest.mark.parametrize("iou", [0, -1, 1.5, float("nan")])
def test_an_iou_outside_0_to_1_fails_before_reading_the_inputs(tmp_path, iou):
    missing = tmp_path / "missing.parquet"
    with pytest.raises(ValidationError) as caught:
        compare(missing, missing, iou=iou)
    assert caught.value.param == "iou"


def test_a_missing_or_unreadable_input_is_a_validation_error(files, tmp_path):
    reference, _ = files
    with pytest.raises(ValidationError) as caught:
        compare(reference, tmp_path / "missing.parquet")
    assert caught.value.param == "prediction"
    garbage = tmp_path / "garbage.parquet"
    garbage.write_bytes(b"not parquet")
    with pytest.raises(ValidationError) as caught:
        compare(garbage, reference)
    assert caught.value.param == "reference"


def test_empty_prediction_and_both_empty_score_zero(files, tmp_path):
    reference, _ = files
    empty = tmp_path / "empty.parquet"
    con = vectors.connect()
    vectors.write(
        con,
        "select 'x'::varchar as id, "
        "ST_SetCRS(ST_MakeEnvelope(0, 0, 1, 1), 'EPSG:4326') as geometry where false",
        empty,
        {},
        crs="EPSG:4326",
    )
    result = compare(reference, empty)
    assert (result.reference, result.prediction, result.matched) == (5, 0, 0)
    assert (result.path, result.written) == (None, None)
    assert compare(empty, empty) == CompareResult(
        0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, None, None
    )


@pytest.mark.parametrize("writes", [False, True])
def test_an_empty_reference_scores_zero_and_can_still_write(files, tmp_path, writes):
    _, prediction = files
    empty = tmp_path / "empty.parquet"
    vectors.write(
        vectors.connect(),
        "select 'x'::varchar as id, "
        "ST_SetCRS(ST_MakeEnvelope(0, 0, 1, 1), 'EPSG:4326') as geometry where false",
        empty,
        {},
        crs="EPSG:4326",
    )
    out = tmp_path / "matches.parquet" if writes else None
    result = compare(empty, prediction, out=out)
    assert result == CompareResult(
        0,
        6,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0,
        path=out,
        written=6 if writes else None,
    )
    if writes:
        assert pq.read_table(out).num_rows == 6


def test_a_failed_write_is_an_output_error(files, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    with pytest.raises(OutputError) as caught:
        compare(*files, out=blocker / "matches.parquet")
    assert caught.value.path == blocker / "matches.parquet"
