"""``ftw data`` and ``ftw view`` against a small 2nd Edition written to disk."""

import ast
import json
from pathlib import Path

import pytest

from ftw_cli import (
    NotFoundError,
    OutputError,
    RemoteError,
    ValidationError,
    ftw2e,
    match,
    render,
    vectors,
)
from ftw_cli.areas import BBox
from ftw_cli.cli.main import app
from ftw_cli.vectors import Filters

AREA = "-93.70,41.95,-93.60,42.05"
X0, Y0, D = -93.69, 41.96, 0.001  # fields are squares D degrees wide from here
# Per year: (id, x0, x1, metrics:area in m², score), in units of D along x.
FIELDS = {
    2023: [
        ("a", 0, 1, 10_000, 90),
        ("b", 2, 4, 20_000, 70),
        ("c", 5, 6, 5_000, 40),
    ],
    2024: [
        ("a", 0, 1, 10_000, 95),
        ("b1", 2, 2.9, 9_000, 80),
        ("b2", 3.1, 4, 9_000, 60),
        ("d", 8, 9, 2_000_000, 50),
    ],
}


@pytest.fixture(autouse=True)
def edition(tmp_path, monkeypatch):
    """Point the 2nd Edition's index at partition files under ``tmp_path``."""
    con = vectors.connect()
    index = []
    for year, fields in FIELDS.items():
        href = tmp_path / f"{year}.parquet"
        rows = ", ".join(
            f"('{i}', {X0 + x0 * D}, {X0 + x1 * D}, {area}, {score})"
            for i, x0, x1, area, score in fields
        )
        con.execute(
            f"""
            copy (
                select id, '15N' as zone, area as "metrics:area", score::double as score,
                       {{'xmin': x0, 'ymin': {Y0}, 'xmax': x1, 'ymax': {Y0 + D}}} as bbox,
                       ST_MakeEnvelope(x0, {Y0}, x1, {Y0 + D}) as geometry
                from (values {rows}) t(id, x0, x1, area, score)
            ) to '{href}' (format parquet)
            """
        )
        index.append(
            f"({year}, '{href}', {X0}, {Y0}, {X0 + 10 * D}, {Y0 + D}, {len(fields)})"
        )
    path = tmp_path / "index.parquet"
    con.execute(
        f"""
        copy (
            select year, href, xmin, ymin, xmax, ymax, n_parcels,
                   1.5 as area_km2, 1e8 as size_bytes
            from (values {", ".join(index)}) t(year, href, xmin, ymin, xmax, ymax, n_parcels)
        ) to '{path}' (format parquet)
        """
    )
    monkeypatch.setattr(ftw2e, "VECTOR_INDEX", str(path))


def ftw(capsys, *args: str):
    capsys.readouterr()
    with pytest.raises(SystemExit) as done:
        app.meta(["--json", *args])
    assert done.value.code == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("args", "flag"),
    [
        (["data", "query", AREA, "--limit", "0", "--out", "x.parquet"], "--limit"),
        (["view", AREA, "--out", "x.png", "--width", "0"], "--width"),
        (["view", AREA, "--out", "x.png", "--limit", "-1"], "--limit"),
        (
            ["data", "diff", AREA, "--from", "2023", "--to", "2024", "--iou", "2"],
            "--iou",
        ),
        (
            ["data", "diff", AREA, "--from", "2023", "--to", "2024", "--iou", "0"],
            "--iou",
        ),
    ],
)
def test_an_out_of_range_flag_is_a_usage_error_naming_it(
    capsys, monkeypatch, args, flag
):
    monkeypatch.setenv("COLUMNS", "200")  # so the error panel isn't cut short
    with pytest.raises(SystemExit) as done:
        app.meta(args)
    assert done.value.code == 2
    assert f"for {flag}. Must be" in capsys.readouterr().err


def test_query_summarizes_the_latest_year(capsys):
    assert ftw(capsys, "data", "query", AREA) == {
        "year": 2024,
        "fields": 4,
        "area_ha": 202.8,
        "mean_score": 71.3,
    }


def test_query_filters_and_adds_size_stats(capsys):
    result = ftw(
        capsys, "data", "query", AREA, "--year", "2023", "--min-score", "50", "--stats"
    )
    assert result == {
        "year": 2023,
        "fields": 2,
        "area_ha": 3.0,
        "mean_score": 80.0,
        "p10_ha": 1.1,
        "p25_ha": 1.25,
        "median_ha": 1.5,
        "p75_ha": 1.75,
        "p90_ha": 1.9,
        "fields_lt_1ha": 0,
        "area_lt_1ha_ha": 0,
        "fields_1_10ha": 2,
        "area_1_10ha_ha": 3.0,
        "fields_10_100ha": 0,
        "area_10_100ha_ha": 0,
        "fields_ge_100ha": 0,
        "area_ge_100ha_ha": 0,
    }


def test_query_over_several_years_is_a_row_per_year(capsys):
    assert ftw(capsys, "data", "query", AREA, "--year", "all", "--stats") == [
        {
            "year": 2023,
            "fields": 3,
            "area_ha": 3.5,
            "mean_score": 66.7,
            "median_ha": 1.0,
        },
        {
            "year": 2024,
            "fields": 4,
            "area_ha": 202.8,
            "mean_score": 71.3,
            "median_ha": 0.95,
        },
    ]


def test_query_writes_fields(capsys, tmp_path):
    out = tmp_path / "fields.geojson"
    result = ftw(capsys, "data", "query", AREA, "--year", "all", "--out", str(out))
    assert result == {
        "path": str(out),
        "fields": 7,
        "years": [2023, 2024],
        "crs": "EPSG:4326",
    }
    assert out.exists()


def test_diff_counts_changes(capsys, tmp_path):
    out = tmp_path / "changes.parquet"
    rows = ftw(
        capsys,
        "data",
        "diff",
        AREA,
        "--from",
        "2023",
        "--to",
        "2024",
        "--out",
        str(out),
    )
    assert {r["change"]: (r["fields_from"], r["fields_to"]) for r in rows} == {
        "kept": (1, 1),
        "changed": (0, 0),
        "split": (1, 2),
        "merged": (0, 0),
        "new": (0, 1),
        "lost": (1, 0),
    }
    assert out.exists()


def test_view_draws_the_latest_year(capsys, tmp_path):
    out = tmp_path / "fields.png"
    assert ftw(capsys, "view", AREA, "--out", str(out), "--limit", "3") == {
        "path": str(out),
        "fields": 3,
        "year": 2024,
    }
    assert out.read_bytes().startswith(b"\x89PNG")


def test_query_without_the_cli():
    box = BBox.parse(AREA)
    assert ftw2e.query(box, [2023, 2024], filters=Filters(min_area=15_000)) == [
        {"year": 2023, "fields": 1, "area_ha": 2.0, "mean_score": 70.0},
        {"year": 2024, "fields": 1, "area_ha": 200.0, "mean_score": 50.0},
    ]


def test_diff_without_the_cli(tmp_path):
    rows, written = ftw2e.diff(BBox.parse(AREA), 2023, 2024, out=tmp_path / "c.gpkg")
    assert written == 5  # all four 2024 fields and the lost one
    assert {r["change"]: r["fields_to"] for r in rows}["split"] == 2


def test_view_without_the_cli(tmp_path):
    out = tmp_path / "v.png"
    assert render.view(BBox.parse(AREA), out, 2023, width=100) == {
        "path": str(out),
        "fields": 3,
        "year": 2023,
    }


ELSEWHERE = BBox(10, 10, 10.1, 10.1)


def test_an_area_without_fields_is_not_found(tmp_path):
    with pytest.raises(NotFoundError):
        ftw2e.query(ELSEWHERE, [2024], out=tmp_path / "f.parquet")
    with pytest.raises(NotFoundError):
        ftw2e.diff(ELSEWHERE, 2023, 2024)


def test_an_unreadable_edition_is_a_remote_error(monkeypatch, tmp_path):
    monkeypatch.setattr(ftw2e, "VECTOR_INDEX", str(tmp_path / "gone.parquet"))
    with pytest.raises(RemoteError):
        ftw2e.years(vectors.connect())
    with pytest.raises(RemoteError):
        ftw2e.query(BBox.parse(AREA), [2024])


def test_view_rejects_an_unknown_image_format_before_reading(monkeypatch, tmp_path):
    monkeypatch.setattr(ftw2e, "fields", lambda *a, **k: pytest.fail("read"))
    with pytest.raises(ValidationError) as caught:
        render.view(BBox.parse(AREA), tmp_path / "v.nope", 2023)
    assert caught.value.param == "out"


def test_view_to_an_unwritable_path_is_an_output_error(tmp_path):
    out = tmp_path / "taken.png"
    out.mkdir()
    with pytest.raises(OutputError) as caught:
        render.view(BBox.parse(AREA), out, 2023, width=100)
    assert caught.value.path == out


@pytest.mark.parametrize("module", [ftw2e, match, render])
def test_the_library_behind_data_and_view_leaves_the_terminal_to_the_cli(module):
    tree = ast.parse(Path(module.__file__).read_text())
    imported = {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else [f"{node.module}.{a.name}" for a in node.names]
        )
    }
    assert not {n for n in imported if n.split(".")[0] == "rich"}
    assert not {n for n in imported if n.startswith("ftw_cli.cli")}
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not called & {"print", "exit", "quit", "SystemExit"}
