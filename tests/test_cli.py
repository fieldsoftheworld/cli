import io
import json
import os
import subprocess
import sys

import duckdb
import pytest
from rich.console import Console

from ftw_cli import RemoteError, vectors
from ftw_cli.cli import output
from ftw_cli.extras import missing


def ftw(*args: str) -> subprocess.CompletedProcess:
    code = f"import sys; from ftw_cli.cli.main import run; sys.argv = {['ftw', *args]!r}; run()"
    return subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )


def test_bad_input_is_one_line_without_a_traceback():
    result = ftw("data", "query", "1,2,3")
    assert result.returncode == 1
    assert "error: bbox needs 4 comma-separated numbers" in result.stderr
    assert "Traceback" not in result.stderr


def test_a_missing_extra_is_one_line_with_the_install_command(tmp_path):
    imagery = tmp_path / "imagery.tif"
    imagery.write_bytes(b"")
    code = f"""
import sys
sys.modules["onnxruntime"] = None
from ftw_cli.cli.main import run
sys.argv = ["ftw", "predict", {str(imagery)!r}, "--out", {str(tmp_path / "s.tif")!r}]
run()
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 1
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: predict needs the inference")
    assert lines[0].endswith("pip install 'ftw-cli[inference]'")


@pytest.mark.skipif(bool(missing("inference")), reason="needs the inference extra")
def test_a_checksum_mismatch_while_predicting_is_one_red_line(tmp_path):
    weights = tmp_path / "weights.onnx"
    weights.write_bytes(b"not the pinned weights")
    imagery = tmp_path / "imagery.tif"
    _eight_band_imagery(imagery)
    code = f"""
import sys
from dataclasses import replace
from ftw_cli import models
from ftw_cli.cli.main import run
real = models.MODELS["prue-ccby-b5"]
models.MODELS["prue-ccby-b5"] = replace(real, url={weights.as_uri()!r})
sys.argv = ["ftw", "predict", {str(imagery)!r}, "--out", "scores.tif"]
run()
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "FTW_CACHE_DIR": str(tmp_path / "cache")},
    )
    assert result.returncode == 1
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: prue-ccby-b5:")
    assert "sha256" in lines[0] and str(tmp_path / "cache" / "models") in lines[0]
    assert os.listdir(tmp_path / "cache" / "models") == []


def _eight_band_imagery(path):
    import numpy as np
    import rasterio

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=128,
        height=128,
        count=8,
        dtype="uint16",
        crs="EPSG:32615",
        transform=rasterio.transform.from_origin(400_000, 4_650_000, 10, 10),
    ) as dst:
        dst.write(np.zeros((8, 128, 128), dtype=np.uint16))


def test_the_hook_keeps_tracebacks_for_bugs_only(monkeypatch, capsys):
    screen = io.StringIO()
    monkeypatch.setattr(output, "stderr", Console(file=screen, width=200))
    error = RemoteError("can't reach [huggingface]", url="https://hf.co")
    output.report(type(error), error, None)
    # Built-in errors that bad input can cause print one line, as in v1.
    expected = (
        KeyError("year"),
        ValueError("bad"),
        OSError("disk"),
        duckdb.Error("sql"),
    )
    for caught in expected:
        output.report(type(caught), caught, None)
    try:
        raise RuntimeError("a bug")
    except RuntimeError as bug:
        output.report(type(bug), bug, bug.__traceback__)
    assert screen.getvalue().splitlines() == [
        "error: can't reach [huggingface]",
        "error: 'year'",
        "error: bad",
        "error: disk",
        "error: sql",
    ]
    assert capsys.readouterr().err.count("Traceback") == 1


def test_bad_cli_only_input_is_one_line(tmp_path):
    fields, raster = tmp_path / "f.gpkg", tmp_path / "r.tif"
    fields.write_text("")
    raster.write_text("")
    blocker = tmp_path / "file"
    blocker.write_text("")
    for args, start in [
        (("schema", "nope"), "error: no command 'ftw nope'"),
        (
            (
                "stats",
                str(fields),
                "--raster",
                str(raster),
                "--out",
                "o.gpkg",
                "--bands",
                "1,a",
            ),
            "error: bands must be",
        ),
        (("skill", "--out", str(blocker)), f"error: can't write {blocker}"),
    ]:
        result = ftw(*args)
        assert result.returncode == 1, result.stderr
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith(start), result.stderr


def test_compare_prints_path_and_written_even_without_out(tmp_path):
    con = vectors.connect()
    square = "select 'f1' as id, ST_MakeEnvelope(10, 50, 10.01, 50.01) as geometry"
    fields = tmp_path / "fields.geojson"
    vectors.write(con, square, fields, {})
    result = ftw("compare", str(fields), str(fields), "--json")
    assert result.returncode == 0, result.stderr
    printed = json.loads(result.stdout)
    assert (printed["matched"], printed["f1"]) == (1, 1.0)
    assert (printed["path"], printed["written"]) == (None, None)

    out = tmp_path / "matches.parquet"
    result = ftw("compare", str(fields), str(fields), "--out", str(out))
    printed = json.loads(result.stdout)
    assert (printed["path"], printed["written"]) == (str(out), 1)


def test_compare_rejects_a_bad_suffix_in_one_line(tmp_path):
    fields = tmp_path / "fields.geojson"
    vectors.write(
        vectors.connect(),
        "select 'f1' as id, ST_MakeEnvelope(10, 50, 10.01, 50.01) as geometry",
        fields,
        {},
    )
    result = ftw("compare", str(fields), str(fields), "--out", "matches.csv")
    assert result.returncode == 1
    assert result.stderr.startswith("error: unsupported format '.csv'")


def test_models_list_prints_each_model_as_a_dict():
    result = ftw("models", "list")
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    assert [row["name"] for row in rows] == [
        "prue-ccby-b3",
        "prue-ccby-b5",
        "prue-ccby-b7",
    ]
    assert rows[1]["title"] == "PRUE B5 (Standard)"
    assert [row["default"] for row in rows] == [False, True, False]
    assert {"url", "sha256", "windows", "normalization", "resize_factor"} <= set(
        rows[0]
    )


def test_predict_help_names_the_default_model():
    result = ftw("predict", "--help")
    assert "Default: prue-ccby-b5" in result.stdout


@pytest.mark.skipif(bool(missing("inference")), reason="needs the inference extra")
def test_polygonize_prints_path_fields_and_crs(tmp_path):
    import numpy as np
    import rasterio

    field = np.zeros((40, 40), dtype=np.uint8)
    field[10:30, 10:30] = 230
    scores = tmp_path / "scores.tif"
    with rasterio.open(
        scores,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=2,
        dtype="uint8",
        crs="EPSG:32615",
        transform=rasterio.transform.from_origin(400_000, 4_650_000, 10, 10),
    ) as dst:
        dst.write(np.stack([field, np.zeros_like(field)]))
    out = tmp_path / "fields.parquet"
    flags = ["--simplify", "0", "--min-area", "0", "--max-area", "1e6"]
    result = ftw("polygonize", str(scores), "--out", str(out), "--crs", "utm", *flags)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "path": str(out),
        "fields": 1,
        "crs": "EPSG:32615",
    }

    result = ftw("polygonize", str(scores), "--out", str(out), "--crs", "999999")
    assert result.returncode == 1
    assert result.stderr.startswith("error: unknown CRS '999999'")


def _detect_with_a_stub(*args: str) -> tuple[subprocess.CompletedProcess, dict]:
    """``ftw detect ARGS`` with the library call replaced; returns what it was given."""
    code = f"""
import json, sys
from pathlib import Path
from ftw_cli import DetectResult, ModelName, pipeline
from ftw_cli.cli.main import run

def detect(bbox, out, **kwargs):
    print(json.dumps({{"bbox": [bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax], "out": str(out), **{{
        k: str(v) if isinstance(v, Path) else v
        for k, v in kwargs.items() if k != "on_progress"
    }}}}), file=sys.stderr)
    return DetectResult(out, 3, "EPSG:4326", ModelName.PRUE_CCBY_B5, ("a", "b"),
                        kwargs["rasters_dir"])

pipeline.detect = detect
sys.argv = {["ftw", "detect", *args]!r}
run()
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    return result, json.loads(result.stderr.splitlines()[0])


def test_detect_passes_a_bbox_to_the_library_and_prints_its_card(tmp_path):
    out = str(tmp_path / "fields.gpkg")
    result, given = _detect_with_a_stub("1,2,3,4", "--year", "2024", "--out", out)
    assert result.returncode == 0, result.stderr
    assert given == {
        "bbox": [1.0, 2.0, 3.0, 4.0],
        "out": out,
        "year": 2024,
        "model": None,
        "crs": "4326",
        "min_area": 500.0,
        "max_area": None,
        "host": "mspc",
        "buffer_days": 14,
        "cloud_cover_max": 20.0,
        "rasters_dir": None,
    }
    assert json.loads(result.stdout) == {
        "path": out,
        "fields": 3,
        "crs": "EPSG:4326",
        "model": "prue-ccby-b5",
        "scenes": ["a", "b"],
        "rasters_dir": None,
    }


def test_detect_keep_is_the_rasters_dir(tmp_path):
    keep = str(tmp_path / "rasters")
    out = str(tmp_path / "fields.gpkg")
    args = ("1,2,3,4", "--year", "2024", "--out", out, "--keep", keep)
    result, given = _detect_with_a_stub(*args, "--model", "prue-ccby-b3")
    assert result.returncode == 0, result.stderr
    assert (given["rasters_dir"], given["model"]) == (keep, "prue-ccby-b3")
    assert json.loads(result.stdout)["rasters_dir"] == keep
    assert "rasters_dir" in ftw("detect", "--help").stdout
