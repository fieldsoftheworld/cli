"""The public contract: ``ftw_cli.__all__``, its signatures, ``to_dict()`` and manners."""

import ast
import importlib
import inspect
import json
import pkgutil
import types
from pathlib import Path

import pytest

import ftw_cli
from ftw_cli import (
    BBox,
    CompareResult,
    DetectResult,
    DownloadResult,
    Host,
    Model,
    ModelName,
    PolygonizeResult,
    PredictResult,
    ProgressEvent,
    Scene,
    Stage,
    Unit,
    Window,
    list_models,
)

PUBLIC = {
    "__version__",
    # functions
    "find_scenes",
    "search_scene",
    "season_dates",
    "download_scenes",
    "download_model",
    "list_models",
    "predict",
    "polygonize",
    "detect",
    "compare",
    # types
    "BBox",
    "Scene",
    "Window",
    "Host",
    "ModelName",
    "Model",
    "Stage",
    "Unit",
    "ProgressEvent",
    "DownloadResult",
    "PredictResult",
    "PolygonizeResult",
    "DetectResult",
    "CompareResult",
    # errors
    "FtwError",
    "ValidationError",
    "NotFoundError",
    "NotFoundReason",
    "RemoteError",
    "ChecksumError",
    "OutputError",
    "ModelError",
    "InstallError",
}


def _library_modules() -> list[str]:
    """Every module outside ``ftw_cli.cli``, the package that holds the ``ftw`` command."""
    return [m.name for m in pkgutil.iter_modules(ftw_cli.__path__) if m.name != "cli"]


def test_all_is_exactly_the_34_public_names():
    assert len(ftw_cli.__all__) == len(set(ftw_cli.__all__)) == 34
    assert set(ftw_cli.__all__) == PUBLIC


@pytest.mark.parametrize("name", sorted(PUBLIC))
def test_each_public_name_imports_on_a_base_install(name):
    # The base-only CI job runs this file too, so it holds without any extra.
    assert getattr(importlib.import_module("ftw_cli"), name) is not None


def test_nothing_else_is_exported_from_the_package():
    extra = {
        n
        for n, v in vars(ftw_cli).items()
        if not n.startswith("_")
        and not isinstance(v, types.ModuleType)
        and n not in PUBLIC
    }
    assert extra == set()


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("models", "DEFAULT_MODEL"),
        ("models", "cached"),
        ("models", "fetch"),
        ("inference", "open_session"),
        ("progress", "Progress"),
        ("imagery", "find"),
        ("imagery", "search"),
        ("imagery", "season"),
        ("imagery", "download"),
    ],
)
def test_retired_names_are_gone(module, name):
    assert not hasattr(getattr(ftw_cli, module), name)


def test_bbox_has_no_sql_helpers():
    assert not hasattr(BBox, "overlaps")
    assert not hasattr(BBox, "envelope")


# Positional inputs, then keyword-only options with their contract defaults.
SIGNATURES = {
    "find_scenes": (
        ["bbox", "year"],
        {
            "host": Host.MSPC,
            "buffer_days": 14,
            "cloud_cover_max": 20.0,
            "on_progress": None,
        },
    ),
    "search_scene": (
        ["bbox", "when"],
        {
            "host": Host.MSPC,
            "buffer_days": 14,
            "cloud_cover_max": 20.0,
            "on_progress": None,
        },
    ),
    "season_dates": (["bbox", "year"], {"on_progress": None}),
    "download_scenes": (["scenes", "bbox", "out"], {"on_progress": None}),
    "download_model": (["name"], {"on_progress": None}),
    "list_models": ([], {}),
    "predict": (
        ["input", "out"],
        {"model": None, "patch_size": None, "batch_size": 4, "on_progress": None},
    ),
    "polygonize": (
        ["input", "out"],
        {
            "simplify": 15.0,
            "min_area": 500.0,
            "max_area": None,
            "crs": "4326",
            "area": None,
            "on_progress": None,
        },
    ),
    "detect": (
        ["bbox", "out"],
        {
            "year": inspect.Parameter.empty,
            "model": None,
            "crs": "4326",
            "min_area": 500.0,
            "max_area": None,
            "simplify": 15.0,
            "host": Host.MSPC,
            "buffer_days": 14,
            "cloud_cover_max": 20.0,
            "rasters_dir": None,
            "on_progress": None,
        },
    ),
    "compare": (
        ["reference", "prediction"],
        {"iou": 0.5, "out": None, "on_progress": None},
    ),
}


def test_signatures_cover_every_public_function():
    functions = {n for n in ftw_cli.__all__ if inspect.isfunction(getattr(ftw_cli, n))}
    assert functions == set(SIGNATURES)


@pytest.mark.parametrize("name", sorted(SIGNATURES))
def test_inputs_are_positional_and_options_keyword_only(name):
    inputs, options = SIGNATURES[name]
    parameters = inspect.signature(getattr(ftw_cli, name)).parameters.values()
    positional = [
        p.name for p in parameters if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    keyword = {
        p.name: p.default
        for p in parameters
        if p.kind is inspect.Parameter.KEYWORD_ONLY
    }
    assert positional == inputs
    assert all(
        p.default is inspect.Parameter.empty for p in parameters if p.name in inputs
    )
    assert keyword == options
    assert len(positional) + len(keyword) == len(parameters)


SCENE = Scene(
    "S2B_MSIL2A_20240501",
    "2024-05-01",
    3.5,
    "https://example.com/items/S2B",
    Host.EARTHSEARCH,
    target_date="2024-04-28",
    aoi_nodata=0.0,
    window=Window.EARLY,
)
RECORDS = [
    (
        DownloadResult(Path("/out/imagery.tif"), 512, 480, "EPSG:32615", ("a", "b")),
        {
            "path": "/out/imagery.tif",
            "width": 512,
            "height": 480,
            "crs": "EPSG:32615",
            "scenes": ["a", "b"],
        },
    ),
    (
        PredictResult(Path("/out/scores.tif"), ModelName.PRUE_CCBY_B5, 12),
        {"path": "/out/scores.tif", "model": "prue-ccby-b5", "patches": 12},
    ),
    (
        PolygonizeResult(Path("/out/fields.parquet"), 394, "EPSG:4326"),
        {"path": "/out/fields.parquet", "fields": 394, "crs": "EPSG:4326"},
    ),
    (
        DetectResult(
            Path("/out/fields.gpkg"),
            394,
            "EPSG:4326",
            ModelName.PRUE_CCBY_B7,
            ("a", "b"),
            None,
        ),
        {
            "path": "/out/fields.gpkg",
            "fields": 394,
            "crs": "EPSG:4326",
            "model": "prue-ccby-b7",
            "scenes": ["a", "b"],
            "rasters_dir": None,
        },
    ),
    (
        CompareResult(10, 12, 8, 0.67, 0.8, 0.73, 0.71, 1234.5, 1, 2),
        {
            "reference": 10,
            "prediction": 12,
            "matched": 8,
            "precision": 0.67,
            "recall": 0.8,
            "f1": 0.73,
            "mean_iou": 0.71,
            "matched_area": 1234.5,
            "merges": 1,
            "splits": 2,
            "path": None,
            "written": None,
        },
    ),
    (
        SCENE,
        {
            "id": "S2B_MSIL2A_20240501",
            "date": "2024-05-01",
            "cloud_cover": 3.5,
            "href": "https://example.com/items/S2B",
            "host": "earthsearch",
            "target_date": "2024-04-28",
            "aoi_nodata": 0.0,
            "window": "early",
        },
    ),
    (
        ProgressEvent(Stage.DOWNLOAD_MODEL, 1 << 20, None, Unit.BYTES),
        {"stage": "download_model", "done": 1 << 20, "total": None, "unit": "bytes"},
    ),
]


@pytest.mark.parametrize(
    ("record", "expected"), RECORDS, ids=[type(r).__name__ for r, _ in RECORDS]
)
def test_to_dict_round_trips_json_with_every_field_in_order(record, expected):
    data = json.loads(json.dumps(record.to_dict()))
    assert data == expected
    assert list(data) == list(expected)


def test_model_to_dict_round_trips_json_with_every_field_in_order():
    model = next(m for m in list_models() if m.name is ModelName.PRUE_CCBY_B5)
    data = json.loads(json.dumps(model.to_dict()))
    assert list(data) == [
        "name",
        "title",
        "description",
        "version",
        "license",
        "url",
        "sha256",
        "windows",
        "default",
        "normalization",
        "resize_factor",
        "cached",
    ]
    assert data["name"] == "prue-ccby-b5"
    assert data["default"] is True
    assert data["windows"] == 2
    assert isinstance(data["cached"], bool)


def test_every_public_frozen_dataclass_has_a_round_trip_test():
    tested = {type(r) for r, _ in RECORDS} | {Model}
    cards = {
        getattr(ftw_cli, n)
        for n in ftw_cli.__all__
        if hasattr(getattr(ftw_cli, n), "to_dict")
    }
    assert cards == tested


def _tree(module: str) -> ast.Module:
    return ast.parse(Path(ftw_cli.__path__[0], f"{module}.py").read_text())


@pytest.mark.parametrize("module", _library_modules())
def test_library_modules_leave_the_terminal_to_the_cli(module):
    tree = _tree(module)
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
    assert not {n for n in imported if n.split(".")[0] in {"rich", "cyclopts"}}
    assert not {n for n in imported if n.startswith("ftw_cli.cli")}
    called = {
        ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    assert not called & {"print", "exit", "quit", "sys.exit", "os._exit"}
    raised = {
        ast.unparse(node.exc)
        for node in ast.walk(tree)
        if isinstance(node, ast.Raise) and node.exc is not None
    }
    assert not {r for r in raised if r.startswith("SystemExit")}


def test_bbox_is_an_input_type_without_to_dict():
    assert not hasattr(BBox(0, 0, 1, 1), "to_dict")
