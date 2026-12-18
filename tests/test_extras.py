import importlib
import re
import subprocess
import sys
from importlib import metadata

import pytest

from ftw_cli import InstallError, inference
from ftw_cli.extras import EXTRAS


def test_a_missing_extra_stops_the_call_before_any_work(monkeypatch, tmp_path):
    # find_spec reports a module as absent when sys.modules holds None for it.
    packages = ("rasterio", "pystac_client", "planetary_computer", "onnxruntime", "fbp")
    for package in packages:
        monkeypatch.setitem(sys.modules, package, None)
    out = tmp_path / "scores.tif"
    with pytest.raises(InstallError) as caught:
        inference.predict(tmp_path / "no-such-imagery.tif", out)
    error = caught.value
    assert error.extra == "inference"
    assert error.packages == packages
    assert str(error) == (
        "predict needs the inference extra (rasterio, pystac_client, "
        "planetary_computer, onnxruntime, fbp missing): "
        "pip install 'ftw-cli[inference]'"
    )
    assert not out.exists()


@pytest.mark.parametrize(
    ("module", "function", "extra"),
    [
        ("imagery", "find_scenes", "imagery"),
        ("imagery", "season_dates", "imagery"),
        ("imagery", "search_scene", "imagery"),
        ("imagery", "download_scenes", "imagery"),
        ("inference", "predict", "inference"),
        ("inference", "polygonize", "inference"),
        ("zonal", "add", "stats"),
    ],
)
def test_every_entry_point_checks_its_extra(monkeypatch, module, function, extra):
    for package in ("rasterio", "exactextract", "pystac_client", "onnxruntime"):
        monkeypatch.setitem(sys.modules, package, None)
    entry = getattr(importlib.import_module(f"ftw_cli.{module}"), function)
    with pytest.raises(InstallError) as caught:
        entry()
    assert caught.value.extra == extra
    assert str(caught.value).startswith(f"{function} needs the {extra} extra")


def test_scene_from_href_checks_the_imagery_extra(monkeypatch):
    from ftw_cli import Scene

    monkeypatch.setitem(sys.modules, "rasterio", None)
    with pytest.raises(InstallError) as caught:
        Scene.from_href("https://earth-search.aws.element84.com/v1/items/x")
    assert caught.value.extra == "imagery"


def test_every_module_imports_without_the_extras():
    # A fresh interpreter where the extras' packages, and numpy they bring, can't import.
    blocked = [p for packages in EXTRAS.values() for p in packages]
    blocked += ["numpy", "pystac"]
    code = f"""
import pkgutil, sys
for name in {blocked!r}:
    sys.modules[name] = None
import ftw_cli
for module in pkgutil.iter_modules(ftw_cli.__path__):
    __import__(f"ftw_cli.{{module.name}}")
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_the_table_matches_pyproject():
    declared: dict[str, set[str]] = {}
    for requirement in metadata.requires("ftw-cli") or []:
        if marker := re.search(r"extra == ['\"]([\w-]+)['\"]", requirement):
            name = re.match(r"[\w.-]+", requirement)
            assert name
            declared.setdefault(marker[1], set()).add(_normal(name[0]))
    for names in declared.values():  # an extra that includes another, ftw-cli[imagery]
        for nested in re.findall(r"ftw-cli\[([\w-]+)\]", " ".join(names)):
            names |= declared[nested]
    distributions = metadata.packages_distributions()
    missing = [
        p for packages in EXTRAS.values() for p in packages if p not in distributions
    ]
    if missing:
        pytest.skip(
            f"maps import names to distributions only when installed: {missing}"
        )
    table = {
        extra: {_normal(d) for p in packages for d in distributions[p]}
        for extra, packages in EXTRAS.items()
    }
    assert table == {
        extra: {n for n in names if n != "ftw-cli"} for extra, names in declared.items()
    }


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()
