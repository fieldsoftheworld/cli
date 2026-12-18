import hashlib
import json
import os
from dataclasses import replace

import pytest

from ftw_cli import (
    ChecksumError,
    ModelName,
    OutputError,
    ProgressEvent,
    RemoteError,
    Stage,
    Unit,
    ValidationError,
    download_model,
    list_models,
    models,
)

WEIGHTS = os.urandom((5 << 19) + 7)  # 2.5 MiB and a bit: three chunks


@pytest.fixture
def served(tmp_path, monkeypatch):
    """The b3 model served from a local file, with a fresh cache."""
    source = tmp_path / "source" / "weights.onnx"
    source.parent.mkdir()
    source.write_bytes(WEIGHTS)
    model = models.MODELS[ModelName.PRUE_CCBY_B3]
    monkeypatch.setitem(
        models.MODELS,
        ModelName.PRUE_CCBY_B3,
        replace(model, url=source.as_uri(), sha256=hashlib.sha256(WEIGHTS).hexdigest()),
    )
    monkeypatch.setenv("FTW_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache" / "models"


def test_download_reports_each_mib_and_caches(served):
    events: list[ProgressEvent] = []
    path = download_model(ModelName.PRUE_CCBY_B3, on_progress=events.append)
    assert path.read_bytes() == WEIGHTS
    assert path.parent == served
    assert [e.done for e in events] == [1 << 20, 2 << 20, len(WEIGHTS)]
    assert {(e.stage, e.total, e.unit) for e in events} == {
        (Stage.DOWNLOAD_MODEL, len(WEIGHTS), Unit.BYTES)
    }
    assert os.listdir(served) == [path.name]


def test_a_cached_model_emits_nothing(served):
    download_model(ModelName.PRUE_CCBY_B3)
    events: list[ProgressEvent] = []
    download_model(ModelName.PRUE_CCBY_B3, on_progress=events.append)
    assert events == []


def test_checksum_mismatch_raises_and_leaves_no_file(served, monkeypatch):
    model = models.MODELS[ModelName.PRUE_CCBY_B3]
    monkeypatch.setitem(
        models.MODELS,
        ModelName.PRUE_CCBY_B3,
        replace(model, sha256="0" * 64),
    )
    with pytest.raises(ChecksumError) as caught:
        download_model(ModelName.PRUE_CCBY_B3)
    assert caught.value.model is ModelName.PRUE_CCBY_B3
    assert caught.value.expected == "0" * 64
    assert caught.value.actual == hashlib.sha256(WEIGHTS).hexdigest()
    assert os.listdir(served) == []


def test_an_unreachable_url_is_a_remote_error(served, monkeypatch):
    model = models.MODELS[ModelName.PRUE_CCBY_B3]
    missing = (served.parent / "nowhere.onnx").as_uri()
    monkeypatch.setitem(
        models.MODELS,
        ModelName.PRUE_CCBY_B3,
        replace(model, url=missing),
    )
    with pytest.raises(RemoteError) as caught:
        download_model(ModelName.PRUE_CCBY_B3)
    assert caught.value.url == missing
    assert isinstance(caught.value.__cause__, OSError)
    assert os.listdir(served) == []


def test_an_unwritable_cache_is_an_output_error(served):
    served.parent.mkdir()
    served.write_text("a file where the models directory should be")
    with pytest.raises(OutputError):
        download_model(ModelName.PRUE_CCBY_B3)


def test_a_failing_callback_propagates(served):
    def stop(event: ProgressEvent) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        download_model(ModelName.PRUE_CCBY_B3, on_progress=stop)
    assert os.listdir(served) == []


def test_an_unknown_model_name_is_a_validation_error():
    with pytest.raises(ValidationError) as caught:
        ModelName("bogus")
    error = caught.value
    assert (error.param, error.actual) == ("model", "bogus")
    assert error.expected == tuple(ModelName)


def test_a_model_name_converts_from_its_value():
    assert ModelName("prue-ccby-b3") is ModelName.PRUE_CCBY_B3


def test_model_names_keep_their_values():
    assert [m.value for m in ModelName] == [
        "prue-ccby-b3",
        "prue-ccby-b5",
        "prue-ccby-b7",
    ]


def test_the_roster_recommends_b5_only():
    roster = list_models()
    assert [m.name for m in roster] == list(ModelName)
    assert [m.name for m in roster if m.default] == [ModelName.PRUE_CCBY_B5]
    assert [m.title for m in roster] == [
        "PRUE B3 (Fast)",
        "PRUE B5 (Standard)",
        "PRUE B7 (Accurate)",
    ]
    assert {(m.version, m.license, m.windows) for m in roster} == {
        ("3.1", "CC-BY-4.0", 2)
    }


def test_cached_reflects_the_cache_directory(served):
    assert not any(m.cached for m in list_models())
    download_model(ModelName.PRUE_CCBY_B3)
    assert [m.name for m in list_models() if m.cached] == [ModelName.PRUE_CCBY_B3]


def test_a_model_round_trips_through_json():
    b5 = list_models()[1]
    data = json.loads(json.dumps(b5.to_dict()))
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
    data["name"] = ModelName(data["name"])
    assert models.Model(**data) == b5
