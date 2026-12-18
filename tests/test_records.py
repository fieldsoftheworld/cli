import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ftw_cli import ModelName, Stage
from ftw_cli.records import Record


@dataclass(frozen=True)
class Inner(Record):
    stage: Stage


@dataclass(frozen=True)
class Card(Record):
    path: Path
    when: date
    model: ModelName
    inner: Inner
    scenes: tuple[str, ...]
    shares: list[float]
    rasters_dir: Path | None = None
    ok: bool = True


def test_to_dict_is_json_safe_in_field_order():
    card = Card(
        Path("/out/fields.gpkg"),
        date(2024, 5, 1),
        ModelName.PRUE_CCBY_B5,
        Inner(Stage.PREDICT),
        ("S2A_1", "S2B_2"),
        [0.5, 1.0],
    )
    data = card.to_dict()
    assert json.loads(json.dumps(data)) == data
    assert data == {
        "path": "/out/fields.gpkg",
        "when": "2024-05-01",
        "model": "prue-ccby-b5",
        "inner": {"stage": "predict"},
        "scenes": ["S2A_1", "S2B_2"],
        "shares": [0.5, 1.0],
        "rasters_dir": None,
        "ok": True,
    }
    assert list(data) == [
        "path",
        "when",
        "model",
        "inner",
        "scenes",
        "shares",
        "rasters_dir",
        "ok",
    ]
    assert type(data["model"]) is str
