import io
import json

from rich.console import Console

from ftw_cli import ProgressEvent, Stage, Unit
from ftw_cli.cli import bars, output


def test_progress_event_round_trips_through_json():
    event = ProgressEvent(Stage.DOWNLOAD_MODEL, 1 << 20, None, Unit.BYTES)
    data = json.loads(json.dumps(event.to_dict()))
    assert data == {
        "stage": "download_model",
        "done": 1048576,
        "total": None,
        "unit": "bytes",
    }
    assert list(data) == ["stage", "done", "total", "unit"]
    restored = ProgressEvent(
        Stage(data["stage"]), data["done"], data["total"], Unit(data["unit"])
    )
    assert restored == event


def terminal(monkeypatch) -> io.StringIO:
    """Route the CLI's stderr to a fake terminal and return what it shows."""
    screen = io.StringIO()
    console = Console(file=screen, force_terminal=True, width=120)
    monkeypatch.setattr(output, "stderr", console)
    return screen


def test_the_adapter_opens_one_task_per_stage_with_its_label(monkeypatch):
    screen = terminal(monkeypatch)
    with bars.progress(model="prue-ccby-b5") as on_progress:
        on_progress(ProgressEvent(Stage.DOWNLOAD_MODEL, 1 << 20, 2 << 20, Unit.BYTES))
        on_progress(ProgressEvent(Stage.PREDICT, 3, 8, Unit.ITEMS))
        on_progress(ProgressEvent(Stage.POLYGONIZE, 0, None, Unit.ITEMS))
        on_progress(ProgressEvent("future_stage", 0, None, Unit.ITEMS))  # ty: ignore[invalid-argument-type]
    shown = screen.getvalue()
    assert "Downloading prue-ccby-b5" in shown
    assert "1.0/2.1 MB" in shown
    assert "Running prue-ccby-b5" in shown and "3/8" in shown
    assert "Splitting fields with BoundaryVote" in shown
    assert "future_stage" in shown


def test_the_adapter_is_silent_off_a_terminal(monkeypatch):
    screen = io.StringIO()
    monkeypatch.setattr(output, "stderr", Console(file=screen, force_terminal=False))
    with bars.progress() as on_progress:
        on_progress(ProgressEvent(Stage.COMPARE, 0, None, Unit.ITEMS))
    assert screen.getvalue() == ""
