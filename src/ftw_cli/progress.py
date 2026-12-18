"""Progress events that library calls send to an ``on_progress`` callback.

Events are emitted synchronously from the calling thread. An exception raised by the
callback propagates out of the call.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from ftw_cli.records import Record


class Stage(StrEnum):
    """The library function doing the work; values are the function names."""

    FIND_SCENES = "find_scenes"
    SEARCH_SCENE = "search_scene"
    SEASON_DATES = "season_dates"
    DOWNLOAD_MODEL = "download_model"
    DOWNLOAD_SCENES = "download_scenes"
    PREDICT = "predict"
    POLYGONIZE = "polygonize"
    COMPARE = "compare"


class Unit(StrEnum):
    ITEMS = "items"
    BYTES = "bytes"


@dataclass(frozen=True)
class ProgressEvent(Record):
    """``done`` of ``total`` units of ``stage``; ``total`` is None when unknown."""

    stage: Stage
    done: int
    total: int | None
    unit: Unit


OnProgress = Callable[[ProgressEvent], None]


def started(on_progress: OnProgress | None, stage: Stage) -> None:
    """Tell ``on_progress``, if any, that ``stage`` began: no count, total unknown."""
    if on_progress:
        on_progress(ProgressEvent(stage, 0, None, Unit.ITEMS))
