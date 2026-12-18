"""The errors library calls raise on expected failures.

Every one is an ``FtwError``, with no built-in exception as a base, so ``except
FtwError`` catches all of them and nothing else. ``str(error)`` is a message for
people; the attributes are for code. A wrapped error keeps its cause in
``__cause__``. Bugs propagate unwrapped.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ftw_cli.imagery import Window
    from ftw_cli.models import ModelName


class FtwError(Exception):
    """Base of every error ftw-cli raises on purpose."""

    def __reduce__(self):
        # Keyword-only constructors can't be replayed from ``args``, so rebuild from
        # the message and restore the attributes; errors then cross process pools.
        return _rebuild, (type(self), self.args), self.__dict__


def _rebuild(kind: type[FtwError], args: tuple) -> FtwError:
    error = kind.__new__(kind)
    error.args = args
    return error


class ValidationError(FtwError):
    """A bad input or parameter: fix the request."""

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        expected: Any | None = None,
        actual: Any | None = None,
    ):
        super().__init__(message)
        self.param = param
        self.expected = expected
        self.actual = actual


class NotFoundReason(StrEnum):
    """What a ``NotFoundError`` from the imagery functions found missing."""

    SEASON = "season"  # the crop calendar has no season there; try another area
    SCENE = "scene"  # no scene is clear enough and covers the area; loosen the search


class NotFoundError(FtwError):
    """Nothing matches, such as no scene, season, place, or fields: change the area or dates.

    ``reason`` is set by the imagery functions and is ``None`` elsewhere. A missing
    scene also sets ``window`` (``None`` from ``search_scene``), the search's
    ``buffer_days`` and ``cloud_cover_max``, and ``found``. That is how many scenes
    were under the cloud limit but didn't cover enough of the area.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: NotFoundReason | None = None,
        window: Window | None = None,
        found: int | None = None,
        buffer_days: int | None = None,
        cloud_cover_max: float | None = None,
    ):
        super().__init__(message)
        self.reason = reason
        self.window = window
        self.found = found
        self.buffer_days = buffer_days
        self.cloud_cover_max = cloud_cover_max


class RemoteError(FtwError):
    """A remote service failed (STAC, Hugging Face, crop calendar, COG host): retry later."""

    def __init__(self, message: str, *, url: str | None = None):
        super().__init__(message)
        self.url = url


class ChecksumError(FtwError):
    """Downloaded weights don't match their pinned sha256: clear the cache entry, retry."""

    def __init__(self, model: ModelName, expected: str, actual: str):
        super().__init__(
            f"{model}: downloaded weights have sha256 {actual}, expected {expected}"
        )
        self.model = model
        self.expected = expected
        self.actual = actual


class OutputError(FtwError):
    """The destination can't be written: fix the path or permissions."""

    def __init__(self, message: str, *, path: Path):
        super().__init__(message)
        self.path = path


class ModelError(FtwError):
    """onnxruntime failed on every available provider."""

    def __init__(self, message: str, *, model: ModelName):
        super().__init__(message)
        self.model = model


class InstallError(FtwError):
    """The function's extra isn't installed: ``pip install 'ftw-cli[<extra>]'``."""

    def __init__(self, message: str, *, extra: str, packages: tuple[str, ...]):
        super().__init__(message)
        self.extra = extra
        self.packages = packages
