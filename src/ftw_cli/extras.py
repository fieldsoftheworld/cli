"""The optional extras, and the guard functions that need one start with.

A base install must import every module, so modules import an extra's packages
inside the functions that use them, and those functions check for the extra first.
"""

import functools
import importlib.util
from collections.abc import Callable

from ftw_cli.errors import InstallError

# The packages each extra installs, by import name. Kept by hand; a unit test checks
# it against pyproject.toml.
EXTRAS: dict[str, tuple[str, ...]] = {
    "imagery": ("rasterio", "pystac_client", "planetary_computer"),
    "inference": (
        "rasterio",
        "pystac_client",
        "planetary_computer",
        "onnxruntime",
        "fbp",
    ),
    "stats": ("rasterio", "exactextract"),
}


def missing(extra: str) -> tuple[str, ...]:
    """The packages of ``extra`` that aren't installed."""
    return tuple(m for m in EXTRAS[extra] if importlib.util.find_spec(m) is None)


def needs[**P, R](extra: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Make a function raise ``InstallError`` before any work when ``extra`` is missing."""

    def guard(function: Callable[P, R]) -> Callable[P, R]:
        name = function.__name__  # ty: ignore[missing-attribute]

        @functools.wraps(function)
        def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
            if gone := missing(extra):
                raise InstallError(
                    f"{name} needs the {extra} extra "
                    f"({', '.join(gone)} missing): pip install 'ftw-cli[{extra}]'",
                    extra=extra,
                    packages=gone,
                )
            return function(*args, **kwargs)

        return guarded

    return guard
