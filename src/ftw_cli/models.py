"""Released FTW models in ONNX, pinned to a Hugging Face commit and checked by sha256."""

import hashlib
import http.client
import os
import tempfile
import urllib.request
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import IO, NoReturn

from ftw_cli.errors import ChecksumError, OutputError, RemoteError, ValidationError
from ftw_cli.progress import OnProgress, ProgressEvent, Stage, Unit
from ftw_cli.records import Record

PRUE_CCBY = "https://huggingface.co/fieldsoftheworld/ftw-prue-ccby/resolve/ffe4452768e1054b1d7c2ab39b84b4170f90c7cf/"


class ModelName(StrEnum):
    """A released model; the values are contract (CLI flags and cache file names)."""

    PRUE_CCBY_B3 = "prue-ccby-b3"
    PRUE_CCBY_B5 = "prue-ccby-b5"
    PRUE_CCBY_B7 = "prue-ccby-b7"

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        raise ValidationError(
            f"unknown model {value!r}; use one of: {', '.join(cls)}",
            param="model",
            expected=tuple(cls),
            actual=value,
        )


@dataclass(frozen=True)
class Model(Record):
    """A released model and what running it takes."""

    name: ModelName
    title: str
    description: str
    # The PRUE release the weights come from.
    version: str
    license: str
    # Pinned to a Hugging Face commit.
    url: str
    sha256: str
    # Sentinel-2 scenes per input; the imagery has 4 bands per scene.
    windows: int = 2
    # The recommended model, used when none is named. Exactly one has it.
    default: bool = False
    # Imagery is divided by this before inference.
    normalization: float = 3000.0
    # Upsampling applied before the model; FTW's Sentinel-2 models expect 2 (10 m to 5 m).
    resize_factor: int = 2
    # Whether the weights are in the local cache; set by ``list_models``.
    cached: bool = False


MODELS: dict[ModelName, Model] = {
    model.name: model
    for model in (
        Model(
            ModelName.PRUE_CCBY_B3,
            "PRUE B3 (Fast)",
            "PRUE U-Net, EfficientNet-B3, trained on CC-BY/CC0 countries. Fastest.",
            "3.1",
            "CC-BY-4.0",
            PRUE_CCBY + "prue_efnetb3_ccby-b35d59a6.onnx",
            "37f8d087147bb08a2c9ef5c46e7ec4d720d740aa24ccef2eee242243149dd5df",
        ),
        Model(
            ModelName.PRUE_CCBY_B5,
            "PRUE B5 (Standard)",
            "PRUE U-Net, EfficientNet-B5, trained on CC-BY/CC0 countries.",
            "3.1",
            "CC-BY-4.0",
            PRUE_CCBY + "prue_efnetb5_ccby-4fd92b24.onnx",
            "592b619cfcdd3c87765de3cb7ef32d737334cd9c3ac0c2fdb33cb7025e63e0e2",
            default=True,
        ),
        Model(
            ModelName.PRUE_CCBY_B7,
            "PRUE B7 (Accurate)",
            "PRUE U-Net, EfficientNet-B7, trained on CC-BY/CC0 countries. Most accurate.",
            "3.1",
            "CC-BY-4.0",
            PRUE_CCBY + "prue_efnetb7_ccby-4bfbbbde.onnx",
            "fd6798f82b84d3a74338a7091ca98723e4b2bf0221cf7a8eaa8a779908345f3b",
        ),
    )
}
CHUNK = 1 << 20


def cache_dir() -> Path:
    return Path(os.environ.get("FTW_CACHE_DIR", Path.home() / ".cache" / "ftw-cli"))


def list_models() -> list[Model]:
    """The released models, the recommended one marked ``default``.

    ``cached`` says whether each one's weights are already in the local cache.
    """
    return [
        replace(model, cached=_path(name).exists()) for name, model in MODELS.items()
    ]


def default_model() -> ModelName:
    """The roster's recommended model, read at call time."""
    return next(name for name, model in MODELS.items() if model.default)


def download_model(name: ModelName, *, on_progress: OnProgress | None = None) -> Path:
    """Local path to model ``name``, downloading and verifying it on first use.

    The weights come from a pinned Hugging Face URL, are checked against their sha256,
    and are cached under ``$FTW_CACHE_DIR/models`` (default ``~/.cache/ftw-cli/models``).
    A cached model returns at once. While downloading, ``on_progress`` gets a
    ``download_model`` event per MiB, counted in bytes.

    Raises ``ValidationError`` for an unknown ``name``, ``RemoteError`` if the
    download fails, ``ChecksumError`` if the file doesn't match its sha256, and
    ``OutputError`` if the cache can't be written.
    """
    name = ModelName(name)
    path = _path(name)
    if path.exists():
        return path
    model = MODELS[name]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Download beside the target and rename, so a concurrent reader never sees a
        # partial file.
        fd, partial = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    except OSError as e:
        raise OutputError(f"can't write the model cache: {e}", path=path) from e
    try:
        with os.fdopen(fd, "wb") as file:
            actual = _download(model.url, file, path, on_progress)
        if actual != model.sha256:
            raise ChecksumError(name, model.sha256, actual)
        try:
            os.replace(partial, path)
        except OSError as e:
            raise OutputError(f"can't write the model cache: {e}", path=path) from e
    except BaseException:
        Path(partial).unlink(missing_ok=True)
        raise
    return path


def _download(
    url: str, file: IO[bytes], path: Path, on_progress: OnProgress | None
) -> str:
    """Stream ``url`` into ``file``; the sha256 of what was written."""
    digest = hashlib.sha256()
    try:
        response = urllib.request.urlopen(url)
    except OSError as e:
        raise RemoteError(f"can't download {url}: {e}", url=url) from e
    with response:
        total = int(response.headers.get("Content-Length") or 0) or None
        done = 0
        while True:
            try:
                chunk = response.read(CHUNK)
            except (OSError, http.client.HTTPException) as e:
                raise RemoteError(f"download of {url} failed: {e}", url=url) from e
            if not chunk:
                break
            digest.update(chunk)
            try:
                file.write(chunk)
            except OSError as e:
                raise OutputError(f"can't write the model cache: {e}", path=path) from e
            done += len(chunk)
            if on_progress:
                on_progress(
                    ProgressEvent(Stage.DOWNLOAD_MODEL, done, total, Unit.BYTES)
                )
    return digest.hexdigest()


def _path(name: ModelName) -> Path:
    return cache_dir() / "models" / MODELS[name].url.rsplit("/", 1)[-1]
