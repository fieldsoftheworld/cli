"""Fields of The World field boundaries, as a library and the ``ftw`` command."""

from importlib.metadata import version as _version

from ftw_cli.areas import BBox
from ftw_cli.errors import (
    ChecksumError,
    FtwError,
    InstallError,
    ModelError,
    NotFoundError,
    NotFoundReason,
    OutputError,
    RemoteError,
    ValidationError,
)
from ftw_cli.imagery import (
    DownloadResult,
    Host,
    Scene,
    Window,
    download_scenes,
    find_scenes,
    search_scene,
    season_dates,
)
from ftw_cli.inference import PolygonizeResult, PredictResult, polygonize, predict
from ftw_cli.match import CompareResult, compare
from ftw_cli.models import Model, ModelName, download_model, list_models
from ftw_cli.pipeline import DetectResult, detect
from ftw_cli.progress import ProgressEvent, Stage, Unit

__version__ = _version("ftw-cli")

__all__ = [
    "BBox",
    "ChecksumError",
    "CompareResult",
    "DetectResult",
    "DownloadResult",
    "FtwError",
    "Host",
    "InstallError",
    "Model",
    "ModelError",
    "ModelName",
    "NotFoundError",
    "NotFoundReason",
    "OutputError",
    "PolygonizeResult",
    "PredictResult",
    "ProgressEvent",
    "RemoteError",
    "Scene",
    "Stage",
    "Unit",
    "ValidationError",
    "Window",
    "__version__",
    "compare",
    "detect",
    "download_model",
    "download_scenes",
    "find_scenes",
    "list_models",
    "polygonize",
    "predict",
    "search_scene",
    "season_dates",
]
