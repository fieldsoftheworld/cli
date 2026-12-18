import pickle
from pathlib import Path

import ftw_cli
from ftw_cli import (
    ChecksumError,
    FtwError,
    ModelName,
    NotFoundError,
    NotFoundReason,
    OutputError,
    ValidationError,
    Window,
)


def test_errors_have_one_root_and_no_builtin_bases():
    errors = [getattr(ftw_cli, n) for n in ftw_cli.__all__ if n.endswith("Error")]
    assert len(errors) == 8
    for error in errors:
        assert error.__mro__[error.__mro__.index(FtwError) + 1] is Exception
        assert not issubclass(error, ValueError | OSError | ImportError | LookupError)


def test_errors_survive_pickling_for_process_pools():
    for error in (
        ChecksumError(ModelName.PRUE_CCBY_B5, "aa", "bb"),
        ValidationError("4 bands, needs 8", param="input", expected=8, actual=4),
        OutputError("read-only", path=Path("/x.tif")),
        NotFoundError(
            "no scene",
            reason=NotFoundReason.SCENE,
            window=Window.LATE,
            found=2,
            buffer_days=14,
            cloud_cover_max=20.0,
        ),
    ):
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is type(error)
        assert str(copy) == str(error)
        assert vars(copy) == vars(error)
