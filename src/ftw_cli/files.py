"""Write files so a failure never leaves a partial or missing output."""

import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def replacing(out: Path) -> Generator[Path]:
    """Give a temporary path to write to instead of ``out``.

    Use it as ``with replacing(out) as path:`` and write to ``path``. When the block
    ends normally, the new file takes the place of ``out``. If the block raises,
    ``out`` is left as it was and the new file is deleted.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / out.name
        yield staged
        os.replace(staged, out)
