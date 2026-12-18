"""Progress bars on stderr.

Bars only show in a terminal. Pipes and agents see nothing.

``progress()`` turns the library's ``ProgressEvent``s into rich bars. ``bar()`` and
``spinner()`` are for commands that call internal functions. Those functions take a
plain ``(done, total)`` callback, or no callback at all.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager

from rich import progress as rp

from ftw_cli.cli import output
from ftw_cli.progress import OnProgress, ProgressEvent, Stage, Unit

LABELS = {
    Stage.FIND_SCENES: "Finding scenes on the crop calendar",
    Stage.DOWNLOAD_SCENES: "Reading Sentinel-2 bands",
    Stage.DOWNLOAD_MODEL: "Downloading {model}",
    Stage.PREDICT: "Running {model}",
    Stage.POLYGONIZE: "Splitting fields with BoundaryVote",
    Stage.COMPARE: "Matching fields",
}


@contextmanager
def progress(*, model: str | None = None) -> Generator[OnProgress]:
    """An ``on_progress`` callback that shows one transient task per stage.

    A stage with no total shows a spinner. A stage counted in items shows a bar and
    a count. A download shows its size and speed, plus a bar when the total size is
    known.

    ``model`` names the model in the download and prediction labels. If a stage
    isn't in ``LABELS``, its name is used as the label.
    """
    if not output.stderr.is_terminal:
        yield lambda event: None
        return
    shown = _Shown(model)
    try:
        yield shown.update
    finally:
        shown.close()


class _Shown:
    """The stage on screen, shown in its own rich Progress.

    Each new stage gets a new Progress. Stages need different columns, depending on
    their unit and on whether the total is known.
    """

    def __init__(self, model: str | None):
        self.model = model or "the model"
        self.stage: Stage | None = None
        self.live: rp.Progress | None = None
        self.task = rp.TaskID(0)

    def update(self, event: ProgressEvent) -> None:
        if self.live is None or event.stage != self.stage:
            self.close()
            label = LABELS.get(event.stage, str(event.stage)).format(model=self.model)
            self.live = rp.Progress(
                *_columns(event.unit, known=event.total is not None),
                console=output.stderr,
                transient=True,
            )
            self.live.start()
            self.stage = event.stage
            self.task = self.live.add_task(label, total=None)
        self.live.update(self.task, completed=event.done, total=event.total)

    def close(self) -> None:
        if self.live is not None:
            self.live.stop()
            self.live = None


def _columns(unit: Unit, *, known: bool) -> list[rp.ProgressColumn]:
    """The columns for one stage's progress line.

    Every line has a spinner and a label. A bar is added when the total is
    ``known``. Items show a count, like 3/8. Bytes show the size downloaded and
    the speed.
    """
    columns: list[rp.ProgressColumn] = [
        rp.SpinnerColumn("dots", style="#C0D85B"),
        rp.TextColumn("{task.description}"),
    ]
    if known:
        columns.append(rp.BarColumn(complete_style="#22A070", finished_style="#C0D85B"))
    if unit == Unit.BYTES:
        columns += [rp.DownloadColumn(), rp.TransferSpeedColumn()]
    elif known:
        columns.append(rp.MofNCompleteColumn())
    return [*columns, rp.TimeElapsedColumn()]


@contextmanager
def bar(description: str) -> Generator[Callable[[int, int | None], None]]:
    """A progress bar that takes ``(done, total)`` calls and shows a count, like 3/8."""
    with _live(description, _columns(Unit.ITEMS, known=True)) as update:
        yield update


@contextmanager
def spinner(description: str) -> Generator[None]:
    with _live(description, _columns(Unit.ITEMS, known=False)):
        yield


@contextmanager
def _live(
    description: str, columns: list[rp.ProgressColumn]
) -> Generator[Callable[[int, int | None], None]]:
    if not output.stderr.is_terminal:
        yield lambda done, total: None
        return
    with rp.Progress(*columns, console=output.stderr, transient=True) as live:
        task = live.add_task(description, total=None)
        yield lambda done, total: live.update(task, completed=done, total=total)
