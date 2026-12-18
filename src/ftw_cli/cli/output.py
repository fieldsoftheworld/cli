"""Everything the ``ftw`` command writes to the terminal, except progress bars.

Results go to stdout as tables for people, or JSON for agents and pipes. Expected
failures are ``FtwError``s. Each prints one red ``error:`` line to stderr and exits 1.
The built-in errors in ``EXPECTED`` print the same way. They are a safety net for
bad input that no check catches yet. Anything else is a bug and keeps its traceback.
"""

import json
import sys
from types import TracebackType

import duckdb
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ftw_cli import models
from ftw_cli.errors import ChecksumError, FtwError

console = Console()
stderr = Console(stderr=True)
JSON = False
# Integer columns that are labels, so no thousands separators.
IDENTIFIERS = {"year", "zone"}
SPARKS = "▁▂▃▄▅▆▇█"
# Built-in errors that bad input can still cause deep in DuckDB, Pillow or GDAL.
EXPECTED = (LookupError, ValueError, OSError, duckdb.Error)


def configure(json_mode: bool | None) -> None:
    """Choose JSON or tables for this run.

    ``--json`` turns JSON on. Without it, JSON is used whenever stdout is not a
    terminal.
    """
    global JSON
    JSON = json_mode if json_mode is not None else not sys.stdout.isatty()


def emit(data: dict | list[dict], title: str | None = None) -> None:
    """Print ``data`` as one line of JSON in JSON mode, or as a table otherwise.

    A dict becomes a table of keys and values, without the keys whose value is None.
    A list of dicts becomes a table with one row per dict.
    """
    if JSON:
        sys.stdout.write(json.dumps(data, default=str) + "\n")
    elif isinstance(data, dict):
        table = Table(title=title, show_header=False, box=None, padding=(0, 2))
        table.add_column(style="#7EC185")
        table.add_column(style="bold")
        for key, value in data.items():
            if value is not None:  # JSON keeps the null. A table row would be empty.
                table.add_row(key, _cell(key, value))
        console.print(table)
    elif not data:
        console.print("[dim]no results[/dim]")
    else:
        table = Table(title=title)
        for column, value in data[0].items():
            numeric = isinstance(value, int | float) and not isinstance(value, bool)
            right = numeric and column not in IDENTIFIERS
            table.add_column(column, justify="right" if right else "left")
        for row in data:
            table.add_row(*(_cell(k, v) for k, v in row.items()))
        console.print(table)


def print_json(data: object) -> None:
    """Print ``data`` as JSON, even in a terminal.

    In a terminal it is indented and colored. When piped, it is one compact line.
    """
    if JSON:
        sys.stdout.write(json.dumps(data, default=str) + "\n")
    else:
        console.print_json(data=data, default=str)


def trend(label: str, values: list[float], keys: list[object]) -> None:
    """Print a one-line sparkline of ``values``.

    Prints nothing in JSON mode, or when there are fewer than two values.
    """
    if JSON or len(values) < 2:
        return
    lo, hi = min(values), max(values)
    line = "".join(
        SPARKS[round((v - lo) / (hi - lo) * (len(SPARKS) - 1)) if hi > lo else 0]
        for v in values
    )
    change = f"  {values[-1] / values[0] - 1:+.0%} since {keys[0]}" if values[0] else ""
    console.print(
        f"{label}  {keys[0]} [#22A070]{line}[/] {keys[-1]}[dim]{change}[/dim]"
    )


def report(
    kind: type[BaseException],
    error: BaseException,
    traceback: TracebackType | None,
) -> None:
    """Report an uncaught error. Installed as ``sys.excepthook``.

    An ``FtwError`` or an ``EXPECTED`` error prints one ``error:`` line. Anything
    else prints its traceback. Python exits with code 1 in both cases.
    """
    if issubclass(kind, (FtwError, *EXPECTED)):
        stderr.print(f"[red]error:[/red] {escape(message(error))}", soft_wrap=True)
    else:
        sys.__excepthook__(kind, error, traceback)


def message(error: BaseException) -> str:
    """The text of the ``error:`` line.

    For a checksum mismatch, it also says which cache folder to clear.
    """
    if isinstance(error, ChecksumError):
        cache = models.cache_dir() / "models"
        return f"{error}; clear the cache entry in {cache} and retry"
    return str(error)


def _cell(key: str, value: object) -> str:
    if isinstance(value, list | tuple):
        numbers = all(isinstance(v, int | float) for v in value)
        return (", " if numbers else "\n").join(_cell(key, v) for v in value)
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and key not in IDENTIFIERS
    ):
        return f"{value:,}"
    return "" if value is None else str(value)
