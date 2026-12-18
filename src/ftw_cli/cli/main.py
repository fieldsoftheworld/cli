"""The ``ftw`` app. It registers every command and holds the ones outside a group.

``ftw schema`` reads the same parameter help as ``--help``, so the two always agree.
A test fails if a command or parameter has no help text.
"""

import inspect
import sys
import types
import typing
from enum import Enum
from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter
from rich.panel import Panel
from rich.table import Table

from ftw_cli import OutputError, ValidationError, __version__
from ftw_cli.cli import data, detect, fields, output
from ftw_cli.cli.bars import spinner

app = App(
    name="ftw",
    version=__version__,
    help="Fields of The World: agricultural field boundaries.",
    default_parameter=Parameter(negative=""),
)
COMMANDS = (
    data.data,
    data.view,
    detect.detect,
    detect.predict,
    detect.polygonize,
    fields.compare,
    fields.stats,
    detect.imagery_app,
    detect.models,
)
for command in COMMANDS:
    app.command(command)
app.register_install_completion_command()

EXAMPLES = [
    ("Explore", 'ftw data query "Story County, Iowa"'),
    ("", 'ftw data query "Beauce, France" --year all'),
    ("", 'ftw view "Chartres, France" --out chartres.png'),
    ("Detect", 'ftw detect "Poltava, Ukraine" --year 2024 --out poltava.gpkg'),
]


@app.default
def home():
    """A few commands to start from."""
    if not output.console.is_terminal:
        app.help_print()
        return
    examples = Table.grid(padding=(0, 2))
    for group, command in EXAMPLES:
        examples.add_row(f"[bold #C0D85B]{group}[/]", command)
    output.console.print(
        Panel(
            examples,
            title=f"[bold #C0D85B]ftw[/] Fields of The World [dim]{__version__}[/]",
            subtitle="[dim]ftw --help · ftw --install-completion[/]",
            subtitle_align="left",
            border_style="#22A070",
            padding=(1, 2),
            expand=False,
        )
    )


@app.meta.default
def _meta(
    *tokens: Annotated[str, Parameter(show=False, allow_leading_hyphen=True)],
    json: Annotated[
        bool | None,
        Parameter(
            negative="", help="Print JSON. Default when stdout is not a terminal."
        ),
    ] = None,
):
    output.configure(json)
    return app(tokens)


@app.command
def doctor():
    """Check the install and network access."""
    from ftw_cli.cli import doctor as checks

    with spinner("Checking the install and the network"):
        rows = checks.run()
    output.emit(rows, title="ftw doctor")
    if any(r["status"] == "failed" for r in rows):
        raise SystemExit(1)


@app.command
def schema(
    *command: Annotated[str, Parameter(help="A command, such as `data query`.")],
):
    """Print command parameters as JSON Schema."""
    found = commands(app)
    if command:
        name = " ".join(("ftw", *command))
        if name not in found:
            raise ValidationError(
                f"no command {name!r}; try one of: {', '.join(found)}",
                param="command",
                expected=list(found),
                actual=name,
            )
        found = {name: found[name]}
    output.print_json({name: json_schema(sub) for name, sub in found.items()})


@app.command
def skill(
    *,
    out: Annotated[
        Path | None,
        Parameter(help="Install as DIR/ftw/SKILL.md, e.g. ~/.claude/skills."),
    ] = None,
):
    """Print the agent skill, or install it with --out."""
    packaged = Path(__file__).parents[1] / "SKILL.md"
    # Editable installs don't copy it into the package; read it from the repo instead.
    source = Path(__file__).parents[3] / "skills" / "ftw" / "SKILL.md"
    text = (packaged if packaged.exists() else source).read_text()
    if out is None:
        sys.stdout.write(text)
        return
    path = out.expanduser() / "ftw" / "SKILL.md"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    except OSError as e:
        raise OutputError(f"can't write {path}: {e}", path=path) from e
    output.emit({"path": str(path)})


def run():
    sys.excepthook = output.report
    app.meta()


SCALARS = {
    str: "string",
    Path: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


def commands(app: App, path: tuple[str, ...] = ("ftw",)) -> dict[str, App]:
    """Every runnable command under ``app``.

    Each key is the command as it is typed, such as ``ftw data query``.
    """
    found = {}
    for name in app:
        if name.startswith("-"):
            continue
        sub = app[name]
        if sub.default_command:
            found[" ".join((*path, name))] = sub
        found |= commands(sub, (*path, name))
    return found


def json_schema(command: App) -> dict:
    """``command``'s parameters as JSON Schema, for agents.

    It adds two keys that JSON Schema doesn't have. ``positional`` lists the
    parameters given by position, in order. ``aliases`` lists a parameter's other
    flag names.
    """
    properties, required, positional = {}, [], []
    for arg in command.assemble_argument_collection(parse_docstring=True):
        name = arg.name.lstrip("-")
        prop = _type(arg.hint) | {"description": arg.parameter.help or ""}
        if len(arg.names) > 1:
            prop["aliases"] = list(arg.names)
        if (default := arg.field_info.default) is not inspect.Parameter.empty:
            prop["default"] = (
                str(default) if isinstance(default, Path | Enum) else default
            )
        if arg.required:
            required.append(name)
        if arg.index is not None:
            positional.append(name)
        properties[name] = prop
    return {
        "description": command.help,
        "type": "object",
        "properties": properties,
        "required": required,
        "positional": positional,
    }


def _type(hint: object) -> dict:
    args = typing.get_args(hint)
    if typing.get_origin(hint) is typing.Literal:
        return {"type": "string", "enum": list(args)}
    if isinstance(hint, type) and issubclass(hint, Enum):
        return {"type": "string", "enum": [m.value for m in hint]}
    if isinstance(hint, types.UnionType) and type(None) in args:
        (inner,) = [a for a in args if a is not type(None)]
        described = _type(inner)
        return described | {"type": [described["type"], "null"]}
    return {"type": SCALARS.get(hint, "string")}
