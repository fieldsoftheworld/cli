"""``to_dict()`` for the public frozen dataclasses: results, scenes, models, events."""

from dataclasses import fields, is_dataclass
from datetime import date
from enum import Enum
from pathlib import PurePath
from typing import Any


class Record:
    """Mixin for a frozen dataclass whose fields convert to JSON-safe values."""

    def to_dict(self) -> dict[str, Any]:
        """Every field, in field order, as plain JSON values (optional ones as None)."""
        return _fields(self)


def _fields(record: Any) -> dict[str, Any]:
    return {f.name: _value(getattr(record, f.name)) for f in fields(record)}


def _value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _fields(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, tuple | list):
        return [_value(v) for v in value]
    return value
