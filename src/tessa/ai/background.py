"""What the user knows about the data and the data does not say.

Units, what a channel measures, what a class label means, and which channels must
not be used. It comes from a TOML file the user writes::

    about = '''
    Centrifugal pumps in a water plant. Flow and pressure follow demand, so their
    level says nothing about a fault by itself.
    '''

    [classes]
    fault = "Impeller wear, found at the next inspection"

    [channels.flow_rate]
    unit = "m3/h"
    description = "Measured at the discharge"

    [channels.review_code]
    description = "Filled in by the operator after the event"
    use = false

An existing channel list can be used as it is, with ``[channels]`` entries on top::

    channel_list = "signals.csv"  # columns: channel (or column), unit, description

The text reaches the model through ``create_session`` and ``describe_data``.
``use = false`` is enforced instead: the channel is not loaded at all.
"""

from __future__ import annotations

import csv
import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

__all__ = [
    "BACKGROUND_ENV",
    "Background",
    "ChannelNote",
    "find_background",
    "load_background",
]

# Set by `tessa-agent --context`, or by the user for an MCP client. An environment
# variable, so that it applies even when the model does not ask for it.
BACKGROUND_ENV = "TESSA_CONTEXT"


@dataclass(frozen=True)
class ChannelNote:
    unit: str | None = None
    description: str | None = None
    use: bool = True


@dataclass(frozen=True)
class Background:
    about: str = ""
    classes: dict[str, str] = field(default_factory=dict)
    channels: dict[str, ChannelNote] = field(default_factory=dict)

    def excluded(self) -> dict[str, str]:
        """Channels the user ruled out, with the reason."""
        return {
            name: note.description or "ruled out by the user"
            for name, note in self.channels.items()
            if not note.use
        }

    def note(self, channel: str) -> dict[str, str]:
        """The unit and description of one channel, without the empty ones."""
        note = self.channels.get(channel, ChannelNote())
        pairs = {"unit": note.unit, "description": note.description}
        return {k: v for k, v in pairs.items() if v}


def _check(where: str, value: Any, allowed: dict[str, type]) -> None:
    """Refuse a misspelt or mistyped entry: ignored, a ``use = false`` would not hold."""
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a table, got {value!r}.")
    for key, entry in value.items():
        if key not in allowed:
            raise ValueError(f"{where} has an unknown entry {key!r}; use {sorted(allowed)}.")
        if not isinstance(entry, allowed[key]):
            raise ValueError(f"{where}: {key} must be {allowed[key].__name__}, got {entry!r}.")


def _read_channel_list(path: Path) -> dict[str, ChannelNote]:
    """Units and descriptions from a CSV file with one channel per row."""
    if not path.is_file():
        raise ValueError(f"channel_list {str(path)!r} does not exist.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows, header = list(reader), reader.fieldnames or []
    key = next((c for c in ("channel", "column") if c in header), None)
    if key is None or not {"unit", "description"} & set(header):
        raise ValueError(
            f"channel_list {str(path)!r} needs a 'channel' column and a 'unit' or "
            f"'description' column; it has {header}."
        )
    return {
        row[key]: ChannelNote(row.get("unit") or None, row.get("description") or None)
        for row in rows
        if row[key]
    }


def load_background(path: str | Path) -> Background:
    """Read a context file.

    Raises
    ------
    ValueError
        If the file is missing, is not TOML, or has an entry this does not know.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Context file {str(path)!r} does not exist.")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Context file {str(path)!r} is not valid TOML: {exc}") from exc

    _check(
        "The context file",
        raw,
        {"about": str, "classes": dict, "channel_list": str, "channels": dict},
    )
    classes = raw.get("classes", {})
    _check("[classes]", classes, dict.fromkeys(classes, str))
    channels: dict[str, ChannelNote] = {}
    if listed := raw.get("channel_list"):
        channels = _read_channel_list(path.parent / listed)
    for name, entry in raw.get("channels", {}).items():
        _check(f"[channels.{name}]", entry, {"unit": str, "description": str, "use": bool})
        channels[name] = replace(channels.get(name, ChannelNote()), **entry)
    return Background(
        about=raw.get("about", "").strip(),
        classes=dict(classes),
        channels=channels,
    )


def find_background(path: str | None = None) -> Background:
    """The background from ``path``, else from ``TESSA_CONTEXT``, else an empty one."""
    chosen = path or os.environ.get(BACKGROUND_ENV)
    return load_background(chosen) if chosen else Background()
