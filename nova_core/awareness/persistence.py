from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from nova_core.log_rotation import rotate_file_if_needed

from .models import AwarenessState, NovaEvent

JOURNAL_MAX_BYTES = 25 * 1024 * 1024
JOURNAL_BACKUPS = 3


def load_state(path: str | Path) -> AwarenessState:
    target = Path(path)
    if not target.exists():
        return AwarenessState()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return AwarenessState()
    if not isinstance(data, dict):
        return AwarenessState()
    if data.get("current_focus") and "current_focus_updated_at" not in data:
        data["current_focus_updated_at"] = 0.0
    return AwarenessState(**data)


def save_state(state: AwarenessState, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(asdict(state), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_journal(
    event: NovaEvent,
    salience_result: dict[str, Any],
    action_suggestions: list[dict[str, Any]],
    path: str | Path,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rotate_file_if_needed(target, max_bytes=JOURNAL_MAX_BYTES, backups=JOURNAL_BACKUPS)
    row = {
        "event": event.compact_dict(),
        "salience": _jsonable(salience_result),
        "action_suggestions": _jsonable(action_suggestions),
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(key): _jsonable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_jsonable(item) for item in value]
        return str(value)
