from __future__ import annotations

from pathlib import Path

from nova_core.awareness.models import AwarenessState
from nova_core.awareness.models import NovaEvent
from nova_core.awareness import persistence
from nova_core.awareness.persistence import load_state, save_state


def test_persistence_load_save_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    state = AwarenessState(mode="reality", current_focus="ears", active_goals=["test"])

    save_state(state, path)
    loaded = load_state(path)

    assert loaded.mode == "reality"
    assert loaded.current_focus == "ears"
    assert loaded.active_goals == ["test"]


def test_persistence_migrates_old_focus_without_timestamp(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text('{"mode":"pc","current_focus":"user_message"}\n', encoding="utf-8")

    loaded = load_state(path)

    assert loaded.current_focus == "user_message"
    assert loaded.current_focus_updated_at == 0.0


def test_append_journal_rotates_existing_large_file(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_text("oude regel\n", encoding="utf-8")
    monkeypatch.setattr(persistence, "JOURNAL_MAX_BYTES", 1)
    monkeypatch.setattr(persistence, "JOURNAL_BACKUPS", 2)

    persistence.append_journal(
        NovaEvent.create(source="test", type="system_event", payload={"summary": "nieuw"}),
        {"score": 0.1},
        [{"type": "wait"}],
        path,
    )

    assert (tmp_path / "journal.jsonl.1").read_text(encoding="utf-8") == "oude regel\n"
    assert '"source": "test"' in path.read_text(encoding="utf-8")
