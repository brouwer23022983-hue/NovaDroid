from __future__ import annotations

from pathlib import Path

from nova_core.awareness import AwarenessCore
from nova_core.awareness.adapters import receive_user_message
from nova_core.awareness.models import AwarenessState, NovaEvent
from nova_core.awareness.modules import update_modules
from nova_core.awareness.salience import score_event


def test_care_damping_limits_closeness_and_rupture_jump() -> None:
    state = AwarenessState()
    before_closeness = float(state.module_state["LILT"]["closeness_pull"])
    before_rupture = float(state.module_state["CARE"]["rupture_probability"])
    event = NovaEvent.create(
        source="user",
        type="user_message",
        payload={"text": "dit is kut en half werk, fix nu!"},
        confidence=0.95,
        priority_hint=1.0,
    )

    updated = update_modules(state, event, score_event(event, state))

    assert abs(float(updated.module_state["LILT"]["closeness_pull"]) - before_closeness) <= 0.25
    assert abs(float(updated.module_state["CARE"]["rupture_probability"]) - before_rupture) <= 0.25


def test_stale_focus_can_move_to_sensorium_attention() -> None:
    state = AwarenessState(current_focus="user_message", current_focus_updated_at=0.0)
    event = NovaEvent.create(
        source="sensorium",
        type="system_event",
        payload={
            "sensorium_mode": "nominal",
            "attention_focus": ["hearing"],
            "modalities": {"hearing": "configured"},
        },
        confidence=0.86,
        priority_hint=0.08,
    )

    updated = update_modules(state, event, score_event(event, state))

    assert updated.current_focus == "hearing"


def test_awareness_core_processes_event_and_creates_pending_action(tmp_path: Path) -> None:
    core = AwarenessCore(
        state_path=tmp_path / "awareness_state.json",
        journal_path=tmp_path / "event_journal.jsonl",
    )

    core.receive_event(receive_user_message("Nova, hoor je mij?"))
    actions = core.tick()

    assert actions
    assert core.state.pending_actions
    assert (tmp_path / "awareness_state.json").exists()
    assert (tmp_path / "event_journal.jsonl").exists()


def test_llm_context_does_not_include_full_raw_journal(tmp_path: Path) -> None:
    core = AwarenessCore(
        state_path=tmp_path / "awareness_state.json",
        journal_path=tmp_path / "event_journal.jsonl",
    )
    core.process_event(receive_user_message("Nova, dit is compacte context"))

    context = core.get_llm_context()
    text = str(context).lower()

    assert "journal" not in context
    assert "event_journal" not in text
    assert "relevant_recent_events" in context


def test_llm_context_deduplicates_repeated_idle_events(tmp_path: Path) -> None:
    core = AwarenessCore(
        state_path=tmp_path / "awareness_state.json",
        journal_path=tmp_path / "event_journal.jsonl",
    )
    event = NovaEvent.create(
        source="sensorium",
        type="system_event",
        payload={
            "sensorium_mode": "nominal",
            "attention_focus": ["hearing"],
            "modalities": {"hearing": "configured"},
        },
        confidence=0.86,
        priority_hint=0.08,
    )

    for _ in range(6):
        core.process_event(event)

    recent = core.get_llm_context()["relevant_recent_events"]

    assert len(recent) == 1
