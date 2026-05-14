from __future__ import annotations

from nova_core.awareness.models import AwarenessState, NovaEvent
from nova_core.awareness.salience import score_event


def test_user_message_scores_above_reflection_tick() -> None:
    state = AwarenessState()
    user = NovaEvent.create(source="user", type="user_message", payload={"text": "Nova?"})
    tick = NovaEvent.create(source="awareness", type="reflection_tick", payload={})

    assert score_event(user, state)["score"] > score_event(tick, state)["score"]


def test_error_event_urgency_high() -> None:
    event = NovaEvent.create(source="system", type="error_event", payload={"message": "sensor fault"})

    assert score_event(event, AwarenessState())["urgency"] >= 0.90


def test_hearing_event_with_nova_has_high_relevance() -> None:
    event = NovaEvent.create(
        source="ears_v1",
        type="hearing_event",
        payload={"detected_text": "Nova hoor je mij"},
    )

    assert score_event(event, AwarenessState())["relevance"] >= 0.80

