from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nova_core.awareness import AwarenessCore
from nova_core.awareness.adapters import (
    receive_esp32_ear_event,
    receive_esp32_eye_event,
    receive_user_message,
)


def main() -> int:
    base = Path(__file__).resolve().parents[1]
    core = AwarenessCore(
        state_path=base / "runtime" / "awareness_state.json",
        journal_path=base / "runtime" / "event_journal.jsonl",
        seed_path=base / "config" / "nova_core_seed.yaml",
    )

    core.receive_event(receive_user_message("Nova, hoor je mij?"))
    core.receive_event(receive_esp32_ear_event({"detected_text": "Nova", "confidence": 0.88}))
    core.receive_event(receive_esp32_eye_event({"person_detected": True, "confidence": 0.82}))
    core.tick()

    print("State summary:")
    print(json.dumps(core.get_state_summary(), ensure_ascii=False, indent=2))
    print("\nLLM context:")
    print(json.dumps(core.get_llm_context(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

