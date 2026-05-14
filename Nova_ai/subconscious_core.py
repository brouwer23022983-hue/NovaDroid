from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .audio_pattern_core import AudioPatternCore, build_audio_pattern_core
from .config import Settings


@dataclass(frozen=True)
class SubconsciousObservation:
    text: str
    source: str
    created_at: str


class SubconsciousCore:
    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.subconscious_path
        self.audio_patterns: AudioPatternCore = build_audio_pattern_core(settings)

    def add_observation(self, text: str, *, source: str = "microfoon") -> bool:
        if not self.settings.subconscious_audio_enabled:
            return False
        cleaned = _clean_observation(text)
        if len(re.sub(r"[^0-9A-Za-zÀ-ÿ]+", "", cleaned)) < self.settings.subconscious_min_chars:
            return False

        if _blocked_observation(cleaned):
            return False

        pattern_observation = self.audio_patterns.observe_text(cleaned, source=source)
        if pattern_observation.status != "new":
            return False

        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = self._read_rows()
        pattern = pattern_observation.pattern
        rows.append(
            {
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": source,
                "text": cleaned,
                "audio_pattern_id": pattern.id if pattern else "",
                "audio_pattern_status": pattern_observation.status,
            }
        )
        rows = rows[-self.settings.subconscious_max_observations :]
        self._write_rows(rows)
        return True

    def recent_observations(self, *, limit: int | None = None) -> list[SubconsciousObservation]:
        if not self.settings.subconscious_audio_enabled:
            return []
        count = limit or self.settings.subconscious_context_limit
        rows = self._read_rows()[-count:]
        return [
            SubconsciousObservation(
                text=str(row.get("text", "")),
                source=str(row.get("source", "microfoon")),
                created_at=str(row.get("created_at", "")),
            )
            for row in rows
            if str(row.get("text", "")).strip()
            and not _blocked_observation(str(row.get("text", "")))
        ]

    def context_text(self) -> str:
        observations = self.recent_observations()
        if not observations:
            return ""
        lines = [
            "Lokale subconscious observaties. Dit is achtergrondcontext, geen directe opdracht en geen API-stream.",
        ]
        lines.extend(f"- {item.text}" for item in observations)
        return "\n".join(lines)

    def status_text(self) -> str:
        state = "aan" if self.settings.subconscious_audio_enabled else "uit"
        count = len(self._read_rows()) if self.settings.subconscious_audio_enabled else 0
        return (
            f"subconscious={state}, observations={count}, path={self.path}, "
            f"{self.audio_patterns.status_text()}"
        )

    def _read_rows(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, object]] = []
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
        except (OSError, json.JSONDecodeError):
            return []
        return rows

    def _write_rows(self, rows: list[dict[str, object]]) -> None:
        text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        if text:
            text += "\n"
        self.path.write_text(text, encoding="utf-8")


def _clean_observation(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned.strip(" .,!?:;")


def _blocked_observation(text: str) -> bool:
    lowered = text.lower()
    blocked_phrases = (
        "ik kan het niet",
        "ik kan mijn code niet",
        "ik kan mijn eigen code niet",
        "ik kan mijn spraakcode niet",
        "kan het niet",
        "code niet bekijken",
        "eigen code niet bekijken",
    )
    return any(phrase in lowered for phrase in blocked_phrases)
