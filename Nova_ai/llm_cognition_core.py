from __future__ import annotations

import re
from dataclasses import dataclass


COGNITION_KEYS = {
    "focus",
    "observation",
    "learning",
    "memory",
    "next_intent",
    "action_hint",
    "self_check",
    "confidence",
}


@dataclass(frozen=True)
class LLMCognitionPacket:
    raw_text: str
    fields: dict[str, str]
    repeated_count: int = 0

    def summary_text(self) -> str:
        ordered = [
            key
            for key in (
                "focus",
                "observation",
                "learning",
                "memory",
                "next_intent",
                "action_hint",
                "self_check",
            )
            if self.fields.get(key)
        ]
        if not ordered:
            return self.raw_text.strip()
        return "\n".join(f"{key}={self.fields[key]}" for key in ordered)


def parse_llm_cognition(text: str, *, recent_texts: list[str] | tuple[str, ...] = ()) -> LLMCognitionPacket:
    cleaned = _clean_text(text)
    fields: dict[str, str] = {}
    current_key = ""
    for raw_line in cleaned.splitlines():
        line = raw_line.strip(" -\t")
        if not line:
            continue
        key, value = _split_field(line)
        if key:
            current_key = key
            fields[key] = _merge_field(fields.get(key, ""), value)
            continue
        if current_key:
            fields[current_key] = _merge_field(fields[current_key], line)

    repeated_count = count_recent_repetitions(cleaned, recent_texts)
    return LLMCognitionPacket(raw_text=cleaned, fields=fields, repeated_count=repeated_count)


def count_recent_repetitions(text: str, recent_texts: list[str] | tuple[str, ...]) -> int:
    normalized = _normalize_for_compare(text)
    if not normalized:
        return 0
    count = 0
    for recent in reversed(tuple(recent_texts)[-8:]):
        if _normalize_for_compare(recent) == normalized:
            count += 1
            continue
        break
    return count


def memory_candidates(packet: LLMCognitionPacket) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    for key in ("learning", "memory", "next_intent", "self_check"):
        value = packet.fields.get(key, "").strip()
        if not _useful_memory_value(value):
            continue
        memory_key = "nova:llm_cognition:" + _slug(f"{key}-{value}", max_length=42)
        candidates.append((memory_key, value))
    return candidates[:4]


def _split_field(line: str) -> tuple[str, str]:
    match = re.match(r"^([A-Za-z_][A-Za-z0-9_ -]{1,32})\s*[:=]\s*(.+)$", line)
    if not match:
        return "", ""
    key = match.group(1).strip().lower().replace(" ", "_").replace("-", "_")
    value = match.group(2).strip()
    if key not in COGNITION_KEYS:
        return "", ""
    return key, value


def _merge_field(current: str, value: str) -> str:
    value = value.strip()
    if not current:
        return value
    if not value:
        return current
    return f"{current} {value}"


def _clean_text(text: str) -> str:
    cleaned = str(text or "").strip()
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in cleaned.splitlines() if line.strip())


def _normalize_for_compare(text: str) -> str:
    lowered = text.lower()
    lowered = re.sub(r"\s+", " ", lowered)
    lowered = re.sub(r"[^a-z0-9 _=:\-]+", "", lowered)
    return lowered.strip()


def _useful_memory_value(value: str) -> bool:
    cleaned = " ".join(value.strip().lower().split())
    if len(cleaned) < 10:
        return False
    generic = (
        "wachten op nieuwe input",
        "verwachten op nieuwe input",
        "verder wachten op nieuwe input",
        "objectherkenning verbeteren",
        "verbeteren van objectherkenning",
        "visuele context en objecten",
    )
    return cleaned not in generic


def _slug(value: str, *, max_length: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (slug[:max_length].strip("-") or "focus")
