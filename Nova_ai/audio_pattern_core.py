from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings


@dataclass(frozen=True)
class AudioPattern:
    id: str
    label: str
    created_at: str
    updated_at: str
    seen_count: int
    normalized: str
    tokens: tuple[str, ...]
    example: str
    sources: tuple[str, ...]


@dataclass(frozen=True)
class AudioPatternObservation:
    status: str
    pattern: AudioPattern | None
    similarity: float
    reason: str


class AudioPatternCore:
    """Learns compact speech/audio transcript patterns without storing raw audio."""

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.path = Path(settings.audio_pattern_memory_path)

    def observe_text(self, text: str, *, source: str = "microfoon") -> AudioPatternObservation:
        if not self.settings.audio_pattern_memory_enabled:
            return AudioPatternObservation("disabled", None, 0.0, "audio pattern memory staat uit")
        normalized = _normalize(text)
        tokens = _tokens(normalized)
        if len("".join(tokens)) < self.settings.subconscious_min_chars:
            return AudioPatternObservation("ignored", None, 0.0, "te kort")
        patterns = self._read_patterns()
        index, similarity = _nearest_pattern(patterns, tokens)
        if index is not None and similarity >= self.settings.audio_pattern_match_threshold:
            pattern = _updated_pattern(patterns[index], normalized, tokens, source)
            patterns[index] = pattern
            self._write_patterns(patterns)
            return AudioPatternObservation("known", pattern, similarity, "bekend patroon herkend")

        if len(patterns) >= max(1, self.settings.audio_pattern_max_patterns):
            pattern = patterns[index or 0] if patterns else None
            return AudioPatternObservation("ignored", pattern, similarity, "pattern geheugen vol")

        pattern = _new_pattern(len(patterns) + 1, normalized, tokens, source)
        patterns.append(pattern)
        self._write_patterns(patterns)
        return AudioPatternObservation("new", pattern, similarity, "nieuw patroon geleerd")

    def recent_patterns(self, *, limit: int = 8) -> list[AudioPattern]:
        return sorted(
            self._read_patterns(),
            key=lambda item: (item.updated_at, item.seen_count),
            reverse=True,
        )[: max(0, limit)]

    def status_text(self) -> str:
        state = "aan" if self.settings.audio_pattern_memory_enabled else "uit"
        return f"audio_patterns={state}, patterns={len(self._read_patterns())}, path={self.path}"

    def _read_patterns(self) -> list[AudioPattern]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        raw_patterns = data.get("patterns", []) if isinstance(data, dict) else []
        patterns: list[AudioPattern] = []
        for item in raw_patterns:
            if not isinstance(item, dict):
                continue
            try:
                patterns.append(
                    AudioPattern(
                        id=str(item.get("id") or f"audio_pattern_{len(patterns) + 1:03d}"),
                        label=str(item.get("label") or item.get("id") or "audio_pattern"),
                        created_at=str(item.get("created_at") or _now()),
                        updated_at=str(item.get("updated_at") or _now()),
                        seen_count=max(1, int(item.get("seen_count", 1) or 1)),
                        normalized=str(item.get("normalized") or ""),
                        tokens=tuple(str(token) for token in item.get("tokens", []) if str(token).strip()),
                        example=str(item.get("example") or ""),
                        sources=tuple(str(source) for source in item.get("sources", []) if str(source).strip()),
                    )
                )
            except (TypeError, ValueError):
                continue
        return patterns

    def _write_patterns(self, patterns: list[AudioPattern]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "updated_at": _now(),
            "raw_audio_storage": False,
            "note": "Geen raw audio. Alleen compacte transcript/patroonherkenning.",
            "patterns": [asdict(pattern) for pattern in patterns[-self.settings.audio_pattern_max_patterns :]],
        }
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _new_pattern(index: int, normalized: str, tokens: tuple[str, ...], source: str) -> AudioPattern:
    pattern_id = f"audio_pattern_{index:03d}"
    now = _now()
    return AudioPattern(
        id=pattern_id,
        label=pattern_id,
        created_at=now,
        updated_at=now,
        seen_count=1,
        normalized=normalized,
        tokens=tokens,
        example=normalized,
        sources=tuple([source]),
    )


def _updated_pattern(
    pattern: AudioPattern,
    normalized: str,
    tokens: tuple[str, ...],
    source: str,
) -> AudioPattern:
    merged_tokens = tuple(sorted(set((*pattern.tokens, *tokens))))
    sources = tuple(dict.fromkeys((*pattern.sources, source)))
    return AudioPattern(
        id=pattern.id,
        label=pattern.label,
        created_at=pattern.created_at,
        updated_at=_now(),
        seen_count=pattern.seen_count + 1,
        normalized=pattern.normalized or normalized,
        tokens=merged_tokens,
        example=pattern.example or normalized,
        sources=sources[:8],
    )


def _nearest_pattern(patterns: list[AudioPattern], tokens: tuple[str, ...]) -> tuple[int | None, float]:
    if not patterns or not tokens:
        return None, 0.0
    best_index: int | None = None
    best_score = 0.0
    token_set = set(tokens)
    for index, pattern in enumerate(patterns):
        score = _similarity(token_set, set(pattern.tokens))
        if score > best_score:
            best_index = index
            best_score = score
    return best_index, best_score


def _similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    union = len(left | right)
    return overlap / union if union else 0.0


def _normalize(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned.strip(" .,!?:;")


def _tokens(text: str) -> tuple[str, ...]:
    stopwords = {
        "de",
        "het",
        "een",
        "en",
        "of",
        "ik",
        "je",
        "jij",
        "we",
        "ze",
        "is",
        "te",
        "van",
        "voor",
        "op",
        "in",
        "dat",
        "dit",
        "die",
        "nou",
        "uh",
        "eh",
    }
    values = []
    for token in re.findall(r"[0-9a-zA-ZÀ-ÿ_]{2,}", text):
        if token in stopwords:
            continue
        values.append(token)
    return tuple(dict.fromkeys(values))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_audio_pattern_core(settings: Settings) -> AudioPatternCore:
    return AudioPatternCore(settings=settings)
