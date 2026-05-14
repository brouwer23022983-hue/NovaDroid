from __future__ import annotations

import re
import unicodedata


_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u052f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]"
)
_SPEECH_SAFE_RE = re.compile(r"[^A-Za-z0-9 .,!?;:'\"()/%+\-]")
_MOJIBAKE_MARKERS = (
    "\u00c3",
    "\u00c2",
    "\u00e2\u20ac",
    "\u00e2\u20ac\u201c",
    "\u00e2\u20ac\u201d",
    "\u00e2\u20ac\u0153",
    "\u00e2\u20ac\u009d",
    "\u00e4\u00b8",
    "\u00e4\u00ba",
    "\u00e5",
    "\u00e6",
    "\u00e7",
    "\u00e8\u00ae",
    "\u00e8\u00af",
    "\u00e3\u20ac",
    "\u00ef\u00bc",
)
_BAD_DUTCH_ENDINGS = {"dan", "en", "maar", "want", "om", "te", "dat", "als", "via", "door", "met", "voor"}


def clean_local_answer_text(text: str) -> str:
    cleaned = strip_foreign_or_mojibake_tail(text)
    if cleaned:
        return cleaned
    return "Lokale modeloutput was onbruikbaar; antwoord geblokkeerd door tekstfilter."


def clean_text_for_speech(text: str) -> str:
    cleaned = strip_foreign_or_mojibake_tail(text)
    if not cleaned:
        cleaned = "Lokale modeloutput was onbruikbaar."
    cleaned = unicodedata.normalize("NFKD", cleaned)
    cleaned = cleaned.encode("ascii", "ignore").decode("ascii")
    cleaned = _SPEECH_SAFE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def strip_foreign_or_mojibake_tail(text: str) -> str:
    cleaned = text.strip()
    index = _first_bad_text_index(cleaned)
    if index is None:
        return cleaned

    before = cleaned[:index].rstrip(" ,;:-")
    words = before.split()
    if len(words) < 4:
        return ""
    last_word = words[-1].strip(".,!?;:").lower()
    if last_word in _BAD_DUTCH_ENDINGS:
        return ""
    if before and before[-1] not in ".!?":
        before += "."
    return before


def _first_bad_text_index(text: str) -> int | None:
    indices: list[int] = []
    script_match = _FOREIGN_SCRIPT_RE.search(text)
    if script_match:
        indices.append(script_match.start())
    for marker in _MOJIBAKE_MARKERS:
        found = text.find(marker)
        if found >= 0:
            indices.append(found)
    if not indices:
        return None
    return min(indices)
