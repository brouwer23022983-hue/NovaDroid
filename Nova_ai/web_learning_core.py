from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable, Any
from urllib import error, parse, request

from .config import Settings
from .memory import MemoryStore


WEB_LEARNING_SOURCE = "web_learning"
WEB_LEARNING_DRIVE_KEY = "nova:drive:web_visual_learning"
WEB_LEARNING_POLICY_KEY = "nova:policy:web_learning_sources"
WEB_LEARNING_EXPERIENCE_PREFIX = "nova:experience:web_visual:"
WEB_LEARNING_MEMORY_PREFIX = "nova:web_learning:"


@dataclass(frozen=True)
class WebLearningCandidate:
    label: str
    query: str
    source: str
    confidence: float
    reason: str


@dataclass(frozen=True)
class WebLookupResult:
    status: str
    title: str = ""
    extract: str = ""
    url: str = ""
    source: str = "wikipedia"
    error: str = ""


@dataclass(frozen=True)
class WebLearningResult:
    created_at: str
    trigger: str
    status: str
    query: str = ""
    title: str = ""
    summary: str = ""
    url: str = ""
    source: str = "wikipedia"
    memory_key: str = ""
    experience_key: str = ""
    candidate: WebLearningCandidate | None = None
    reason: str = ""
    error: str = ""

    def context_text(self) -> str:
        if self.status == "learned":
            return (
                f"WebLearning status=learned query={self.query!r}, title={self.title!r}, "
                f"memory={self.memory_key}"
            )
        reason = f", reason={self.reason}" if self.reason else ""
        return f"WebLearning status={self.status}, query={self.query!r}{reason}"


LookupFn = Callable[..., WebLookupResult]


class WebLearningCore:
    """Memory-gated web learning for stable visual labels.

    This is not a free browser agent. It only activates when Nova has the
    web-visual learning drive in memory and when the live vision state exposes
    a semantic label that is worth looking up.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        memory: MemoryStore,
        lookup: LookupFn | None = None,
    ) -> None:
        self.settings = settings
        self.memory = memory
        self.lookup = lookup or wikipedia_lookup
        self.state_path = settings.web_learning_state_path

    def status_text(self) -> str:
        state = "aan" if self.settings.web_learning_enabled else "uit"
        autonomy = "aan" if self.settings.web_learning_autonomy_enabled else "uit"
        drive = "aan" if self._memory_drive_active() else "ontbreekt"
        latest = self._read_state().get("latest", {})
        status = latest.get("status", "geen") if isinstance(latest, dict) else "geen"
        return (
            f"web_learning={state}, autonomy={autonomy}, drive_memory={drive}, "
            f"source={self.settings.web_learning_source}, latest={status}, path={self.state_path}"
        )

    def context_text(self) -> str:
        state = self._read_state()
        latest = state.get("latest", {})
        if not isinstance(latest, dict):
            return self.status_text()
        query = str(latest.get("query", "") or "")
        status = str(latest.get("status", "geen") or "geen")
        title = str(latest.get("title", "") or "")
        if status == "learned":
            return f"WebLearning: laatst geleerd query={query!r}, title={title!r}."
        reason = str(latest.get("reason", "") or "")
        return f"WebLearning: latest={status}, query={query!r}, reason={reason or 'geen'}."

    def evaluate_visual_state(self) -> WebLearningCandidate | None:
        state = _read_json(self.settings.vision_live_state_path)
        return _candidate_from_vision_state(state)

    def learn_from_visual_state(self, *, trigger: str = "timer") -> WebLearningResult:
        if not self.settings.web_learning_enabled:
            result = self._result(trigger=trigger, status="disabled", reason="settings disabled")
            self._write_state(result)
            return result
        if not self.settings.web_learning_autonomy_enabled:
            result = self._result(trigger=trigger, status="disabled", reason="autonomy disabled")
            self._write_state(result)
            return result
        if not self._memory_drive_active():
            result = self._result(trigger=trigger, status="disabled", reason="drive memory missing")
            self._write_state(result)
            return result

        candidate = self.evaluate_visual_state()
        if candidate is None:
            result = self._result(trigger=trigger, status="no_candidate", reason="geen semantisch visueel label")
            self._write_state(result)
            return result
        if candidate.confidence < self.settings.web_learning_min_confidence:
            result = self._result(
                trigger=trigger,
                status="no_candidate",
                candidate=candidate,
                query=candidate.query,
                reason="confidence te laag",
            )
            self._write_state(result)
            return result

        source = self.settings.web_learning_source.strip().lower()
        if source != "wikipedia":
            result = self._result(
                trigger=trigger,
                status="unsupported_source",
                candidate=candidate,
                query=candidate.query,
                reason=f"source {source!r} is niet ondersteund",
            )
            self._write_state(result)
            return result

        cooldown = self._cooldown_remaining(candidate.query)
        if cooldown > 0:
            result = self._result(
                trigger=trigger,
                status="cooldown",
                candidate=candidate,
                query=candidate.query,
                reason=f"nog {cooldown:.0f}s cooldown",
            )
            self._write_state(result)
            return result

        lookup = self.lookup(
            query=candidate.query,
            language=self.settings.web_learning_language,
            timeout_seconds=self.settings.web_learning_timeout_seconds,
            max_summary_chars=self.settings.web_learning_max_summary_chars,
        )
        if lookup.status != "found":
            result = self._result(
                trigger=trigger,
                status=lookup.status or "not_found",
                candidate=candidate,
                query=candidate.query,
                reason="lookup gaf geen bruikbare bron",
                error=lookup.error,
            )
            self._write_state(result)
            return result

        memory_key, experience_key = self._store_learning(candidate, lookup)
        result = WebLearningResult(
            created_at=_now(),
            trigger=trigger,
            status="learned",
            query=candidate.query,
            title=lookup.title,
            summary=lookup.extract,
            url=lookup.url,
            source=lookup.source,
            memory_key=memory_key,
            experience_key=experience_key,
            candidate=candidate,
            reason="memory_drive + vision_candidate + veilige bron",
        )
        self._write_state(result)
        return result

    def _store_learning(
        self,
        candidate: WebLearningCandidate,
        lookup: WebLookupResult,
    ) -> tuple[str, str]:
        slug = _slug(candidate.query)
        memory_key = WEB_LEARNING_MEMORY_PREFIX + slug
        experience_key = WEB_LEARNING_EXPERIENCE_PREFIX + slug
        value = (
            f"Bron={lookup.source}; query={candidate.query}; titel={lookup.title}; "
            f"url={lookup.url}; samenvatting={lookup.extract}"
        )
        experience = (
            f"Nova zag visueel label '{candidate.label}' via {candidate.source} "
            f"({candidate.reason}) en zocht vrijwillig een veilige bron op. "
            f"Mogelijke betekenis: {lookup.title}. Samenvatting: {lookup.extract}. "
            f"Bron: {lookup.url}"
        )
        self.memory.upsert_memory(memory_key, value, WEB_LEARNING_SOURCE)
        self.memory.upsert_memory(experience_key, experience, WEB_LEARNING_SOURCE)
        return memory_key, experience_key

    def _memory_drive_active(self) -> bool:
        for item in self.memory.list_memories(limit=500, include_training_artifacts=True):
            if item.key == WEB_LEARNING_DRIVE_KEY:
                return True
        return False

    def _cooldown_remaining(self, query: str) -> float:
        cooldown = max(0.0, float(self.settings.web_learning_cooldown_seconds))
        if cooldown <= 0:
            return 0.0
        state = self._read_state()
        now = time.time()
        for row in state.get("recent_queries", []):
            if not isinstance(row, dict):
                continue
            if str(row.get("query", "")).lower() != query.lower():
                continue
            created = _parse_time(str(row.get("created_at", "") or ""))
            if created <= 0:
                continue
            elapsed = now - created
            if elapsed < cooldown:
                return cooldown - elapsed
        return 0.0

    def _result(
        self,
        *,
        trigger: str,
        status: str,
        candidate: WebLearningCandidate | None = None,
        query: str = "",
        reason: str = "",
        error: str = "",
    ) -> WebLearningResult:
        return WebLearningResult(
            created_at=_now(),
            trigger=trigger,
            status=status,
            query=query,
            candidate=candidate,
            reason=reason,
            error=error,
        )

    def _read_state(self) -> dict[str, Any]:
        return _read_json(self.state_path)

    def _write_state(self, result: WebLearningResult) -> None:
        state = self._read_state()
        recent = state.get("recent_queries", [])
        if not isinstance(recent, list):
            recent = []
        if result.query:
            recent.append(
                {
                    "created_at": result.created_at,
                    "query": result.query,
                    "status": result.status,
                    "source": result.source,
                }
            )
        payload = {
            "created_at": _now(),
            "enabled": self.settings.web_learning_enabled,
            "autonomy_enabled": self.settings.web_learning_autonomy_enabled,
            "source": self.settings.web_learning_source,
            "language": self.settings.web_learning_language,
            "latest": _result_to_dict(result),
            "recent_queries": recent[-40:],
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def seed_web_learning_memory(memory: MemoryStore) -> int:
    seeds = {
        WEB_LEARNING_DRIVE_KEY: (
            "Web-visual learning drive: als Nova een onbekend maar stabiel visueel label ziet, "
            "mag zij vrijwillig een veilige web-learning intent vormen, Wikipedia raadplegen, "
            "en brongebonden kennis plus de visuele ervaring opslaan in memory. Dit is permissie "
            "en nieuwsgierigheidsrichting, geen verplichte promptopdracht en geen vrije Google-scrape."
        ),
        WEB_LEARNING_POLICY_KEY: (
            "Web-learning bronbeleid: gebruik standaard alleen veilige, brongebonden adapters zoals "
            "Wikipedia/MediaWiki; sla titel, korte samenvatting, url en onzekerheid op; geen secrets, "
            "geen login, geen willekeurige scraping en geen hardwareactie vanuit webresultaat."
        ),
    }
    existing = {item.key: item.value for item in memory.list_memories(limit=500, include_training_artifacts=True)}
    changed = 0
    for key, value in seeds.items():
        cleaned = _clean_memory_value(value)
        if existing.get(key) == cleaned:
            continue
        memory.upsert_memory(key, value, WEB_LEARNING_SOURCE)
        changed += 1
    return changed


def build_web_learning_core(settings: Settings, memory: MemoryStore) -> WebLearningCore:
    return WebLearningCore(settings=settings, memory=memory)


def wikipedia_lookup(
    *,
    query: str,
    language: str = "nl",
    timeout_seconds: int = 8,
    max_summary_chars: int = 700,
) -> WebLookupResult:
    clean_query = _clean_query(query)
    if not clean_query:
        return WebLookupResult(status="not_found", error="lege query")
    lang = _clean_language(language)
    timeout = max(1, int(timeout_seconds))
    try:
        title, page_url = _wikipedia_opensearch(clean_query, lang, timeout)
        if not title:
            return WebLookupResult(status="not_found", error="geen titel gevonden")
        extract = _wikipedia_extract(title, lang, timeout)
        if not extract:
            return WebLookupResult(status="not_found", title=title, url=page_url, error="geen extract gevonden")
        return WebLookupResult(
            status="found",
            title=title,
            extract=_short(extract, max_summary_chars),
            url=page_url or f"https://{lang}.wikipedia.org/wiki/{parse.quote(title.replace(' ', '_'))}",
            source="wikipedia",
        )
    except (TimeoutError, OSError, error.URLError, json.JSONDecodeError) as exc:
        return WebLookupResult(status="error", error=f"{exc.__class__.__name__}: {exc}")


def _wikipedia_opensearch(query: str, language: str, timeout_seconds: int) -> tuple[str, str]:
    params = parse.urlencode(
        {
            "action": "opensearch",
            "search": query,
            "limit": "1",
            "namespace": "0",
            "format": "json",
        }
    )
    data = _get_json(f"https://{language}.wikipedia.org/w/api.php?{params}", timeout_seconds)
    if not isinstance(data, list) or len(data) < 4:
        return "", ""
    titles = data[1] if isinstance(data[1], list) else []
    urls = data[3] if isinstance(data[3], list) else []
    title = str(titles[0]) if titles else ""
    page_url = str(urls[0]) if urls else ""
    return title, page_url


def _wikipedia_extract(title: str, language: str, timeout_seconds: int) -> str:
    params = parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "redirects": "1",
            "titles": title,
            "format": "json",
            "formatversion": "2",
        }
    )
    data = _get_json(f"https://{language}.wikipedia.org/w/api.php?{params}", timeout_seconds)
    query = data.get("query") if isinstance(data, dict) else {}
    pages = query.get("pages") if isinstance(query, dict) else []
    if not isinstance(pages, list) or not pages:
        return ""
    page = pages[0] if isinstance(pages[0], dict) else {}
    return " ".join(str(page.get("extract", "") or "").split())


def _get_json(url: str, timeout_seconds: int) -> Any:
    req = request.Request(
        url,
        headers={
            "User-Agent": "NovaAI/0.1 local web-learning adapter (MediaWiki API)",
            "Accept": "application/json",
        },
    )
    with request.urlopen(req, timeout=timeout_seconds) as response:
        raw = response.read().decode("utf-8")
    return json.loads(raw)


def _candidate_from_vision_state(state: dict[str, Any]) -> WebLearningCandidate | None:
    if not state:
        return None
    candidates: list[WebLearningCandidate] = []

    def add(raw_label: object, *, source: str, confidence: float, reason: str) -> None:
        label = str(raw_label or "").strip()
        if not _is_semantic_visual_label(label):
            return
        query = _clean_query(label)
        if not query:
            return
        candidates.append(
            WebLearningCandidate(
                label=label,
                query=query,
                source=source,
                confidence=max(0.0, min(1.0, float(confidence))),
                reason=reason,
            )
        )

    for item in _list_value(state.get("last_preview_objects")):
        if isinstance(item, dict):
            add(
                item.get("label") or item.get("name") or item.get("kind") or item.get("type"),
                source="last_preview_objects",
                confidence=_float_value(item.get("confidence"), 0.62),
                reason="preview object label",
            )
        else:
            add(item, source="last_preview_objects", confidence=0.58, reason="preview object string")

    add(
        state.get("active_pattern_label"),
        source="active_pattern_label",
        confidence=0.56,
        reason="active visual pattern label",
    )

    last_frame = state.get("last_frame") if isinstance(state.get("last_frame"), dict) else {}
    for item in _list_value(last_frame.get("objects") if isinstance(last_frame, dict) else None):
        if isinstance(item, dict):
            add(
                item.get("label") or item.get("name") or item.get("kind") or item.get("type"),
                source="last_frame.objects",
                confidence=_float_value(item.get("confidence"), 0.54),
                reason="frame object label",
            )
        else:
            add(item, source="last_frame.objects", confidence=0.52, reason="frame object string")

    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item.confidence, item.source, item.label.lower()))
    return candidates[0]


def _is_semantic_visual_label(label: str) -> bool:
    raw = str(label or "").strip()
    if len(raw) < 3:
        return False
    lowered = raw.lower().strip()
    if re.fullmatch(r"[0-9_.\-]+", lowered):
        return False
    normalized = re.sub(r"[\s\-]+", "_", lowered)
    if normalized.startswith(_GENERIC_VISUAL_PREFIXES):
        return False
    if re.match(r"^(visual_pattern|pattern|obj|skel|face|box|region)[_\-\s]*[0-9a-z]*$", lowered):
        return False
    if lowered.startswith(("visual_pattern", "resolution_", "bbox", "camera_")):
        return False
    if "candidate" in lowered:
        return False
    if lowered in _GENERIC_VISUAL_LABELS:
        return False
    query = _clean_query(raw)
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    if not tokens:
        return False
    if all(token in _GENERIC_VISUAL_TOKENS for token in tokens):
        return False
    return True


def _clean_query(value: str) -> str:
    cleaned = str(value or "").replace("_", " ")
    cleaned = re.sub(r"[^\w\s.'()/-]+", " ", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,/;-")
    if len(cleaned) > 80:
        cleaned = cleaned[:80].rsplit(" ", 1)[0].strip() or cleaned[:80].strip()
    return cleaned


def _clean_language(value: str) -> str:
    cleaned = re.sub(r"[^a-z-]+", "", str(value or "").lower())
    return cleaned or "nl"


def _read_json(path: object) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _list_value(value: object) -> list[object]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _float_value(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _result_to_dict(result: WebLearningResult) -> dict[str, Any]:
    data = asdict(result)
    return data


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_time(value: str) -> float:
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return 0.0


def _slug(value: str, max_length: int = 48) -> str:
    lowered = str(value or "").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return slug[:max_length].strip("-") or "unknown"


def _short(text: str, limit: int) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _clean_memory_value(value: str) -> str:
    cleaned = value.strip().strip(" .?!,;:")
    return re.sub(r"\s+", " ", cleaned)


_GENERIC_VISUAL_LABELS = {
    "body",
    "camera",
    "camera frame",
    "camera_frame",
    "center",
    "face",
    "frame",
    "human",
    "lit scene",
    "lit_scene",
    "object",
    "person",
    "person skeleton",
    "person_skeleton",
    "scene",
    "skeleton",
    "unknown",
    "edge region",
    "edge_region",
    "eye focus",
    "eye_focus",
    "eye pattern",
    "eye_pattern",
    "foreground",
    "motion region",
    "motion_region",
    "visual edges",
    "visual_edges",
}

_GENERIC_VISUAL_PREFIXES = (
    "edge_region",
    "eye_focus",
    "eye_pattern",
    "foreground_candidate",
    "motion_region",
    "object_candidate",
    "person_candidate",
)

_GENERIC_VISUAL_TOKENS = {
    "body",
    "bottom",
    "box",
    "bright",
    "camera",
    "center",
    "edge",
    "edges",
    "eye",
    "face",
    "focus",
    "foreground",
    "frame",
    "human",
    "light",
    "lit",
    "left",
    "low",
    "middle",
    "motion",
    "object",
    "pattern",
    "person",
    "region",
    "resolution",
    "right",
    "scene",
    "skeleton",
    "top",
    "unknown",
    "upper",
    "visual",
}
