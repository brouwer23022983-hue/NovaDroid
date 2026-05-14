from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .config import Settings
from .llm_cognition_core import memory_candidates, parse_llm_cognition


@dataclass(frozen=True)
class LLMReasoningProfile:
    provider: str
    model: str
    prompt_format: str
    context_tokens: int
    max_output_tokens: int
    temperature: float
    reasoning_effort: str
    hidden_reasoning_access: bool
    integration_contract: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        hidden = "nee" if not self.hidden_reasoning_access else "ja"
        contract = "; ".join(self.integration_contract)
        return (
            f"LLM-denktank provider={self.provider}, model={self.model}, prompt={self.prompt_format}, "
            f"context={self.context_tokens}, output={self.max_output_tokens}, temp={self.temperature:.2f}, "
            f"reasoning_effort={self.reasoning_effort}, hidden_reasoning_access={hidden}. "
            f"Koppeling: {contract}."
        )


@dataclass(frozen=True)
class LLMBehaviorReport:
    profile: LLMReasoningProfile
    entries: int
    average_duration_seconds: float
    structured_entries: int
    chain_of_thought_leaks: int
    memory_candidates: int
    findings: tuple[str, ...]

    @property
    def structured_ratio(self) -> float:
        if self.entries <= 0:
            return 0.0
        return self.structured_entries / self.entries

    def context_text(self) -> str:
        finding_text = "; ".join(self.findings) if self.findings else "geen directe afwijkingen"
        return (
            f"LLM reverse-engineering: entries={self.entries}, "
            f"avg={self.average_duration_seconds:.1f}s, structured={self.structured_ratio:.0%}, "
            f"cot_leaks={self.chain_of_thought_leaks}, memory_candidates={self.memory_candidates}. "
            f"Findings: {finding_text}."
        )


class LLMIntrospectionCore:
    """Profiles the model interface without pretending hidden reasoning is readable."""

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def profile(self) -> LLMReasoningProfile:
        return LLMReasoningProfile(
            provider=self.settings.provider,
            model=_model_name(self.settings),
            prompt_format=_prompt_format(self.settings),
            context_tokens=self.settings.local_context_tokens,
            max_output_tokens=self.settings.max_output_tokens,
            temperature=self.settings.local_temperature,
            reasoning_effort=self.settings.reasoning_effort,
            hidden_reasoning_access=False,
            integration_contract=(
                "geen verborgen chain-of-thought uitlezen",
                "wel observable input-output en runtime events meten",
                "ConsciousWorkspace bepaalt actieve context",
                "Sensorium/Memory/SystemCore leveren feiten",
                "LLM kiest de uiteindelijke spreekzin",
            ),
        )

    def context_text(self) -> str:
        return self.profile().context_text()

    def status_text(self) -> str:
        return self.context_text()

    def behavior_report(self, *, limit: int = 40) -> LLMBehaviorReport:
        rows = _read_jsonl_tail(self.settings.llm_cognition_path, limit=max(1, limit))
        durations: list[float] = []
        structured_entries = 0
        leaks = 0
        candidate_count = 0
        for row in rows:
            duration = row.get("duration_seconds")
            if isinstance(duration, (int, float)):
                durations.append(float(duration))
            text = str(row.get("text") or "")
            packet = parse_llm_cognition(text)
            if packet.fields:
                structured_entries += 1
            candidate_count += len(memory_candidates(packet))
            if _looks_like_chain_of_thought(text):
                leaks += 1

        entries = len(rows)
        average = sum(durations) / len(durations) if durations else 0.0
        findings = _findings(
            entries=entries,
            average_duration_seconds=average,
            structured_entries=structured_entries,
            chain_of_thought_leaks=leaks,
            memory_candidates=candidate_count,
        )
        return LLMBehaviorReport(
            profile=self.profile(),
            entries=entries,
            average_duration_seconds=average,
            structured_entries=structured_entries,
            chain_of_thought_leaks=leaks,
            memory_candidates=candidate_count,
            findings=findings,
        )


def _model_name(settings: Settings) -> str:
    if settings.provider in {"openai", "chatgpt"}:
        return settings.openai_model
    if settings.provider in {"local_server", "llama-server", "server", "local", "llama", "llama.cpp"}:
        return settings.local_model_path.name
    return settings.provider


def _prompt_format(settings: Settings) -> str:
    if settings.provider in {"openai", "chatgpt"}:
        return "responses-api"
    return settings.local_prompt_format


def _read_jsonl_tail(path: object, *, limit: int) -> list[dict[str, object]]:
    try:
        lines = getattr(path, "read_text")(encoding="utf-8").splitlines()
    except (AttributeError, OSError):
        return []
    rows: list[dict[str, object]] = []
    for line in lines[-limit:]:
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _looks_like_chain_of_thought(text: str) -> bool:
    lowered = str(text or "").lower()
    markers = (
        "here's a thinking process",
        "analyze user input",
        "chain-of-thought",
        "step-by-step",
        "**analyze",
        "system/role:",
    )
    return any(marker in lowered for marker in markers)


def _findings(
    *,
    entries: int,
    average_duration_seconds: float,
    structured_entries: int,
    chain_of_thought_leaks: int,
    memory_candidates: int,
) -> tuple[str, ...]:
    findings: list[str] = []
    if entries <= 0:
        findings.append("nog geen LLM-cognition log om te analyseren")
        return tuple(findings)
    structured_ratio = structured_entries / max(1, entries)
    if structured_ratio < 0.75:
        findings.append("cognition-output volgt het focus/learning/action_hint formaat te weinig")
    if chain_of_thought_leaks:
        findings.append("model lekt Engelse analyse/chain-of-thought tekst in runtime-output")
    if average_duration_seconds > 15:
        findings.append("35B local_server route is traag voor live aanwezigheid")
    if memory_candidates <= 0:
        findings.append("geen bruikbare memory-candidates uit recente cognition")
    if not findings:
        findings.append("black-box gedrag is bruikbaar voor Nova-runtime")
    return tuple(findings)


def build_llm_introspection_core(settings: Settings) -> LLMIntrospectionCore:
    return LLMIntrospectionCore(settings=settings)
