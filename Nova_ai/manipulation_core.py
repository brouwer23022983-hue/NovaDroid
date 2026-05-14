from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from .config import Settings
from .providers import AIProvider


NOVA_MANIPULATION_ACTIONS = [
    "move_hand",
    "grasp_object",
    "release_object",
    "detach_from_plane",
    "attach_to_plane",
    "move_object",
    "open_by_rotate",
    "adjust_by_rotate",
    "close_by_rotate",
    "open_by_slide",
    "adjust_by_slide",
    "close_by_slide",
    "wipe_on_plane",
    "ask_clarification",
]


@dataclass(frozen=True)
class ManipulationStep:
    action: str
    target: str
    instruction: str
    hand: str = "right"
    precondition: str = ""
    effect: str = ""

    def action_call(self) -> str:
        if self.action == "ask_clarification":
            return self.action
        return f"{self.action}({self.hand})"


@dataclass(frozen=True)
class ManipulationPlan:
    instruction_summary: str
    steps: list[ManipulationStep]
    environment_before: str
    environment_after: str
    question: str = ""
    ready_to_execute: bool = False
    requires_confirmation: bool = True

    def to_json(self) -> str:
        payload = asdict(self)
        payload["task_cohesion"] = {
            "task_sequence": [step.action_call() for step in self.steps],
            "step_instructions": [step.instruction for step in self.steps],
            "object_name": f"<{self.steps[0].target}>" if self.steps else "",
            "hand_sequence": [step.hand for step in self.steps],
        }
        payload["safety"] = {
            "ready_to_execute": self.ready_to_execute,
            "requires_confirmation": self.requires_confirmation,
            "note": "Dit is een plan. Hardware-uitvoering gebeurt pas via een aparte driver en bevestiging.",
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def spoken_summary(self) -> str:
        if self.question:
            return self.question
        if not self.steps:
            return "Geen veilig manipulatieplan beschikbaar."
        return f"Veilig manipulatieplan: {len(self.steps)} stappen. {self.instruction_summary}"


class ManipulationCore:
    def __init__(self, *, settings: Settings, provider: AIProvider) -> None:
        self.settings = settings
        self.provider = provider

    def plan(self, instruction: str, environment: str = "") -> ManipulationPlan:
        if self.settings.provider == "mock":
            return self._local_plan(instruction, environment)

        raw = self.provider.generate(
            instructions=self._planner_instructions(),
            user_input=self._planner_input(instruction, environment),
            settings=self.settings,
        )
        return self._parse_model_plan(raw, instruction, environment)

    def _planner_instructions(self) -> str:
        actions = ", ".join(NOVA_MANIPULATION_ACTIONS)
        return f"""
Je bent de manipulatielaag van Nova. Je zet een menselijke opdracht om naar een
veilig, gestructureerd robotplan.

Gebruik alleen deze acties: {actions}.

Maak geen motorcode en voer niets uit. Plan alleen. Als object, omgeving of doel
onduidelijk is, gebruik ask_clarification en vul question.

Antwoord alleen met geldig JSON in deze vorm:
{{
  "instruction_summary": "...",
  "environment_before": "...",
  "environment_after": "...",
  "question": "",
  "steps": [
    {{
      "action": "move_hand",
      "target": "object",
      "instruction": "korte stap",
      "hand": "right",
      "precondition": "waar moet op gelet worden",
      "effect": "verwachte toestand na deze stap"
    }}
  ],
  "ready_to_execute": false,
  "requires_confirmation": true
}}
""".strip()

    def _planner_input(self, instruction: str, environment: str) -> str:
        env = environment.strip() or "Geen expliciete omgeving opgegeven."
        return f"Opdracht: {instruction}\nOmgeving: {env}"

    def _parse_model_plan(
        self,
        raw: str,
        instruction: str,
        environment: str,
    ) -> ManipulationPlan:
        try:
            data = json.loads(_extract_json(raw))
        except json.JSONDecodeError:
            return self._unreadable_plan(instruction, environment)

        if not isinstance(data, dict):
            return self._unreadable_plan(instruction, environment)

        raw_steps = data.get("steps", [])
        if not isinstance(raw_steps, list):
            return self._unreadable_plan(instruction, environment)

        steps = []
        for item in raw_steps:
            if not isinstance(item, dict):
                return self._unreadable_plan(instruction, environment)
            action = str(item.get("action", "ask_clarification"))
            if action not in NOVA_MANIPULATION_ACTIONS:
                action = "ask_clarification"
            hand = str(item.get("hand", "right")) or "right"
            if hand not in {"left", "right", "both", "none"}:
                hand = "right"
            steps.append(
                ManipulationStep(
                    action=action,
                    target=str(item.get("target", "")),
                    instruction=str(item.get("instruction", "")),
                    hand=hand,
                    precondition=str(item.get("precondition", "")),
                    effect=str(item.get("effect", "")),
                )
            )

        return ManipulationPlan(
            instruction_summary=str(data.get("instruction_summary", instruction)),
            steps=steps,
            environment_before=str(data.get("environment_before", environment or "onbekend")),
            environment_after=str(data.get("environment_after", "onbekend")),
            question=str(data.get("question", "")),
            ready_to_execute=bool(data.get("ready_to_execute", False)),
            requires_confirmation=bool(data.get("requires_confirmation", True)),
        )

    def _unreadable_plan(self, instruction: str, environment: str) -> ManipulationPlan:
        return ManipulationPlan(
            instruction_summary=f"Plan voor: {instruction}",
            steps=[
                ManipulationStep(
                    action="ask_clarification",
                    target="user",
                    instruction="Vraag om een duidelijkere opdracht.",
                    precondition="plan is niet betrouwbaar te parsen",
                    effect="wachten op verduidelijking",
                )
            ],
            environment_before=environment or "onbekend",
            environment_after="onbekend",
            question="Ik kon het plan niet betrouwbaar lezen. Kun je de opdracht concreter maken?",
        )

    def _local_plan(self, instruction: str, environment: str) -> ManipulationPlan:
        lowered = instruction.lower()
        target = _guess_target(lowered)
        if not target:
            return ManipulationPlan(
                instruction_summary=f"Onduidelijke opdracht: {instruction}",
                steps=[
                    ManipulationStep(
                        action="ask_clarification",
                        target="user",
                        instruction="Vraag welk object Nova moet manipuleren.",
                        hand="none",
                        precondition="object is onbekend",
                        effect="wachten op verduidelijking",
                    )
                ],
                environment_before=environment or "onbekend",
                environment_after="onbekend",
                question="Welk object bedoel je precies?",
            )

        if any(word in lowered for word in ["pak", "grijp", "neem", "til"]):
            steps = [
                ManipulationStep("move_hand", target, f"Beweeg de rechterhand naar {target}.", precondition="hand is vrij", effect="hand staat bij object"),
                ManipulationStep("grasp_object", target, f"Pak {target} voorzichtig vast.", precondition="hand staat bij object", effect="object is vastgepakt"),
                ManipulationStep("detach_from_plane", target, f"Til {target} los van het oppervlak.", precondition="object is vastgepakt", effect="object is vrij van het oppervlak"),
            ]
            summary = f"{target} oppakken."
            after = f"{target} is vastgepakt en opgetild."
        elif any(word in lowered for word in ["leg", "zet", "plaats"]):
            steps = [
                ManipulationStep("move_object", target, f"Beweeg het vastgehouden object naar {target}.", precondition="object is vastgepakt", effect="object is boven doelpositie"),
                ManipulationStep("attach_to_plane", target, f"Plaats het object bij {target}.", precondition="object is boven doelpositie", effect="object rust op doelpositie"),
                ManipulationStep("release_object", target, "Laat het object los.", precondition="object is geplaatst", effect="hand is vrij"),
            ]
            summary = f"Object plaatsen bij {target}."
            after = f"Het object ligt bij {target}."
        elif "open" in lowered:
            action = "open_by_slide" if any(word in lowered for word in ["lade", "deur", "schuif"]) else "open_by_rotate"
            steps = [
                ManipulationStep("move_hand", target, f"Beweeg de rechterhand naar {target}.", precondition="hand is vrij", effect="hand staat bij handvat"),
                ManipulationStep("grasp_object", target, f"Pak het handvat van {target}.", precondition="hand staat bij handvat", effect="handvat is vastgepakt"),
                ManipulationStep(action, target, f"Open {target} gecontroleerd.", precondition="handvat is vastgepakt", effect=f"{target} is open"),
            ]
            summary = f"{target} openen."
            after = f"{target} is geopend."
        elif "dicht" in lowered or "sluit" in lowered:
            action = "close_by_slide" if any(word in lowered for word in ["lade", "deur", "schuif"]) else "close_by_rotate"
            steps = [
                ManipulationStep("move_hand", target, f"Beweeg de rechterhand naar {target}.", precondition="hand is vrij", effect="hand staat bij handvat"),
                ManipulationStep("grasp_object", target, f"Pak het handvat van {target}.", precondition="hand staat bij handvat", effect="handvat is vastgepakt"),
                ManipulationStep(action, target, f"Sluit {target} gecontroleerd.", precondition="handvat is vastgepakt", effect=f"{target} is dicht"),
            ]
            summary = f"{target} sluiten."
            after = f"{target} is gesloten."
        elif any(word in lowered for word in ["veeg", "poets", "schoon"]):
            steps = [
                ManipulationStep("move_hand", target, f"Beweeg de rechterhand naar {target}.", precondition="schoonmaakobject is beschikbaar", effect="hand staat bij oppervlak"),
                ManipulationStep("wipe_on_plane", target, f"Veeg {target} in rustige banen schoon.", precondition="hand staat bij oppervlak", effect=f"{target} is schoongeveegd"),
            ]
            summary = f"{target} schoonvegen."
            after = f"{target} is schoongeveegd."
        else:
            steps = [
                ManipulationStep(
                    "ask_clarification",
                    "user",
                    "Vraag om een concretere manipulatieactie.",
                    "none",
                    "actie is onbekend",
                    "wachten op verduidelijking",
                )
            ]
            summary = f"Onduidelijke manipulatieopdracht: {instruction}"
            after = "onbekend"

        return ManipulationPlan(
            instruction_summary=summary,
            steps=steps,
            environment_before=environment or "onbekend",
            environment_after=after,
            question="" if steps[0].action != "ask_clarification" else "Wat moet ik precies doen met dat object?",
        )


def _guess_target(text: str) -> str:
    patterns = [
        r"\b(?:pak|grijp|neem|til)\s+(?:de|het|een)?\s*([a-z0-9 _-]{2,40})",
        r"\b(?:open|sluit|dicht)\s+(?:de|het|een)?\s*([a-z0-9 _-]{2,40})",
        r"\b(?:leg|zet|plaats)\s+.*\b(?:op|in|bij|naar)\s+(?:de|het|een)?\s*([a-z0-9 _-]{2,40})",
        r"\b(?:veeg|poets|maak schoon)\s+(?:de|het|een)?\s*([a-z0-9 _-]{2,40})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip(" .,!?:;")
    return ""


def _extract_json(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        return text[start : end + 1]
    return text
