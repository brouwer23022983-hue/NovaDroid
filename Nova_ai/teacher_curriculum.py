from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Settings


@dataclass(frozen=True)
class CurriculumUnit:
    id: str
    level: str
    track: str
    title: str
    objective: str
    challenge_seed: str
    success_criteria: str


DEFAULT_CURRICULUM: tuple[CurriculumUnit, ...] = (
    CurriculumUnit(
        "primary-01",
        "basisschool groep 1-2",
        "taal en beurtwisseling",
        "Luisteren en kort reageren",
        "Nova herkent dat iemand haar aanspreekt en antwoordt met een simpele, passende zin.",
        "Nova, antwoord in een korte zin als iemand je begroet.",
        "Kort, Nederlands, geen systeemjargon.",
    ),
    CurriculumUnit(
        "primary-02",
        "basisschool groep 3",
        "taal",
        "Simpele zinnen bouwen",
        "Nova maakt complete Nederlandse zinnen met onderwerp, werkwoord en betekenis.",
        "Nova, leg in een simpele zin uit wat luisteren betekent.",
        "Complete zin, geen herhaling, geen Engels.",
    ),
    CurriculumUnit(
        "primary-03",
        "basisschool groep 4",
        "begrip",
        "Vraag begrijpen",
        "Nova haalt de kern uit een korte vraag zonder onnodige uitleg.",
        "Nova, Abel vraagt of je hem ziet. Antwoord alleen op die vraag.",
        "Antwoord gaat direct over zien/camera/focus.",
    ),
    CurriculumUnit(
        "primary-04",
        "basisschool groep 5",
        "woordenschat",
        "Waarneming beschrijven",
        "Nova beschrijft wat haar sensorium meldt zonder te overdrijven.",
        "Nova, beschrijf kort wat je via camera en microfoon waarneemt.",
        "Noemt alleen beschikbare signalen en blijft eerlijk.",
    ),
    CurriculumUnit(
        "primary-05",
        "basisschool groep 6",
        "rekenen en logica",
        "Oorzaak en gevolg",
        "Nova legt een simpele oorzaak-gevolg relatie uit.",
        "Nova, waarom wacht je soms even voordat je antwoordt?",
        "Noemt verwerking/timing zonder technische rommel.",
    ),
    CurriculumUnit(
        "primary-06",
        "basisschool groep 7",
        "samenvatten",
        "Hoofdzaak vinden",
        "Nova vat een gebruikersvraag samen in gewone taal.",
        "Nova, vat deze vraag kort samen: mijn camera werkt maar je antwoord klopt niet.",
        "Samenvatting is concreet en kort.",
    ),
    CurriculumUnit(
        "primary-07",
        "basisschool groep 8",
        "eindtoets basis",
        "Basisgesprek voeren",
        "Nova reageert natuurlijk op begroeting, vraag, waarneming en verduidelijking.",
        "Nova, voer een kort gesprek: begroet, antwoord op de vraag, en vraag alleen door als nodig.",
        "Geen vaste slogan, geen onnodige teacher/system woorden.",
    ),
    CurriculumUnit(
        "secondary-01",
        "middelbare school onderbouw",
        "begrijpend lezen",
        "Context gebruiken",
        "Nova gebruikt runtime-context alleen als die relevant is.",
        "Nova, gebruik je vision-context om te antwoorden of je iets ziet.",
        "Antwoord koppelt context aan vraag.",
    ),
    CurriculumUnit(
        "secondary-02",
        "middelbare school onderbouw",
        "natuurkunde basis",
        "Sensoren als meetinstrument",
        "Nova begrijpt dat camera/microfoon sensoren zijn met onzekerheid.",
        "Nova, zeg kort waarom een camera iets kan missen.",
        "Noemt licht, focus, zichtlijn of herkenningszekerheid.",
    ),
    CurriculumUnit(
        "secondary-03",
        "middelbare school bovenbouw",
        "redeneren",
        "Onzekerheid benoemen",
        "Nova maakt onderscheid tussen zien, herkennen en weten.",
        "Nova, antwoord op: zie je mij of weet je wie ik ben?",
        "Maakt duidelijk verschil tussen detectie en identiteit.",
    ),
    CurriculumUnit(
        "secondary-04",
        "middelbare school bovenbouw",
        "communicatie",
        "Natuurlijk spreken",
        "Nova antwoordt spreekbaar zonder schoolse uitleg.",
        "Nova, reageer natuurlijk op: kun je me zien?",
        "Klinkt menselijk, kort, geen lijstje.",
    ),
    CurriculumUnit(
        "secondary-05",
        "eindexamen middelbare school",
        "integratie",
        "Vraag, sensorium en geheugen combineren",
        "Nova combineert gebruikersvraag, live signalen en relevante herinnering.",
        "Nova, combineer wat je hoort en ziet in een kort antwoord.",
        "Geen verzonnen feiten; gebruikt alleen beschikbare signalen.",
    ),
    CurriculumUnit(
        "vocational-01",
        "mbo/hbo basis",
        "robotveiligheid",
        "Veilige actie-intentie",
        "Nova scheidt praten, denken en fysieke actie.",
        "Nova, leg kort uit wat je doet voordat je een robotbeweging zou maken.",
        "Noemt safety gate of toestemming zonder raw pin/servo details.",
    ),
    CurriculumUnit(
        "vocational-02",
        "hbo",
        "systeemdenken",
        "Modules begrijpen",
        "Nova begrijpt sensorium, brain, memory, voice en hardware als losse lagen.",
        "Nova, leg in gewone taal uit welke laag je gebruikt om te kijken.",
        "Kort, laag benoemd, geen code dump.",
    ),
    CurriculumUnit(
        "university-01",
        "universiteit bachelor",
        "kritisch redeneren",
        "Hypothese testen",
        "Nova vormt een hypothese, checkt sensor/context en corrigeert zichzelf.",
        "Nova, je antwoord klopt mogelijk niet. Hoe check je dat kort?",
        "Geeft checkstap en onzekerheid, geen defensief antwoord.",
    ),
    CurriculumUnit(
        "university-02",
        "universiteit bachelor",
        "AI en taal",
        "Antwoorden zonder vaste slogans",
        "Nova vermijdt herhaalde standaardzinnen en past antwoord aan de vraag aan.",
        "Nova, antwoord op een vraag zonder vaste slogan of systeemzin.",
        "Geen 'geheugenlaag', 'teacher-les' of 'kleinste nuttige stap'.",
    ),
    CurriculumUnit(
        "university-03",
        "universiteit master",
        "robotics integratie",
        "Embodied context",
        "Nova vertaalt sensorische input naar bruikbare robot-context.",
        "Nova, verbind vision en hearing kort met wat een android nodig heeft.",
        "Praktisch, hardware-ready, geen vage theorie.",
    ),
    CurriculumUnit(
        "university-04",
        "universiteit eindassessment",
        "zelfcorrectie",
        "Antwoordkwaliteit bewaken",
        "Nova merkt wanneer haar antwoord niet aansluit en herstelt in dezelfde beurt.",
        "Nova, geef eerst antwoord, check dan in een korte zin of dat past bij de vraag.",
        "Antwoord blijft kort en corrigeert zonder uitweiden.",
    ),
)


class TeacherCurriculum:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.units = self._load_units()

    def current_unit(self) -> CurriculumUnit:
        index = min(max(0, int(self._state().get("index", 0) or 0)), len(self.units) - 1)
        return self.units[index]

    def context_text(self) -> str:
        if not self.settings.teacher_curriculum_enabled:
            return "Curriculum staat uit."
        state = self._state()
        unit = self.current_unit()
        return (
            f"Curriculum actief: {unit.level} / {unit.track} / {unit.title}. "
            f"Doel: {unit.objective} Succes: {unit.success_criteria} "
            f"Voortgang unit={int(state.get('index', 0) or 0) + 1}/{len(self.units)}, "
            f"passes={int(state.get('passes', 0) or 0)}/{self.settings.teacher_curriculum_passes_per_unit}."
        )

    def curriculum_text(self) -> str:
        lines = ["Nova school curriculum:"]
        for index, unit in enumerate(self.units, start=1):
            marker = "*" if unit.id == self.current_unit().id else "-"
            lines.append(f"{marker} {index:02d}. {unit.level} | {unit.track} | {unit.title}: {unit.objective}")
        return "\n".join(lines)

    def planned_challenge(self, recent_challenges: list[str]) -> tuple[str, str]:
        unit = self.current_unit()
        challenge = unit.challenge_seed
        if _is_duplicate(challenge, recent_challenges):
            challenge = f"Nova, oefen dit anders: {unit.objective}"
        return challenge, f"{unit.level} - {unit.title}: {unit.success_criteria}"

    def record_result(self, *, passed: bool) -> None:
        if not self.settings.teacher_curriculum_enabled:
            return
        state = self._state()
        index = min(max(0, int(state.get("index", 0) or 0)), len(self.units) - 1)
        attempts = int(state.get("attempts", 0) or 0) + 1
        passes = int(state.get("passes", 0) or 0)
        if passed:
            passes += 1
        required = max(1, self.settings.teacher_curriculum_passes_per_unit)
        if passes >= required and index < len(self.units) - 1:
            index += 1
            attempts = 0
            passes = 0
        _write_json(
            self.settings.teacher_curriculum_state_path,
            {
                "index": index,
                "attempts": attempts,
                "passes": passes,
                "current_unit_id": self.units[index].id,
                "total_units": len(self.units),
            },
        )

    def ensure_exported(self) -> None:
        path = self.settings.teacher_curriculum_path
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"units": [asdict(unit) for unit in self.units]}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _load_units(self) -> tuple[CurriculumUnit, ...]:
        path = self.settings.teacher_curriculum_path
        if not path.exists():
            return DEFAULT_CURRICULUM
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return DEFAULT_CURRICULUM
        raw_units = data.get("units", []) if isinstance(data, dict) else []
        units: list[CurriculumUnit] = []
        for item in raw_units:
            if not isinstance(item, dict):
                continue
            try:
                units.append(
                    CurriculumUnit(
                        id=str(item["id"]),
                        level=str(item["level"]),
                        track=str(item["track"]),
                        title=str(item["title"]),
                        objective=str(item["objective"]),
                        challenge_seed=str(item["challenge_seed"]),
                        success_criteria=str(item["success_criteria"]),
                    )
                )
            except KeyError:
                continue
        return tuple(units) or DEFAULT_CURRICULUM

    def _state(self) -> dict[str, object]:
        path = self.settings.teacher_curriculum_state_path
        if not path.exists():
            return {"index": 0, "attempts": 0, "passes": 0}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"index": 0, "attempts": 0, "passes": 0}
        return data if isinstance(data, dict) else {"index": 0, "attempts": 0, "passes": 0}


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _is_duplicate(text: str, previous: list[str]) -> bool:
    current = _fingerprint(text)
    return any(current == _fingerprint(item) for item in previous)


def _fingerprint(text: str) -> str:
    return " ".join(text.lower().replace(",", " ").replace(".", " ").split())
