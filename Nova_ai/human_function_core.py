from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Iterable

from .config import Settings


@dataclass(frozen=True)
class HumanFunctionPlan:
    key: str
    human_system: str
    human_function: str
    nova_core: str
    nova_module: str
    feasibility: str
    status: str
    sensor_replicas: tuple[str, ...]
    actuator_replicas: tuple[str, ...]
    data_outputs: tuple[str, ...]
    safety_notes: tuple[str, ...]


class HumanFunctionCore:
    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.functions = HUMAN_FUNCTIONS

    def status_text(self) -> str:
        total = len(self.functions)
        existing = sum(1 for item in self.functions if item.status == "existing")
        planned = sum(1 for item in self.functions if item.status == "planned")
        partial = sum(1 for item in self.functions if item.status == "partial")
        return (
            f"human_functions={total}, existing={existing}, partial={partial}, "
            f"planned={planned}, map={self.settings.human_function_map_path}"
        )

    def plan_text(self, *, limit: int | None = None) -> str:
        rows = _sorted_functions(self.functions)
        if limit is not None:
            rows = rows[:limit]

        lines = [self.status_text(), "Menselijke functies -> Nova cores/modules:"]
        for item in rows:
            lines.append(
                f"- {item.key}: {item.nova_core} / {item.nova_module} | "
                f"{item.feasibility} | status={item.status}"
            )
        return "\n".join(lines)

    def detail_text(self, key: str) -> str:
        wanted = key.strip().lower()
        for item in self.functions:
            aliases = {item.key.lower(), item.human_system.lower(), item.nova_core.lower()}
            if wanted in aliases:
                return _format_detail(item)
        return (
            "Onbekende functie. Gebruik bijvoorbeeld: vision, hearing, balance, "
            "proprioception, pain_reflex, homeostasis, power, immune, sleep, motor, manipulation."
        )

    def to_json(self) -> str:
        return json.dumps([asdict(item) for item in self.functions], ensure_ascii=False, indent=2)

    def write_map(self) -> str:
        path = self.settings.human_function_map_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")
        return f"Human-function map geschreven: {path}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip()
        lowered = command.lower()
        if lowered in {"", "status", "plan", "list", "lijst"}:
            return self.plan_text()
        if lowered == "json":
            return self.to_json()
        if lowered in {"write", "save", "opslaan"}:
            return self.write_map()
        if lowered.startswith("detail "):
            return self.detail_text(command.split(" ", 1)[1])
        return self.detail_text(command)


HUMAN_FUNCTIONS: tuple[HumanFunctionPlan, ...] = (
    HumanFunctionPlan(
        key="vision",
        human_system="nervous/special_senses",
        human_function="zien, diepte, beweging, objecten, gezichten, handen",
        nova_core="VisualCore",
        nova_module="SALT + MIRROR",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("RGB-D camera", "stereo depth", "optional thermal overlay"),
        actuator_replicas=("eye LEDs/display", "head_yaw/head_pitch attention"),
        data_outputs=("objects", "faces", "hands", "depth_map", "attention_target"),
        safety_notes=("Camera-status zichtbaar maken.", "Depth nooit als enige botsveiligheid gebruiken."),
    ),
    HumanFunctionPlan(
        key="hearing",
        human_system="nervous/special_senses",
        human_function="horen, spraak, richting van geluid, achtergrondbewustzijn",
        nova_core="AudioSensorCore + SpeechInputCore",
        nova_module="MIRROR + SALT",
        feasibility="bestaand/haalbaar",
        status="existing",
        sensor_replicas=("USB stereo mic", "later 4-mic array met DoA/AEC/VAD"),
        actuator_replicas=("VoiceCore",),
        data_outputs=("transcript", "wake_word", "audio_energy", "direction_hint"),
        safety_notes=("Raw audio niet standaard bewaren.", "Echo/feedback beperken met AEC of fysieke afstand."),
    ),
    HumanFunctionPlan(
        key="balance",
        human_system="vestibular",
        human_function="balans, orientatie, valdetectie, hoofd/torso beweging",
        nova_core="VestibularCore",
        nova_module="ANCHOR + AEGIS",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("BNO085/BNO086 IMU", "camera IMU", "torso IMU"),
        actuator_replicas=("posture mixer", "head stabilization"),
        data_outputs=("yaw", "pitch", "roll", "acceleration", "fall_risk"),
        safety_notes=("IMU drift filteren.", "Bij valrisico motoren naar safe/rest state."),
    ),
    HumanFunctionPlan(
        key="proprioception",
        human_system="somatic_nervous/musculoskeletal",
        human_function="positiegevoel van gewrichten, spieren, kabels en belasting",
        nova_core="ProprioceptionCore",
        nova_module="SOMA + AEGIS",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("magnetic encoders", "motor current", "tendon load cells"),
        actuator_replicas=("motion mixer", "virtual muscles"),
        data_outputs=("joint_position", "joint_velocity", "tendon_tension", "pose_state"),
        safety_notes=("Encoder failure detecteren.", "Software-limits plus mechanische stops verplicht."),
    ),
    HumanFunctionPlan(
        key="touch",
        human_system="integumentary/somatic",
        human_function="aanraking, druk, grip, huidfeedback",
        nova_core="TactileCore",
        nova_module="SOMA + MIRROR",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("FSR zones", "capacitive touch MPR121", "soft skin switches"),
        actuator_replicas=("face expression", "hand grip modulation"),
        data_outputs=("touch_zone", "pressure_level", "contact_duration"),
        safety_notes=("FSR is indicatief, niet nauwkeurige krachtmeting.", "Pinch zones apart beveiligen."),
    ),
    HumanFunctionPlan(
        key="proximity",
        human_system="somatic/peripersonal_space",
        human_function="nabijheidsgevoel rond lichaam en handen",
        nova_core="ProximityCore",
        nova_module="AEGIS + SALT",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("VL53L5CX/VL53L8CX multizone ToF", "short range IR"),
        actuator_replicas=("motion slowdown", "attention shift"),
        data_outputs=("near_object", "zone_distance", "collision_margin"),
        safety_notes=("ToF faalt op sommige materialen/licht.", "Gebruik redundancy bij bewegende delen."),
    ),
    HumanFunctionPlan(
        key="pain_reflex",
        human_system="nociception/protective_reflex",
        human_function="schade vermijden: knel, hitte, overcurrent, eindstop, stress",
        nova_core="ReflexCore",
        nova_module="AEGIS",
        feasibility="essentieel/haalbaar",
        status="planned",
        sensor_replicas=("INA260/INA219 current", "limit switches", "thermal cutoffs", "strain/FSR"),
        actuator_replicas=("emergency stop", "motor disable", "neutral pose"),
        data_outputs=("fault_code", "severity", "safe_state_reason"),
        safety_notes=("Moet sneller dan LLM reageren.", "Hardware zekering/noodstop blijft verplicht."),
    ),
    HumanFunctionPlan(
        key="thermoception",
        human_system="somatic/homeostasis",
        human_function="warmte/koude voelen en oververhitting vermijden",
        nova_core="ThermalCore",
        nova_module="SOMA + AEGIS",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("MLX90640 thermal array", "NTC/DS18B20 per motor/driver/battery"),
        actuator_replicas=("fan control", "power derating", "motion slowdown"),
        data_outputs=("surface_temp", "actuator_temp", "thermal_presence", "overheat_risk"),
        safety_notes=("Thermal array niet gebruiken voor identificatie.", "Overheat moet hardware cut-off kunnen triggeren."),
    ),
    HumanFunctionPlan(
        key="chemical",
        human_system="olfaction/gustation",
        human_function="geur/smaak analoog: luchtkwaliteit, VOC proxy, vocht, druk",
        nova_core="AirChemCore",
        nova_module="SOMA + SALT",
        feasibility="gedeeltelijk haalbaar",
        status="planned",
        sensor_replicas=("BME688", "BME280", "CO2 sensor optioneel"),
        actuator_replicas=("fan/ventilation hint",),
        data_outputs=("temperature", "humidity", "pressure", "voc_index", "air_quality_hint"),
        safety_notes=("Geen echte neus/smaak.", "Niet gebruiken als gecertificeerde brand/CO detector."),
    ),
    HumanFunctionPlan(
        key="interoception",
        human_system="autonomic/interoceptive",
        human_function="interne toestand voelen: energie, hitte, belasting, foutdruk",
        nova_core="InteroceptionCore",
        nova_module="ANCHOR + SOMA",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("battery telemetry", "current sensors", "thermal sensors", "driver fault pins"),
        actuator_replicas=("rest mode", "cooldown", "charging request"),
        data_outputs=("energy_state", "load_state", "stress_state", "maintenance_need"),
        safety_notes=("Interne signalen mogen gedrag sturen maar niet worden voorgesteld als biologisch gevoel."),
    ),
    HumanFunctionPlan(
        key="motor",
        human_system="muscular/skeletal",
        human_function="houding, lopen/rollen, nek, spine, expressieve beweging",
        nova_core="RobotCore + MotionMixerCore",
        nova_module="SURGE + AEGIS",
        feasibility="gedeeltelijk bestaand",
        status="partial",
        sensor_replicas=("encoders", "IMU", "current sensing"),
        actuator_replicas=("motors", "servos", "tendons", "springs/elastics"),
        data_outputs=("motor_frame", "pose_target", "motion_state"),
        safety_notes=("High-level gedrag nooit direct naar raw pins.", "Gebruik virtual muscles -> mixer -> driver."),
    ),
    HumanFunctionPlan(
        key="manipulation",
        human_system="hands/motor_planning",
        human_function="pakken, loslaten, objecten verplaatsen, toolgebruik",
        nova_core="ManipulationCore",
        nova_module="FORGE + SURGE",
        feasibility="gedeeltelijk bestaand",
        status="partial",
        sensor_replicas=("vision", "tactile", "grip current", "joint encoders"),
        actuator_replicas=("hand servos", "arm joints", "wrist"),
        data_outputs=("safe_plan", "grasp_state", "object_state"),
        safety_notes=("Planning blijft apart van uitvoering.", "Grip force limit en emergency release verplicht."),
    ),
    HumanFunctionPlan(
        key="speech_language",
        human_system="nervous/respiratory/oral_motor",
        human_function="taal begrijpen, praten, beurtwisseling, stem",
        nova_core="SpeechInputCore + VoiceCore + Brain",
        nova_module="MIRROR + LILT",
        feasibility="bestaand",
        status="existing",
        sensor_replicas=("microphone", "text input"),
        actuator_replicas=("Piper voice", "jaw/lip expression later"),
        data_outputs=("transcript", "intent", "spoken_answer"),
        safety_notes=("Voice-only mag geen debugtekst uitspreken.", "Wake-word houdt API/model calls beperkt."),
    ),
    HumanFunctionPlan(
        key="cognition",
        human_system="central_nervous",
        human_function="redeneren, plannen, aandacht, keuze, zelfcorrectie",
        nova_core="NovaBrain + ThoughtCore + ModuleCore",
        nova_module="ANCHOR + SALT + SURGE",
        feasibility="bestaand/groeiend",
        status="existing",
        sensor_replicas=("project context", "memory", "subconscious observations"),
        actuator_replicas=("system actions", "speech", "robot intents"),
        data_outputs=("answer", "plan", "module_state", "thought_summary"),
        safety_notes=("LLM is geen hard realtime safety layer.", "Project-write alleen via SystemCore en root policies."),
    ),
    HumanFunctionPlan(
        key="memory_learning",
        human_system="central_nervous",
        human_function="herinneren, voorkeuren leren, ervaring samenvatten",
        nova_core="MemoryStore + SubconsciousCore + ThoughtCore",
        nova_module="ANCHOR + AFTERGLOW",
        feasibility="bestaand",
        status="existing",
        sensor_replicas=("chat turns", "wake speech", "subconscious observations"),
        actuator_replicas=("context injection", "sidecar learning export later"),
        data_outputs=("messages", "memories", "thoughts", "learning_candidates"),
        safety_notes=("Privacy controls nodig voor wissen/pauzeren.", "Raw secrets nooit opslaan als geheugen."),
    ),
    HumanFunctionPlan(
        key="sleep_maintenance",
        human_system="nervous/homeostasis",
        human_function="rust, consolidatie, onderhoud, herstel, lage-energie mode",
        nova_core="SleepMaintenanceCore",
        nova_module="ANCHOR + AFTERGLOW",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("idle timers", "battery", "temperature", "error logs"),
        actuator_replicas=("sleep mode", "fan profile", "backup/export", "memory compaction"),
        data_outputs=("maintenance_report", "memory_summary", "cooldown_state"),
        safety_notes=("Onderhoud mag geen motoren bewegen zonder explicit safe state.",),
    ),
    HumanFunctionPlan(
        key="homeostasis",
        human_system="endocrine/autonomic",
        human_function="interne balans bewaren: warmte, energie, load, ritme",
        nova_core="HomeostasisCore",
        nova_module="ANCHOR + AEGIS + SOMA",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("battery", "thermal", "current", "runtime load", "humidity"),
        actuator_replicas=("power derating", "cooling", "rest mode", "charge request"),
        data_outputs=("homeostasis_score", "risk_flags", "recommended_mode"),
        safety_notes=("Homeostase is control-loop, niet taalmodel.", "Limits lokaal afdwingen."),
    ),
    HumanFunctionPlan(
        key="drive_value",
        human_system="limbic/autonomic/executive",
        human_function="motivatie-achtige druk uit sensoriek, geheugen, homeostase, waarde en coherentie",
        nova_core="DriveValueCore",
        nova_module="ANCHOR + SALT + LILT + AEGIS + SOMA",
        feasibility="softwarematig haalbaar",
        status="existing",
        sensor_replicas=("sensorium feature packet", "memory context", "body/homeostasis state", "awareness focus"),
        actuator_replicas=("geen directe actuator", "alleen pressure-context naar cognition/provider"),
        data_outputs=("drive_pressures", "initiative_pressure", "arousal_bias", "inhibition_bias"),
        safety_notes=(
            "Geen voorgeschreven doelen of acties.",
            "DriveValueCore kiest geen motor/file-acties; hardware en writes blijven policy-gated.",
        ),
    ),
    HumanFunctionPlan(
        key="power_metabolism",
        human_system="digestive/metabolic",
        human_function="energie opnemen, verdelen en verbruiken",
        nova_core="PowerMetabolismCore",
        nova_module="SALT + AEGIS",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("battery BMS", "INA260 rails", "charger telemetry"),
        actuator_replicas=("charging dock", "load shedding", "power rail enable"),
        data_outputs=("battery_soc", "rail_current", "runtime_estimate", "charge_state"),
        safety_notes=("BMS, zekeringen en juiste buck converters verplicht.", "20V USB-C PD nooit direct op 6-12V servo's."),
    ),
    HumanFunctionPlan(
        key="respiration_cooling",
        human_system="respiratory",
        human_function="luchtstroom/koeling; geen biologische ademhaling",
        nova_core="CoolingBreathCore",
        nova_module="SOMA + AEGIS",
        feasibility="gedeeltelijk haalbaar",
        status="planned",
        sensor_replicas=("temperature", "humidity", "fan tach", "airflow optional"),
        actuator_replicas=("fans", "vents", "breathing-style idle motion optional"),
        data_outputs=("cooling_need", "fan_state", "thermal_comfort"),
        safety_notes=("Adem-animatie mag motoren niet onnodig belasten.", "Koeling moet ook zonder LLM werken."),
    ),
    HumanFunctionPlan(
        key="circulation",
        human_system="cardiovascular",
        human_function="energie/signaal distributie en heartbeat analoog",
        nova_core="PowerCirculationCore",
        nova_module="ANCHOR",
        feasibility="haalbaar als robot-analoog",
        status="planned",
        sensor_replicas=("rail voltage/current", "heartbeat watchdog", "bus health"),
        actuator_replicas=("power distribution switches", "status LEDs", "watchdog reset"),
        data_outputs=("rail_health", "bus_status", "heartbeat"),
        safety_notes=("Common ground en stroomlimieten documenteren.", "Heartbeat failure moet safe state triggeren."),
    ),
    HumanFunctionPlan(
        key="excretion_waste",
        human_system="urinary/digestive_waste",
        human_function="afval/rommel kwijt: warmte, logs, cache, stof, water",
        nova_core="WasteMaintenanceCore",
        nova_module="AEGIS + AFTERGLOW",
        feasibility="robot-analoog haalbaar",
        status="planned",
        sensor_replicas=("disk usage", "log size", "humidity/leak sensor", "filter status"),
        actuator_replicas=("log rotation", "cache cleanup", "drain/fan/filter reminder"),
        data_outputs=("cleanup_needed", "storage_pressure", "leak_risk"),
        safety_notes=("Nooit user data wissen zonder beleid.", "Lekdetectie op batterij/elektronica is safety-critical."),
    ),
    HumanFunctionPlan(
        key="immune_security",
        human_system="immune/lymphatic",
        human_function="beschermen tegen fouten, malware, verkeerde commands, beschadiging",
        nova_core="AegisSecurityCore",
        nova_module="AEGIS + VEIL",
        feasibility="haalbaar",
        status="planned",
        sensor_replicas=("permission checks", "audit logs", "anomaly detection", "driver faults"),
        actuator_replicas=("block action", "quarantine file", "safe mode", "ask confirmation"),
        data_outputs=("security_event", "blocked_action", "audit_entry"),
        safety_notes=("Secrets nooit tonen of loggen.", "Destructieve file/hardware acties apart bevestigen."),
    ),
    HumanFunctionPlan(
        key="endocrine_affect",
        human_system="endocrine/autonomic",
        human_function="langzame modulatie van energie, stress, nabijheid, aandacht",
        nova_core="AffectRegulationCore",
        nova_module="LILT + CARE + AEGIS",
        feasibility="softwarematig haalbaar",
        status="partial",
        sensor_replicas=("conversation tone", "module state", "homeostasis state"),
        actuator_replicas=("tone modulation", "initiative level", "rest/approach bias"),
        data_outputs=("affect_state", "stress_load", "approach_bias"),
        safety_notes=("Geen claim dat dit biologische hormonen zijn.", "Guard stijgt alleen bij echte risico's."),
    ),
    HumanFunctionPlan(
        key="skin_barrier",
        human_system="integumentary",
        human_function="bescherming, isolatie, contactoppervlak, identiteit/look",
        nova_core="SkinShellCore",
        nova_module="SOMA + VEIL",
        feasibility="mechanisch haalbaar",
        status="planned",
        sensor_replicas=("touch grid", "temperature", "humidity/leak", "strain"),
        actuator_replicas=("soft shell", "face covering", "haptic feedback optional"),
        data_outputs=("contact_map", "shell_health", "leak_warning"),
        safety_notes=("Materiaal moet brandveilig en huidveilig zijn.", "Kabels beschermen tegen trek/knel."),
    ),
    HumanFunctionPlan(
        key="reproduction_continuity",
        human_system="reproductive/growth",
        human_function="geen biologische replica; wel backup, versie, herstel en core-continuity",
        nova_core="ContinuityBackupCore",
        nova_module="ANCHOR + FORGE",
        feasibility="alleen software-analoog",
        status="planned",
        sensor_replicas=("version history", "memory export", "config snapshots"),
        actuator_replicas=("backup", "restore", "migration", "sidecar dataset export"),
        data_outputs=("backup_manifest", "restore_point", "sidecar_dataset"),
        safety_notes=("Backups versleutelen als er persoonlijke data in zit.", "Geen automatische publicatie of upload."),
    ),
)


def build_human_function_core(settings: Settings) -> HumanFunctionCore:
    return HumanFunctionCore(settings=settings)


def feasible_function_keys(functions: Iterable[HumanFunctionPlan]) -> list[str]:
    blocked = {"niet haalbaar"}
    return [item.key for item in functions if item.feasibility.lower() not in blocked]


def _sorted_functions(functions: tuple[HumanFunctionPlan, ...]) -> list[HumanFunctionPlan]:
    status_order = {"existing": 0, "partial": 1, "planned": 2}
    return [
        item
        for _index, item in sorted(
            enumerate(functions),
            key=lambda pair: (status_order.get(pair[1].status, 9), pair[0]),
        )
    ]


def _format_detail(item: HumanFunctionPlan) -> str:
    return "\n".join(
        [
            item.key,
            f"human_system: {item.human_system}",
            f"human_function: {item.human_function}",
            f"nova_core: {item.nova_core}",
            f"nova_module: {item.nova_module}",
            f"feasibility: {item.feasibility}",
            f"status: {item.status}",
            "sensor_replicas:",
            *[f"- {value}" for value in item.sensor_replicas],
            "actuator_replicas:",
            *[f"- {value}" for value in item.actuator_replicas],
            "data_outputs:",
            *[f"- {value}" for value in item.data_outputs],
            "safety:",
            *[f"- {value}" for value in item.safety_notes],
        ]
    )
