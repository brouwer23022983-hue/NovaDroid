from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Iterable

from .config import Settings


@dataclass(frozen=True)
class SensorReplica:
    sense: str
    human_analog: str
    machine_role: str
    preferred_part: str
    interface: str
    placement: str
    priority: int
    driver_status: str
    safety_notes: tuple[str, ...] = ()


class HumanSensorCore:
    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.replicas = SENSOR_REPLICAS

    def status_text(self) -> str:
        mapped = len(self.replicas)
        ready = sum(1 for item in self.replicas if item.driver_status == "existing")
        planned = mapped - ready
        return (
            f"human_sensors={mapped}, bestaande_drivers={ready}, planned={planned}, "
            f"sensor_map={self.settings.sensor_map_path}"
        )

    def plan_text(self, *, limit: int | None = None) -> str:
        rows = _sorted_by_priority(self.replicas)
        if limit is not None:
            rows = rows[:limit]

        lines = [self.status_text(), "Menselijke zintuigen -> machine replicas:"]
        for item in rows:
            lines.append(
                f"- P{item.priority} {item.sense}: {item.preferred_part} | "
                f"{item.interface} | {item.placement} | driver={item.driver_status}"
            )
        return "\n".join(lines)

    def detail_text(self, sense: str) -> str:
        wanted = sense.strip().lower()
        for item in self.replicas:
            if wanted in {item.sense.lower(), item.human_analog.lower()}:
                notes = "\n".join(f"- {note}" for note in item.safety_notes) or "- geen extra notitie"
                return (
                    f"{item.sense}\n"
                    f"human_analog: {item.human_analog}\n"
                    f"machine_role: {item.machine_role}\n"
                    f"preferred_part: {item.preferred_part}\n"
                    f"interface: {item.interface}\n"
                    f"placement: {item.placement}\n"
                    f"priority: P{item.priority}\n"
                    f"driver_status: {item.driver_status}\n"
                    f"safety:\n{notes}"
                )
        return "Onbekend zintuig. Gebruik: vision, hearing, vestibular, touch, proximity, thermal, air, proprioception, pain."

    def to_json(self) -> str:
        return json.dumps([asdict(item) for item in self.replicas], ensure_ascii=False, indent=2)

    def write_map(self) -> str:
        path = self.settings.sensor_map_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")
        return f"Sensor-map geschreven: {path}"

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


SENSOR_REPLICAS: tuple[SensorReplica, ...] = (
    SensorReplica(
        sense="hearing",
        human_analog="oren",
        machine_role="spraak, richting van geluid, wake-word, achtergrondlaag",
        preferred_part="bestaande USB stereo clip-on mic; later ReSpeaker/XVF mic array",
        interface="USB audio",
        placement="links/rechts in hoofd of schouders, mechanisch ontkoppeld van speakers",
        priority=1,
        driver_status="existing",
        safety_notes=(
            "Gebruik echo-canceling of speaker/mic afstand om feedback te beperken.",
            "Bewaar raw audio niet standaard; transcribeer kort en lokaal.",
        ),
    ),
    SensorReplica(
        sense="vision",
        human_analog="ogen",
        machine_role="RGB beeld, stereo depth, objecten, gezichten, handen en navigatie",
        preferred_part="Luxonis OAK-D Lite of Intel RealSense D455 klasse RGB-D camera",
        interface="USB 3",
        placement="voorhoofd/ogenlijn, trillingsarm, vaste kalibratie t.o.v. nek",
        priority=1,
        driver_status="planned",
        safety_notes=(
            "Gebruik privacy-led en expliciete camera-status.",
            "Voor bewegende robot: depth nooit als enige veiligheidssensor gebruiken.",
        ),
    ),
    SensorReplica(
        sense="vestibular",
        human_analog="evenwichtsorgaan",
        machine_role="hoofd/body orientatie, vallen, versnelling, yaw/pitch/roll",
        preferred_part="BNO085/BNO086 9-DoF IMU of OAK-D Lite ingebouwde IMU waar aanwezig",
        interface="I2C/SPI/USB via camera",
        placement="een IMU in hoofd, een in torso, later per spine-zone",
        priority=1,
        driver_status="planned",
        safety_notes=(
            "IMU drift altijd filteren; niet als absolute positie behandelen.",
            "Gebruik mechanische stops naast software-limits.",
        ),
    ),
    SensorReplica(
        sense="touch",
        human_analog="huid/druk",
        machine_role="aanraking, gripdruk, botsing, zachte huidfeedback",
        preferred_part="Interlink FSR 400/FSR strip + MPR121 capacitive touch zones",
        interface="ADC + I2C",
        placement="wangen, kaak, handen, onderarmen, borst, rugzones",
        priority=2,
        driver_status="planned",
        safety_notes=(
            "FSR is indicatief, niet precies gekalibreerde krachtmeting.",
            "Plaats force-sensors niet als enige pinch/beknelling detectie.",
        ),
    ),
    SensorReplica(
        sense="proximity",
        human_analog="nabijheidsgevoel rond huid",
        machine_role="dichtbij objecten, hand in buurt, obstakelvlak, personal space",
        preferred_part="ST VL53L5CX/VL53L8CX 8x8 multi-zone ToF",
        interface="I2C",
        placement="borst, schouders, handen, zijkant hoofd",
        priority=2,
        driver_status="planned",
        safety_notes=(
            "ToF kan moeite hebben met glas, zwart materiaal en zonlicht.",
            "Gebruik meerdere zones voor redundancy bij bewegende delen.",
        ),
    ),
    SensorReplica(
        sense="thermal",
        human_analog="warmtegevoel",
        machine_role="menselijke warmte/presence, actuator-temperatuur, comfortgrens",
        preferred_part="MLX90640 32x24 thermal array + losse NTC/DS18B20 op motoren",
        interface="I2C/1-Wire/ADC",
        placement="gezichtsrichting voor presence, NTC direct op actuator/motor driver",
        priority=2,
        driver_status="planned",
        safety_notes=(
            "Thermal array is laag-resolutie; niet gebruiken als identificatie.",
            "Actuator-temperatuur moet hardware cut-off kunnen triggeren.",
        ),
    ),
    SensorReplica(
        sense="air",
        human_analog="geur/adem/omgeving",
        machine_role="VOC proxy, luchtkwaliteit, vocht, druk, temperatuur",
        preferred_part="Bosch BME688",
        interface="I2C/SPI",
        placement="torso of hoofd met luchtstroom, weg van warme elektronica",
        priority=3,
        driver_status="planned",
        safety_notes=(
            "Dit is geen echte neus en geen betrouwbare losse gas-identificatie zonder training.",
            "Gebruik niet als CO/brandveiligheidssensor; daarvoor gecertificeerde detectoren nodig.",
        ),
    ),
    SensorReplica(
        sense="proprioception",
        human_analog="spier/joint positiegevoel",
        machine_role="joint positie, snelheid, tendon load, motor feedback",
        preferred_part="magnetische encoders + actuator current sensing + tendon tension cells",
        interface="I2C/SPI/CAN/ADC",
        placement="nek/spine zones, kaak, schouders, motor/tendon routing",
        priority=1,
        driver_status="planned",
        safety_notes=(
            "Elke actuator krijgt software-limit, stroomlimit en mechanische stop.",
            "Encoder failure moet naar neutral/rest state vallen.",
        ),
    ),
    SensorReplica(
        sense="pain",
        human_analog="pijn/reflex",
        machine_role="overcurrent, knel, te heet, eindstop, mechanische stress",
        preferred_part="INA219/INA260 current sensing, limit switches, thermal cutoffs, strain/FSR",
        interface="I2C/GPIO/ADC",
        placement="per motorrail, per joint stop, batterijpad, high-load zones",
        priority=1,
        driver_status="planned",
        safety_notes=(
            "Deze laag moet lokaal en sneller dan de LLM reageren.",
            "Gebruik zekeringen, noodstop, common ground en juiste spanningsregelaars.",
        ),
    ),
)


def build_human_sensor_core(settings: Settings) -> HumanSensorCore:
    return HumanSensorCore(settings=settings)


def senses_by_priority(replicas: Iterable[SensorReplica]) -> list[str]:
    return [item.sense for item in _sorted_by_priority(tuple(replicas))]


def _sorted_by_priority(replicas: tuple[SensorReplica, ...]) -> list[SensorReplica]:
    return [
        item
        for _index, item in sorted(
            enumerate(replicas),
            key=lambda pair: (pair[1].priority, pair[0]),
        )
    ]
