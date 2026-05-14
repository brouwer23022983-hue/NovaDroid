from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .config import Settings


@dataclass(frozen=True)
class MotorFrame:
    left_percent: int
    right_percent: int
    label: str


@dataclass(frozen=True)
class RobotState:
    armed: bool = False
    mode: str = "idle"
    left_motor: int = 0
    right_motor: int = 0
    last_action: str = "boot"
    driver: str = "simulated"
    updated_at: str = ""


@dataclass(frozen=True)
class SafetyLimits:
    motion_enabled: bool = False
    max_speed_percent: int = 40


@dataclass(frozen=True)
class RobotCommandResult:
    ok: bool
    message: str
    state: RobotState


class MotorDriver(Protocol):
    name: str

    def apply(self, frame: MotorFrame) -> None:
        ...


class SimulatedMotorDriver:
    name = "simulated"

    def __init__(self) -> None:
        self.frames: list[MotorFrame] = []

    def apply(self, frame: MotorFrame) -> None:
        self.frames.append(frame)


class RobotCore:
    def __init__(
        self,
        *,
        state_path: str | Path,
        driver: MotorDriver,
        safety: SafetyLimits,
    ) -> None:
        self.state_path = Path(state_path)
        self.driver = driver
        self.safety = safety
        self.state = self._load_state()

    def status_text(self) -> str:
        armed = "armed" if self.state.armed else "safe"
        return (
            f"driver={self.driver.name}, state={armed}, mode={self.state.mode}, "
            f"left={self.state.left_motor}%, right={self.state.right_motor}%, "
            f"max_speed={self.safety.max_speed_percent}%"
        )

    def handle_console_command(self, text: str) -> RobotCommandResult:
        tokens = text.lower().strip().split()
        if not tokens or tokens[0] == "status":
            return self._result(True, self.status_text(), self.state)

        action = tokens[0]
        if action == "arm":
            return self.arm()
        if action == "disarm":
            return self.disarm()
        if action == "stop":
            return self.stop("handmatige stop")

        speed = self._parse_speed(tokens[1:] if len(tokens) > 1 else [])
        if action in {"forward", "vooruit"}:
            return self.drive("forward", speed, speed)
        if action in {"back", "backward", "achteruit"}:
            return self.drive("backward", -speed, -speed)
        if action in {"left", "links"}:
            return self.drive("left", -speed, speed)
        if action in {"right", "rechts"}:
            return self.drive("right", speed, -speed)

        return self._result(
            False,
            "Onbekend robotcommando. Gebruik: status, arm, disarm, stop, forward, back, left, right.",
            self.state,
        )

    def arm(self) -> RobotCommandResult:
        if not self.safety.motion_enabled:
            return self._result(
                False,
                "Motorbeweging is uitgeschakeld. Zet NOVA_ROBOT_MOTION_ENABLED=true voor echte hardware.",
                self.state,
            )

        self.state = self._new_state(armed=True, mode="armed", last_action="arm")
        self._save_state()
        return self._result(True, "Robot-core is armed. Motorcommando's zijn nu toegestaan.", self.state)

    def disarm(self) -> RobotCommandResult:
        error = self._apply_driver(MotorFrame(0, 0, "disarm"))
        self.state = self._new_state(
            armed=False,
            mode="driver_error" if error else "safe",
            left_motor=0,
            right_motor=0,
            last_action="disarm_failed" if error else "disarm",
        )
        self._save_state()
        if error:
            return self._result(
                False,
                f"Driverfout bij disarm; software staat safe, maar controleer de hardware: {error}",
                self.state,
            )
        return self._result(True, "Robot-core is safe. Motoren staan op 0%.", self.state)

    def stop(self, reason: str = "stop") -> RobotCommandResult:
        error = self._apply_driver(MotorFrame(0, 0, "stop"))
        self.state = self._new_state(
            armed=False if error else None,
            mode="driver_error" if error else "stopped",
            left_motor=0,
            right_motor=0,
            last_action=f"{reason}_failed" if error else reason,
        )
        self._save_state()
        if error:
            return self._result(
                False,
                f"Driverfout bij stop; software-output staat op 0%, controleer de hardware: {error}",
                self.state,
            )
        return self._result(True, "Stop uitgevoerd. Motoren staan op 0%.", self.state)

    def drive(self, label: str, left_percent: int, right_percent: int) -> RobotCommandResult:
        if not self.state.armed:
            return self._result(False, "Robot-core staat safe. Gebruik eerst /robot arm.", self.state)

        left = self._clamp_speed(left_percent)
        right = self._clamp_speed(right_percent)
        frame = MotorFrame(left, right, label)
        error = self._apply_driver(frame)
        if error:
            self.state = self._new_state(
                armed=False,
                mode="driver_error",
                left_motor=0,
                right_motor=0,
                last_action=f"{label}_failed",
            )
            self._save_state()
            return self._result(
                False,
                f"Driverfout bij motorcommando; software is terug naar safe: {error}",
                self.state,
            )
        self.state = self._new_state(
            mode=label,
            left_motor=left,
            right_motor=right,
            last_action=label,
        )
        self._save_state()
        return self._result(True, f"Motorframe toegepast: left={left}%, right={right}%.", self.state)

    def _parse_speed(self, tokens: list[str]) -> int:
        if not tokens:
            return min(20, self.safety.max_speed_percent)
        try:
            requested = int(tokens[0])
        except ValueError:
            requested = 20
        return abs(self._clamp_speed(requested))

    def _clamp_speed(self, value: int) -> int:
        limit = max(0, min(100, self.safety.max_speed_percent))
        return max(-limit, min(limit, value))

    def _load_state(self) -> RobotState:
        if not self.state_path.exists():
            return self._new_state()

        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            left_motor = self._clamp_speed(int(data.get("left_motor", 0)))
            right_motor = self._clamp_speed(int(data.get("right_motor", 0)))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return self._new_state()

        return RobotState(
            armed=bool(data.get("armed", False)) if self.driver.name == "simulated" else False,
            mode=str(data.get("mode", "idle")),
            left_motor=left_motor,
            right_motor=right_motor,
            last_action=str(data.get("last_action", "boot")),
            driver=self.driver.name,
            updated_at=str(data.get("updated_at", "")),
        )

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(asdict(self.state), indent=2),
            encoding="utf-8",
        )

    def _new_state(
        self,
        *,
        armed: bool | None = None,
        mode: str | None = None,
        left_motor: int | None = None,
        right_motor: int | None = None,
        last_action: str | None = None,
    ) -> RobotState:
        current = getattr(self, "state", RobotState(driver=self.driver.name))
        return RobotState(
            armed=current.armed if armed is None else armed,
            mode=current.mode if mode is None else mode,
            left_motor=current.left_motor if left_motor is None else left_motor,
            right_motor=current.right_motor if right_motor is None else right_motor,
            last_action=current.last_action if last_action is None else last_action,
            driver=self.driver.name,
            updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def _apply_driver(self, frame: MotorFrame) -> str | None:
        try:
            self.driver.apply(frame)
        except Exception as exc:  # pragma: no cover - concrete hardware drivers vary
            return str(exc) or exc.__class__.__name__
        return None

    @staticmethod
    def _result(ok: bool, message: str, state: RobotState) -> RobotCommandResult:
        return RobotCommandResult(ok=ok, message=message, state=state)


def build_robot_core(settings: Settings) -> RobotCore:
    if settings.robot_driver != "simulated":
        raise ValueError(
            f"Robotdriver '{settings.robot_driver}' bestaat nog niet. "
            "Gebruik voorlopig NOVA_ROBOT_DRIVER=simulated."
        )

    driver = SimulatedMotorDriver()
    safety = SafetyLimits(
        motion_enabled=settings.robot_motion_enabled or settings.robot_driver == "simulated",
        max_speed_percent=settings.robot_max_speed_percent,
    )
    return RobotCore(
        state_path=settings.robot_state_path,
        driver=driver,
        safety=safety,
    )
