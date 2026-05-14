from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Settings


@dataclass(frozen=True)
class AudioEndpoint:
    name: str
    instance_id: str
    status: str = ""


@dataclass(frozen=True)
class EarChannel:
    role: str
    endpoint_name: str
    endpoint_id: str
    channel: int


@dataclass(frozen=True)
class AudioEarsConfig:
    mode: str
    device_name: str
    device_id: str
    expected_channels: int
    left: EarChannel
    right: EarChannel

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


class AudioSensorCore:
    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def status_text(self) -> str:
        config = self.load_config()
        if not config:
            return f"Geen oorconfig gevonden: {self.settings.audio_ears_config_path}"
        return (
            f"mode={config.mode}; links={config.left.endpoint_name} kanaal {config.left.channel}; "
            f"rechts={config.right.endpoint_name} kanaal {config.right.channel}"
        )

    def load_config(self) -> AudioEarsConfig | None:
        path = self.settings.audio_ears_config_path
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return AudioEarsConfig(
            mode=str(data["mode"]),
            device_name=str(data["device_name"]),
            device_id=str(data["device_id"]),
            expected_channels=int(data["expected_channels"]),
            left=EarChannel(**data["left"]),
            right=EarChannel(**data["right"]),
        )

    def detect_text(self, preferred_name: str = "USBAudio1.0") -> str:
        endpoints = detect_capture_endpoints()
        if not endpoints:
            return "Geen actieve microfoon-endpoints gevonden."

        lines = ["Gedetecteerde microfoons:"]
        for index, endpoint in enumerate(endpoints, start=1):
            marker = " <= match" if preferred_name.lower() in endpoint.name.lower() else ""
            lines.append(f"{index}. {endpoint.name} [{endpoint.status}]{marker}")
            lines.append(f"   {endpoint.instance_id}")
        return "\n".join(lines)

    def configure_stereo_ears(self, preferred_name: str = "USBAudio1.0") -> AudioEarsConfig:
        endpoints = detect_capture_endpoints()
        if not endpoints:
            raise RuntimeError("Geen actieve microfoon-endpoints gevonden.")

        endpoint = _select_endpoint(endpoints, preferred_name)
        config = build_stereo_ears_config(endpoint)
        path = self.settings.audio_ears_config_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config.to_json() + "\n", encoding="utf-8")
        return config


def detect_capture_endpoints() -> list[AudioEndpoint]:
    if platform.system().lower() != "windows":
        return []

    script = r"""
Get-PnpDevice -Class AudioEndpoint -Status OK |
    Where-Object { $_.FriendlyName -match 'microphone|microfoon|mic|input|usb|wireless|clip' } |
    Select-Object FriendlyName,InstanceId,Status |
    ConvertTo-Json -Depth 3
"""
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        return []

    raw = json.loads(completed.stdout)
    rows = raw if isinstance(raw, list) else [raw]
    endpoints = []
    for row in rows:
        name = str(row.get("FriendlyName", "")).strip()
        instance_id = str(row.get("InstanceId", "")).strip()
        if name and instance_id:
            endpoints.append(
                AudioEndpoint(
                    name=name,
                    instance_id=instance_id,
                    status=str(row.get("Status", "")).strip(),
                )
            )
    return endpoints


def build_stereo_ears_config(endpoint: AudioEndpoint) -> AudioEarsConfig:
    left = EarChannel(
        role="left_ear",
        endpoint_name=endpoint.name,
        endpoint_id=endpoint.instance_id,
        channel=0,
    )
    right = EarChannel(
        role="right_ear",
        endpoint_name=endpoint.name,
        endpoint_id=endpoint.instance_id,
        channel=1,
    )
    return AudioEarsConfig(
        mode="single_stereo_endpoint",
        device_name=endpoint.name,
        device_id=endpoint.instance_id,
        expected_channels=2,
        left=left,
        right=right,
    )


def _select_endpoint(endpoints: list[AudioEndpoint], preferred_name: str) -> AudioEndpoint:
    preferred = preferred_name.lower()
    for endpoint in endpoints:
        if preferred and preferred in endpoint.name.lower():
            return endpoint
    return endpoints[0]


def build_audio_sensor_core(settings: Settings) -> AudioSensorCore:
    return AudioSensorCore(settings=settings)
