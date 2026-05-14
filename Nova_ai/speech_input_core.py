from __future__ import annotations

import math
import os
import platform
import re
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import Settings
from .hearing_live_feed import SoundFeatures, extract_sound_features


@dataclass(frozen=True)
class SpeechInputResult:
    ok: bool
    text: str = ""
    message: str = ""


@dataclass(frozen=True)
class TalkRequestGateResult:
    should_answer: bool
    text: str = ""
    reason: str = ""


@dataclass(frozen=True)
class SpeechInputProgress:
    phase: str
    rms: float
    elapsed_seconds: float
    peak: float = 0.0
    zero_crossing_rate: float = 0.0
    spectral_centroid_hz: float = 0.0
    sound_present: bool = False
    speech_like: bool = False
    event_type: str = "silence"
    loudness: str = "silent"
    raw_audio_stored: bool = False


SpeechInputProgressCallback = Callable[[SpeechInputProgress], None]


class SpeechInputCore:
    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self._whisper_model = None

    def status_text(self) -> str:
        if self.settings.speech_input_engine in {"whisper", "faster_whisper"}:
            device = self.selected_input_device()
            device_text = f", device={device}" if device else ""
            return (
                f"engine=whisper, model={self.settings.speech_input_model}, "
                f"language={self.settings.speech_input_language}, "
                f"device_hint={self.settings.speech_input_device_hint}{device_text}"
            )
        if self.settings.speech_input_engine == "windows":
            recognizers = installed_windows_recognizers()
            return "engine=windows, recognizers=" + (", ".join(recognizers) or "geen")
        return f"engine={self.settings.speech_input_engine} onbekend"

    def listen_once(
        self,
        progress_callback: SpeechInputProgressCallback | None = None,
    ) -> SpeechInputResult:
        engine = self.settings.speech_input_engine
        if engine in {"whisper", "faster_whisper"}:
            return self._listen_once_whisper(progress_callback)
        if engine == "windows":
            return self._listen_once_windows()
        return SpeechInputResult(False, message=f"Speech input engine '{engine}' bestaat nog niet.")

    def selected_input_device(self) -> str:
        try:
            import sounddevice as sd
        except ImportError:
            return "audio dependencies ontbreken"
        device = _select_sounddevice_input(sd, self.settings.speech_input_device_hint)
        if device is None:
            return "geen input device"
        info = sd.query_devices(device)
        return (
            f"{device}:{info.get('name')} "
            f"channels={info.get('max_input_channels')} "
            f"rate={int(float(info.get('default_samplerate', 0)))}"
        )

    def _listen_once_whisper(
        self,
        progress_callback: SpeechInputProgressCallback | None = None,
    ) -> SpeechInputResult:
        try:
            import numpy as np
            import sounddevice as sd
            from faster_whisper import WhisperModel
        except ImportError:
            return SpeechInputResult(
                False,
                message=(
                    "Audio dependencies ontbreken. Run: "
                    ".\\.venv\\Scripts\\python.exe -m pip install -r requirements-audio.txt"
                ),
            )

        device = _select_sounddevice_input(sd, self.settings.speech_input_device_hint)
        record_rate = _sounddevice_sample_rate(sd, device, self.settings.speech_input_sample_rate)
        input_channels = _sounddevice_input_channels(sd, device)
        try:
            audio = _record_utterance(
                sd,
                np,
                self.settings,
                device,
                record_rate,
                input_channels,
                progress_callback=progress_callback,
            )
        except Exception as exc:
            return SpeechInputResult(False, message=f"Microfoon opname mislukt: {exc}")

        if audio.size == 0:
            return SpeechInputResult(False, message="Geen spraak gehoord.")
        if record_rate != self.settings.speech_input_sample_rate:
            audio = _resample_audio(np, audio, record_rate, self.settings.speech_input_sample_rate)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as handle:
            wav_path = Path(handle.name)
        try:
            _notify_progress(progress_callback, "transcribing", 0.0, 0.0)
            _write_wav(wav_path, audio, self.settings.speech_input_sample_rate)
            if self._whisper_model is None:
                self._whisper_model = WhisperModel(
                    self.settings.speech_input_model,
                    device="cpu",
                    compute_type="int8",
                )
            segments, _info = self._whisper_model.transcribe(
                str(wav_path),
                language=self.settings.speech_input_language,
                vad_filter=True,
                beam_size=3,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            return SpeechInputResult(False, message=f"Spraakherkenning mislukt: {exc}")
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass

        if not text:
            return SpeechInputResult(False, message="Geen verstaanbare spraak herkend.")
        return SpeechInputResult(True, text=text)

    def _listen_once_windows(self) -> SpeechInputResult:
        if platform.system().lower() != "windows":
            return SpeechInputResult(False, message="Windows speech input werkt alleen op Windows.")

        env = os.environ.copy()
        env["NOVA_SPEECH_INPUT_LANGUAGE"] = self.settings.speech_input_language
        env["NOVA_SPEECH_INPUT_TIMEOUT_SECONDS"] = str(
            self.settings.speech_input_listen_timeout_seconds
        )
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", _windows_recognition_script()],
            capture_output=True,
            text=True,
            env=env,
            timeout=self.settings.speech_input_listen_timeout_seconds + 10,
        )
        if completed.returncode != 0:
            error = completed.stderr.strip() or completed.stdout.strip()
            return SpeechInputResult(False, message=error or "Windows spraakherkenning faalde.")
        text = completed.stdout.strip()
        if not text:
            return SpeechInputResult(False, message="Geen spraak herkend.")
        return SpeechInputResult(True, text=text)


def installed_windows_recognizers() -> list[str]:
    if platform.system().lower() != "windows":
        return []
    script = r"""
try {
    Add-Type -AssemblyName System.Speech
    [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
        ForEach-Object { "$($_.Name) [$($_.Culture.Name)]" }
} catch {
    exit 1
}
"""
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0:
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def should_stop_talk_mode(text: str) -> bool:
    normalized = " ".join(text.lower().strip(" .,!?:;").split())
    return normalized in {
        "stop",
        "nova stop",
        "stop luisteren",
        "nova stop luisteren",
        "sluit af",
        "nova sluit af",
    }


def filter_talk_request(
    text: str,
    *,
    wake_words: str,
    require_wake_word: bool,
    min_request_chars: int,
) -> TalkRequestGateResult:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return TalkRequestGateResult(False, reason="leeg")

    if not require_wake_word:
        if _meaningful_length(cleaned) < min_request_chars:
            return TalkRequestGateResult(False, reason="te kort")
        return TalkRequestGateResult(True, text=cleaned)

    request = _remove_wake_word(cleaned, wake_words)
    if request is None:
        return TalkRequestGateResult(False, reason="geen wake-word")

    request = _strip_leading_fillers(request)
    if _meaningful_length(request) < min_request_chars:
        return TalkRequestGateResult(False, reason="alleen wake-word")
    return TalkRequestGateResult(True, text=request)


def _remove_wake_word(text: str, wake_words: str) -> str | None:
    words = [word.strip() for word in wake_words.split(",") if word.strip()]
    for wake_word in sorted(words, key=len, reverse=True):
        pattern = re.compile(rf"(?i)(?<!\w){re.escape(wake_word)}(?!\w)[\s,.:;!?-]*")
        match = pattern.search(text)
        if match:
            return (text[: match.start()] + " " + text[match.end() :]).strip(" ,.:;!?-")
    return None


def _strip_leading_fillers(text: str) -> str:
    cleaned = text.strip()
    fillers = ("hey", "hoi", "he", "hé", "oke", "oké", "okay", "luister", "eh", "uh")
    while True:
        lowered = cleaned.lower()
        for filler in fillers:
            if lowered == filler:
                return ""
            prefix = filler + " "
            if lowered.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip(" ,.:;!?-")
                break
        else:
            return cleaned


def _meaningful_length(text: str) -> int:
    return len(re.sub(r"[^0-9A-Za-zÀ-ÿ]+", "", text))


def build_speech_input_core(settings: Settings) -> SpeechInputCore:
    return SpeechInputCore(settings=settings)


def _select_sounddevice_input(sd: object, hint: str) -> int | None:
    devices = sd.query_devices()
    hint_lower = hint.lower()
    fallback: tuple[int, int] | None = None
    matched: tuple[int, int] | None = None
    for index, device in enumerate(devices):
        channels = int(device.get("max_input_channels", 0))
        if channels <= 0:
            continue
        if fallback is None or channels > fallback[1]:
            fallback = (index, channels)
        if hint_lower and hint_lower in str(device.get("name", "")).lower():
            if matched is None or channels > matched[1]:
                matched = (index, channels)
    selected = matched or fallback
    return selected[0] if selected else None


def _sounddevice_sample_rate(sd: object, device: int | None, fallback: int) -> int:
    try:
        if device is None:
            info = sd.query_devices(kind="input")
        else:
            info = sd.query_devices(device)
        rate = int(float(info.get("default_samplerate", fallback)))
        return rate if rate > 0 else fallback
    except Exception:
        return fallback


def _sounddevice_input_channels(sd: object, device: int | None) -> int:
    try:
        if device is None:
            info = sd.query_devices(kind="input")
        else:
            info = sd.query_devices(device)
        channels = int(info.get("max_input_channels", 1))
        return max(1, min(2, channels))
    except Exception:
        return 1


def _record_utterance(
    sd: object,
    np: object,
    settings: Settings,
    device: int | None,
    sample_rate: int,
    input_channels: int = 1,
    *,
    progress_callback: SpeechInputProgressCallback | None = None,
) -> object:
    block_size = int(sample_rate * 0.1)
    started = False
    start_time = time.monotonic()
    last_voice_time = start_time
    chunks = []

    with sd.InputStream(
        samplerate=sample_rate,
        device=device,
        channels=input_channels,
        dtype="float32",
        blocksize=block_size,
    ) as stream:
        while True:
            block, _overflowed = stream.read(block_size)
            mono, rms = _loudest_channel(np, block)
            now = time.monotonic()
            elapsed = now - start_time

            if not started:
                _notify_progress(
                    progress_callback,
                    "waiting",
                    rms,
                    elapsed,
                    features=_features_for_block(np, mono, sample_rate, "waiting", settings),
                )
                if rms >= settings.speech_input_start_threshold:
                    started = True
                    last_voice_time = now
                    chunks.append(mono.copy())
                    _notify_progress(
                        progress_callback,
                        "recording",
                        rms,
                        elapsed,
                        features=_features_for_block(np, mono, sample_rate, "recording", settings),
                    )
                elif now - start_time >= settings.speech_input_listen_timeout_seconds:
                    return np.array([], dtype=np.float32)
                continue

            chunks.append(mono.copy())
            _notify_progress(
                progress_callback,
                "recording",
                rms,
                elapsed,
                features=_features_for_block(np, mono, sample_rate, "recording", settings),
            )
            if rms >= settings.speech_input_silence_threshold:
                last_voice_time = now

            if elapsed >= settings.speech_input_phrase_timeout_seconds:
                break
            if now - last_voice_time >= settings.speech_input_silence_seconds:
                break

    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def _notify_progress(
    callback: SpeechInputProgressCallback | None,
    phase: str,
    rms: float,
    elapsed_seconds: float,
    *,
    features: SoundFeatures | None = None,
) -> None:
    if callback is None:
        return
    try:
        if features is None:
            callback(SpeechInputProgress(phase=phase, rms=float(rms), elapsed_seconds=float(elapsed_seconds)))
        else:
            callback(
                SpeechInputProgress(
                    phase=phase,
                    rms=float(rms),
                    elapsed_seconds=float(elapsed_seconds),
                    peak=features.peak,
                    zero_crossing_rate=features.zero_crossing_rate,
                    spectral_centroid_hz=features.spectral_centroid_hz,
                    sound_present=features.sound_present,
                    speech_like=features.speech_like,
                    event_type=features.event_type,
                    loudness=features.loudness,
                    raw_audio_stored=features.raw_audio_stored,
                )
            )
    except Exception:
        pass


def _features_for_block(
    np: object,
    mono: object,
    sample_rate: int,
    phase: str,
    settings: Settings,
) -> SoundFeatures:
    return extract_sound_features(
        np,
        mono,
        sample_rate=sample_rate,
        phase=phase,
        start_threshold=settings.speech_input_start_threshold,
        silence_threshold=settings.speech_input_silence_threshold,
    )


def _loudest_channel(np: object, block: object) -> tuple[object, float]:
    if block.ndim == 1:
        mono = block.reshape(-1)
        rms = math.sqrt(float(np.mean(np.square(mono)))) if mono.size else 0.0
        return mono, rms

    if block.shape[1] == 1:
        mono = block[:, 0]
        rms = math.sqrt(float(np.mean(np.square(mono)))) if mono.size else 0.0
        return mono, rms

    channel_rms = np.sqrt(np.mean(np.square(block), axis=0))
    index = int(np.argmax(channel_rms))
    mono = block[:, index]
    return mono, float(channel_rms[index])


def _resample_audio(np: object, audio: object, from_rate: int, to_rate: int) -> object:
    if from_rate == to_rate or audio.size == 0:
        return audio
    duration = audio.size / float(from_rate)
    target_size = max(1, int(duration * to_rate))
    source_x = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    target_x = np.linspace(0.0, duration, num=target_size, endpoint=False)
    return np.interp(target_x, source_x, audio).astype(np.float32)


def _write_wav(path: Path, audio: object, sample_rate: int) -> None:
    import numpy as np

    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _windows_recognition_script() -> str:
    return r"""
try {
    Add-Type -AssemblyName System.Speech
    $culture = New-Object System.Globalization.CultureInfo($env:NOVA_SPEECH_INPUT_LANGUAGE)
    $recognizerInfo = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
        Where-Object { $_.Culture.Name -eq $culture.Name } |
        Select-Object -First 1
    if (-not $recognizerInfo) {
        Write-Error "Geen Windows spraakherkenner geinstalleerd voor $($culture.Name). Gebruik NOVA_SPEECH_INPUT_ENGINE=whisper of installeer Nederlandse Windows speech."
        exit 1
    }
    $recognizer = New-Object System.Speech.Recognition.SpeechRecognitionEngine($recognizerInfo)
    $recognizer.SetInputToDefaultAudioDevice()
    $recognizer.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
    $timeout = [TimeSpan]::FromSeconds([int]$env:NOVA_SPEECH_INPUT_TIMEOUT_SECONDS)
    $result = $recognizer.Recognize($timeout)
    if ($result -and $result.Text) {
        Write-Output $result.Text
    }
    $recognizer.Dispose()
} catch {
    Write-Error $_.Exception.Message
    exit 1
}
""".strip()
