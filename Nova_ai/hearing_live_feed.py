from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SoundFeatures:
    phase: str
    rms: float
    peak: float
    zero_crossing_rate: float
    spectral_centroid_hz: float
    sound_present: bool
    speech_like: bool
    event_type: str
    loudness: str
    raw_audio_stored: bool = False

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


def extract_sound_features(
    np: object,
    mono: object,
    *,
    sample_rate: int,
    phase: str,
    start_threshold: float,
    silence_threshold: float,
) -> SoundFeatures:
    audio = mono.reshape(-1) if getattr(mono, "ndim", 1) != 1 else mono
    if getattr(audio, "size", 0) <= 0:
        return SoundFeatures(
            phase=phase,
            rms=0.0,
            peak=0.0,
            zero_crossing_rate=0.0,
            spectral_centroid_hz=0.0,
            sound_present=False,
            speech_like=False,
            event_type="silence",
            loudness="silent",
        )

    rms = math.sqrt(float(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    zcr = _zero_crossing_rate(np, audio)
    centroid = _spectral_centroid(np, audio, sample_rate)
    sound_present = rms >= silence_threshold
    speech_like = (
        rms >= start_threshold
        and 0.015 <= zcr <= 0.35
        and 80.0 <= centroid <= 4500.0
    )
    event_type = "silence"
    if speech_like:
        event_type = "speech_like"
    elif sound_present:
        event_type = "sound"

    return SoundFeatures(
        phase=phase,
        rms=rms,
        peak=peak,
        zero_crossing_rate=zcr,
        spectral_centroid_hz=centroid,
        sound_present=sound_present,
        speech_like=speech_like,
        event_type=event_type,
        loudness=_loudness_label(rms),
    )


def _zero_crossing_rate(np: object, audio: object) -> float:
    if getattr(audio, "size", 0) < 2:
        return 0.0
    signs = np.signbit(audio)
    return float(np.mean(signs[1:] != signs[:-1]))


def _spectral_centroid(np: object, audio: object, sample_rate: int) -> float:
    if getattr(audio, "size", 0) < 4 or sample_rate <= 0:
        return 0.0
    window = np.hanning(audio.size)
    spectrum = np.abs(np.fft.rfft(audio * window))
    total = float(np.sum(spectrum))
    if total <= 1e-12:
        return 0.0
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / float(sample_rate))
    return float(np.sum(freqs * spectrum) / total)


def _loudness_label(rms: float) -> str:
    if rms < 0.004:
        return "silent"
    if rms < 0.018:
        return "soft"
    if rms < 0.06:
        return "normal"
    return "loud"
