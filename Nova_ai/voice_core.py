from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib import request

from .config import Settings
from .text_safety import clean_text_for_speech


@dataclass(frozen=True)
class VoiceCommandResult:
    ok: bool
    message: str


class VoiceCore:
    def __init__(
        self,
        *,
        engine: str,
        enabled: bool,
        voice_only: bool,
        voice_name: str,
        rate: int,
        volume: int,
        language: str,
        piper_exe_path: Path,
        piper_model_path: Path,
        piper_config_path: Path,
        piper_speaker_id: int,
        azure_key: str,
        azure_region: str,
    ) -> None:
        self.engine = engine
        self.enabled = enabled
        self.voice_only = voice_only
        self.voice_name = voice_name
        self.rate = max(-10, min(10, rate))
        self.volume = max(0, min(100, volume))
        self.language = language
        self.piper_exe_path = piper_exe_path
        self.piper_model_path = piper_model_path
        self.piper_config_path = piper_config_path
        self.piper_speaker_id = max(0, piper_speaker_id)
        self.azure_key = azure_key
        self.azure_region = azure_region

    def status_text(self) -> str:
        state = "on" if self.enabled else "off"
        mode = "voice_only" if self.voice_only else "voice_and_text"
        voice = self.voice_name or "default"
        return (
            f"engine={self.engine}, auto_speak={state}, mode={mode}, "
            f"voice={voice}, language={self.language}, rate={self.rate}, volume={self.volume}"
        )

    def handle_console_command(self, text: str) -> VoiceCommandResult:
        command, _, rest = text.strip().partition(" ")
        command = command.lower()
        rest = rest.strip()

        if not command or command == "status":
            return self._result(True, self.status_text())
        if command in {"help", "hulp"}:
            return self._result(
                True,
                "Gebruik: status, voices, test, say <tekst>, rate < -10..10 >, slower, faster, on, off, only, text.",
            )
        if command in {"rate", "tempo", "speed"}:
            if not rest:
                return self._result(True, f"Huidig spraaktempo: rate={self.rate}. Lager is rustiger.")
            try:
                return self._set_rate(int(rest))
            except ValueError:
                return self._result(False, "Geef een rate tussen -10 en 10, bijvoorbeeld: /voice rate -5.")
        if command in {"slower", "langzamer", "rustiger"}:
            return self._set_rate(self.rate - 2, label="Spraaktempo rustiger gezet")
        if command in {"faster", "sneller"}:
            return self._set_rate(self.rate + 2, label="Spraaktempo sneller gezet")
        if command == "on":
            self.enabled = True
            return self._result(True, "Auto-spraak staat aan.")
        if command == "off":
            self.enabled = False
            return self._result(True, "Auto-spraak staat uit.")
        if command == "only":
            self.enabled = True
            self.voice_only = True
            return self._result(True, "Speak-only staat aan.")
        if command == "text":
            self.voice_only = False
            return self._result(True, "Tekstoutput staat weer aan.")
        if command == "voices":
            return self.list_voices()
        if command == "test":
            return self.speak("Stemtest Nova. Lokale Nederlandse stem actief.")
        if command == "say":
            if not rest:
                return self._result(False, "Geef tekst op, bijvoorbeeld: /voice say hallo.")
            return self.speak(rest)

        return self._result(False, "Onbekend voicecommando. Gebruik: status, voices, test, say, rate, slower, faster, on, off, only, text.")

    def speak_auto(self, text: str) -> VoiceCommandResult:
        if not self.enabled:
            return self._result(True, "Auto-spraak staat uit.")
        return self.speak(text)

    def speak(self, text: str) -> VoiceCommandResult:
        spoken_text = clean_spoken_text(text)
        if not spoken_text:
            return self._result(False, "Geen tekst om uit te spreken.")

        if self.engine in {"piper", "local"}:
            return self._speak_piper(spoken_text)
        if self.engine == "azure":
            return self._speak_azure(spoken_text)
        if self.engine != "windows":
            return self._result(False, f"Voice engine '{self.engine}' bestaat nog niet.")
        if not self.voice_name:
            return self._result(
                False,
                "Geen native Nederlandse Windows-stem gekozen. Gebruik Azure met nl-NL-ColetteNeural, of installeer een Nederlandse Windows-stem.",
            )

        completed = self._run_windows_speech(_speech_script(), input_text=spoken_text)
        if completed.returncode != 0:
            error = completed.stderr.strip() or completed.stdout.strip()
            return self._result(False, error or "Windows speech kon niet starten.")
        return self._result(True, "Uitgesproken.")

    def list_voices(self) -> VoiceCommandResult:
        if self.engine in {"piper", "local"}:
            voice_dir = self.piper_model_path.parent
            if not voice_dir.exists():
                return self._result(
                    True,
                    "Nog geen lokale stemmen gevonden. Gebruik .\\nova.ps1 -Voice \"install\".",
                )
            voices = sorted(path.name for path in voice_dir.glob("*.onnx"))
            return self._result(True, "\n".join(voices) or "Nog geen lokale stemmen gevonden.")
        if self.engine == "azure":
            return self._result(
                True,
                "Azure voices komen uit je Speech resource. Gebruik bijvoorbeeld nl-NL-ColetteNeural of nl-NL-FennaNeural.",
            )
        if self.engine != "windows":
            return self._result(False, f"Voice engine '{self.engine}' bestaat nog niet.")

        completed = self._run_windows_speech(_voices_script(), input_text="")
        if completed.returncode != 0:
            error = completed.stderr.strip() or completed.stdout.strip()
            return self._result(False, error or "Windows voices konden niet worden gelezen.")
        output = completed.stdout.strip()
        return self._result(True, output or "Geen stemmen gevonden.")

    def _speak_piper(self, text: str) -> VoiceCommandResult:
        if not self.piper_exe_path.exists():
            return self._result(
                False,
                f"Lokale Piper engine ontbreekt: {self.piper_exe_path}. Gebruik .\\nova.ps1 -Voice \"install\".",
            )
        if not self.piper_model_path.exists():
            return self._result(
                False,
                f"Lokale Nederlandse stem ontbreekt: {self.piper_model_path}. Gebruik .\\nova.ps1 -Voice \"install\".",
            )
        if not self.piper_config_path.exists():
            return self._result(
                False,
                f"Piper stemconfig ontbreekt: {self.piper_config_path}. Gebruik .\\nova.ps1 -Voice \"install\".",
            )

        handle, raw_path = tempfile.mkstemp(suffix=".wav")
        os.close(handle)
        audio_path = Path(raw_path)
        try:
            audio_path.unlink(missing_ok=True)
            length_scale = _piper_length_scale(self.rate)
            sentence_silence = _piper_sentence_silence(self.rate)
            completed = subprocess.run(
                [
                    str(self.piper_exe_path),
                    "--model",
                    str(self.piper_model_path),
                    "--config",
                    str(self.piper_config_path),
                    "--output_file",
                    str(audio_path),
                    "--speaker",
                    str(self.piper_speaker_id),
                    "--length_scale",
                    f"{length_scale:.2f}",
                    "--sentence_silence",
                    f"{sentence_silence:.2f}",
                    "-q",
                ],
                input=text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_piper_timeout_seconds(text),
                creationflags=_subprocess_creationflags(),
            )
            if completed.returncode != 0:
                error = completed.stderr.strip() or completed.stdout.strip()
                return self._result(False, f"Piper spraak mislukt: {error}")
            if not audio_path.exists():
                return self._result(False, "Piper maakte geen audiobestand.")

            self._play_wav(audio_path)
        except Exception as exc:
            return self._result(False, f"Lokale spraak mislukt: {exc}")
        finally:
            try:
                audio_path.unlink(missing_ok=True)
            except OSError:
                pass

        return self._result(True, "Uitgesproken met lokale Nova-stem.")

    def _speak_azure(self, text: str) -> VoiceCommandResult:
        if not self.azure_key and not self.azure_region:
            return self._result(False, "AZURE_SPEECH_KEY en AZURE_SPEECH_REGION ontbreken.")
        if not self.azure_key:
            return self._result(False, "AZURE_SPEECH_KEY ontbreekt. Zet je Azure Speech key in .env of in deze terminal.")
        if not self.azure_region:
            return self._result(False, "AZURE_SPEECH_REGION ontbreekt. Gebruik bijvoorbeeld westeurope.")

        voice_name = self.voice_name or "nl-NL-ColetteNeural"
        token_url = f"https://{self.azure_region}.api.cognitive.microsoft.com/sts/v1.0/issueToken"
        synth_url = f"https://{self.azure_region}.tts.speech.microsoft.com/cognitiveservices/v1"

        try:
            token_request = request.Request(
                token_url,
                data=b"",
                headers={"Ocp-Apim-Subscription-Key": self.azure_key},
                method="POST",
            )
            with request.urlopen(token_request, timeout=20) as response:
                token = response.read().decode("utf-8")

            ssml = _azure_ssml(
                text=text,
                voice_name=voice_name,
                language=self.language,
                rate=self.rate,
                volume=self.volume,
            )
            speech_request = request.Request(
                synth_url,
                data=ssml.encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/ssml+xml",
                    "X-Microsoft-OutputFormat": "riff-24khz-16bit-mono-pcm",
                    "User-Agent": "NovaAI",
                },
                method="POST",
            )
            with request.urlopen(speech_request, timeout=60) as response:
                audio = response.read()
        except Exception as exc:
            return self._result(False, f"Azure spraak mislukt: {exc}")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as handle:
            handle.write(audio)
            path = Path(handle.name)

        try:
            self._play_wav(path)
        except Exception as exc:
            return self._result(False, f"Audio afspelen mislukt: {exc}")
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

        return self._result(True, "Uitgesproken met Azure Nederlandse stem.")

    def _play_wav(self, path: Path) -> None:
        if os.name == "nt":
            _play_wav_windows(path)
            return
        raise RuntimeError("Audio afspelen is alleen ingericht voor Windows.")

    def _run_windows_speech(self, script: str, *, input_text: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["NOVA_VOICE_RATE"] = str(self.rate)
        env["NOVA_VOICE_VOLUME"] = str(self.volume)
        env["NOVA_VOICE_NAME"] = self.voice_name
        return subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            input=input_text,
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            creationflags=_subprocess_creationflags(),
        )

    def _set_rate(self, requested: int, *, label: str = "Spraaktempo ingesteld") -> VoiceCommandResult:
        self.rate = max(-10, min(10, requested))
        return self._result(True, f"{label}: rate={self.rate}. Typ /voice test om te luisteren.")

    @staticmethod
    def _result(ok: bool, message: str) -> VoiceCommandResult:
        return VoiceCommandResult(ok=ok, message=message)


def build_voice_core(settings: Settings) -> VoiceCore:
    return VoiceCore(
        engine=settings.voice_engine,
        enabled=settings.voice_enabled,
        voice_only=settings.voice_only,
        voice_name=settings.voice_name,
        rate=settings.voice_rate,
        volume=settings.voice_volume,
        language=settings.voice_language,
        piper_exe_path=settings.piper_exe_path,
        piper_model_path=settings.piper_model_path,
        piper_config_path=settings.piper_config_path,
        piper_speaker_id=settings.piper_speaker_id,
        azure_key=settings.azure_speech_key,
        azure_region=settings.azure_speech_region,
    )


def clean_spoken_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"[▄█▀▌▐▁▂▃▅▆▇]+", " ", cleaned)
    cleaned = re.sub(r"```.*?```", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "link", cleaned)
    cleaned = re.sub(r"[*_#>\[\]{}|~]", " ", cleaned)
    cleaned = re.sub(r"\s*[-+]\s+", ". ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.replace("AI-backend", "AI kern")
    cleaned = cleaned.replace("offline-modus", "offline modus")
    return clean_text_for_speech(cleaned)


def _piper_length_scale(rate: int) -> float:
    return max(0.75, min(2.20, 1.20 - (rate * 0.10)))


def _piper_sentence_silence(rate: int) -> float:
    return max(0.40, min(0.95, 0.65 - (rate * 0.025)))


def _piper_timeout_seconds(text: str) -> int:
    # Piper generation time grows with answer length. Allow long spoken answers
    # to finish instead of timing out halfway.
    return max(60, min(360, 30 + (len(text) // 18)))


def _play_wav_windows(path: Path) -> None:
    import winsound

    winsound.PlaySound(str(path), winsound.SND_FILENAME)


def _subprocess_creationflags() -> int:
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return subprocess.CREATE_NO_WINDOW
    return 0


def _azure_ssml(
    *,
    text: str,
    voice_name: str,
    language: str,
    rate: int,
    volume: int,
) -> str:
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    rate_percent = max(-50, min(50, rate * 5))
    volume_percent = max(0, min(100, volume))
    rate_attr = f"{rate_percent:+d}%"
    return f"""
<speak version="1.0" xml:lang="{language}" xmlns="http://www.w3.org/2001/10/synthesis">
  <voice name="{voice_name}">
    <prosody rate="{rate_attr}" volume="{volume_percent}">
      {escaped}
    </prosody>
  </voice>
</speak>
""".strip()


def _speech_script() -> str:
    return r"""
try {
    Add-Type -AssemblyName System.Speech
    $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $speaker.Rate = [int]$env:NOVA_VOICE_RATE
    $speaker.Volume = [int]$env:NOVA_VOICE_VOLUME
    if ($env:NOVA_VOICE_NAME) {
        $selected = $speaker.GetInstalledVoices() | Where-Object {
            $_.VoiceInfo.Name -eq $env:NOVA_VOICE_NAME -and $_.VoiceInfo.Culture.Name -eq "nl-NL"
        } | Select-Object -First 1
        if (-not $selected) {
            Write-Error "Geen geinstalleerde native Nederlandse Windows-stem gekozen. Azure Neural stemmen werken alleen met NOVA_VOICE_ENGINE=azure."
            exit 1
        }
        $speaker.SelectVoice($env:NOVA_VOICE_NAME)
    }
    $text = [Console]::In.ReadToEnd()
    $speaker.Speak($text)
    $speaker.Dispose()
} catch {
    Write-Error $_.Exception.Message
    exit 1
}
""".strip()


def _voices_script() -> str:
    return r"""
try {
    Add-Type -AssemblyName System.Speech
    $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $speaker.GetInstalledVoices() | ForEach-Object { "$($_.VoiceInfo.Name) [$($_.VoiceInfo.Culture.Name)]" }
    $speaker.Dispose()
} catch {
    Write-Error $_.Exception.Message
    exit 1
}
""".strip()
