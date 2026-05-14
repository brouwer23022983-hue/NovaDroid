from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from Nova_ai.voice_core import (
    VoiceCore,
    _play_wav_windows,
    _piper_length_scale,
    _piper_sentence_silence,
    clean_spoken_text,
)


class VoiceCoreTests(unittest.TestCase):
    def make_core(self, *, rate: int = 0) -> VoiceCore:
        return VoiceCore(
            engine="piper",
            enabled=False,
            voice_only=False,
            voice_name="nl_NL-mls-medium",
            rate=rate,
            volume=90,
            language="nl-NL",
            piper_exe_path=Path("missing-piper.exe"),
            piper_model_path=Path("missing-voice.onnx"),
            piper_config_path=Path("missing-voice.onnx.json"),
            piper_speaker_id=0,
            azure_key="",
            azure_region="westeurope",
        )

    def test_clean_spoken_text_removes_markdown_noise(self) -> None:
        spoken = clean_spoken_text("Nova> **Hoi** `code` https://example.com")

        self.assertEqual(spoken, "Nova Hoi code link")

    def test_clean_spoken_text_removes_block_art(self) -> None:
        spoken = clean_spoken_text("▄▄ ██ ▀▀ Hoi, ik ben Nova.")

        self.assertEqual(spoken, "Hoi, ik ben Nova.")

    def test_clean_spoken_text_replaces_foreign_model_output(self) -> None:
        spoken = clean_spoken_text("Dat klinkt goed, morgen kun je dan\u4e00\u4e0b\u51e0\u53e5\u8bdd.")

        self.assertEqual(spoken, "Lokale modeloutput was onbruikbaar.")

    def test_clean_spoken_text_outputs_ascii_for_piper_stdin(self) -> None:
        spoken = clean_spoken_text("Ik zeg: \u00e9\u00e9n rustige zin.")

        self.assertEqual(spoken, "Ik zeg: een rustige zin.")

    def test_rate_command_sets_tempo(self) -> None:
        core = self.make_core()

        result = core.handle_console_command("rate -5")

        self.assertTrue(result.ok)
        self.assertEqual(core.rate, -5)

    def test_slower_command_clamps_rate(self) -> None:
        core = self.make_core(rate=-9)

        result = core.handle_console_command("slower")

        self.assertTrue(result.ok)
        self.assertEqual(core.rate, -10)

    def test_piper_length_scale_is_human_slow_at_min_rate(self) -> None:
        self.assertEqual(_piper_length_scale(-10), 2.2)

    def test_piper_sentence_silence_is_longer_at_min_rate(self) -> None:
        self.assertEqual(_piper_sentence_silence(-10), 0.9)

    def test_play_wav_uses_windows_audio_api_without_powershell(self) -> None:
        core = self.make_core()

        with patch("Nova_ai.voice_core.os.name", "nt"), patch(
            "Nova_ai.voice_core._play_wav_windows"
        ) as play_wav:
            core._play_wav(Path("voice.wav"))

        play_wav.assert_called_once_with(Path("voice.wav"))

    def test_windows_audio_api_uses_winsound(self) -> None:
        with patch.dict("sys.modules", {"winsound": FakeWinSound()}):
            _play_wav_windows(Path("voice.wav"))

class FakeWinSound:
    SND_FILENAME = 131072

    def __init__(self) -> None:
        self.played: str | None = None

    def PlaySound(self, path: str, flags: int) -> None:
        self.played = path
        self.flags = flags


if __name__ == "__main__":
    unittest.main()
