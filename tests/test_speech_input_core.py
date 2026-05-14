from __future__ import annotations

import unittest
import numpy as np

from Nova_ai.hearing_live_feed import extract_sound_features
from Nova_ai.speech_input_core import _loudest_channel, filter_talk_request, should_stop_talk_mode


class SpeechInputCoreTests(unittest.TestCase):
    def test_should_stop_talk_mode_accepts_voice_stop_commands(self) -> None:
        self.assertTrue(should_stop_talk_mode("Nova stop."))
        self.assertTrue(should_stop_talk_mode("stop luisteren"))
        self.assertTrue(should_stop_talk_mode("sluit af"))

    def test_should_stop_talk_mode_rejects_normal_text(self) -> None:
        self.assertFalse(should_stop_talk_mode("Hoi Nova hoe gaat het"))

    def test_filter_talk_request_requires_wake_word(self) -> None:
        result = filter_talk_request(
            "hoe laat is het",
            wake_words="nova",
            require_wake_word=True,
            min_request_chars=2,
        )

        self.assertFalse(result.should_answer)
        self.assertEqual(result.reason, "geen wake-word")

    def test_filter_talk_request_strips_wake_word(self) -> None:
        result = filter_talk_request(
            "Nova, hoe laat is het",
            wake_words="nova",
            require_wake_word=True,
            min_request_chars=2,
        )

        self.assertTrue(result.should_answer)
        self.assertEqual(result.text, "hoe laat is het")

    def test_filter_talk_request_ignores_wake_word_only(self) -> None:
        result = filter_talk_request(
            "hey Nova",
            wake_words="nova",
            require_wake_word=True,
            min_request_chars=2,
        )

        self.assertFalse(result.should_answer)
        self.assertEqual(result.reason, "alleen wake-word")

    def test_filter_talk_request_can_disable_wake_word(self) -> None:
        result = filter_talk_request(
            "hoe laat is het",
            wake_words="nova",
            require_wake_word=False,
            min_request_chars=2,
        )

        self.assertTrue(result.should_answer)

    def test_hearing_live_feed_extracts_sound_features_without_audio_storage(self) -> None:
        sample_rate = 16000
        t = np.arange(0, int(sample_rate * 0.1), dtype=np.float32) / sample_rate
        tone = (0.04 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

        features = extract_sound_features(
            np,
            tone,
            sample_rate=sample_rate,
            phase="recording",
            start_threshold=0.018,
            silence_threshold=0.006,
        )

        self.assertTrue(features.sound_present)
        self.assertTrue(features.speech_like)
        self.assertEqual(features.event_type, "speech_like")
        self.assertFalse(features.raw_audio_stored)
        self.assertGreater(features.spectral_centroid_hz, 80.0)

    def test_loudest_channel_uses_right_channel_when_right_is_louder(self) -> None:
        block = np.array(
            [
                [0.001, 0.10],
                [0.001, -0.10],
                [0.001, 0.08],
            ],
            dtype=np.float32,
        )

        mono, rms = _loudest_channel(np, block)

        self.assertGreater(rms, 0.05)
        np.testing.assert_allclose(mono, block[:, 1])

    def test_loudest_channel_uses_left_channel_when_left_is_louder(self) -> None:
        block = np.array(
            [
                [0.09, 0.001],
                [-0.09, 0.001],
                [0.07, 0.001],
            ],
            dtype=np.float32,
        )

        mono, rms = _loudest_channel(np, block)

        self.assertGreater(rms, 0.05)
        np.testing.assert_allclose(mono, block[:, 0])


if __name__ == "__main__":
    unittest.main()
