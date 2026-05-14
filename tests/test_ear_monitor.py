from __future__ import annotations

import unittest

from Nova_ai.ear_monitor import (
    level_to_percent,
    pick_best_input_device,
    smooth_level,
)


class EarMonitorTests(unittest.TestCase):
    def test_level_to_percent_clamps_edges(self) -> None:
        self.assertEqual(level_to_percent(0.0), 0)
        self.assertEqual(level_to_percent(1.0), 100)

    def test_smooth_level_rises_faster_than_it_falls(self) -> None:
        self.assertGreater(smooth_level(0.0, 0.1), 0.05)
        self.assertGreater(smooth_level(0.1, 0.0), 0.05)

    def test_pick_best_input_device_prefers_matching_stereo_device(self) -> None:
        devices = [
            {"name": "Microfoon (USBAudio1.0)", "max_input_channels": 1, "default_samplerate": 44100},
            {"name": "Microfoon (USBAudio1.0)", "max_input_channels": 2, "default_samplerate": 48000},
            {"name": "Realtek Mic", "max_input_channels": 2, "default_samplerate": 44100},
        ]

        choice = pick_best_input_device(devices, "USBAudio1.0")

        self.assertIsNotNone(choice)
        self.assertEqual(choice.index, 1)
        self.assertEqual(choice.channels, 2)


if __name__ == "__main__":
    unittest.main()
