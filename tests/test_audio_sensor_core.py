from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.audio_sensor_core import AudioEndpoint, AudioSensorCore, build_stereo_ears_config
from Nova_ai.config import Settings


class AudioSensorCoreTests(unittest.TestCase):
    def test_build_stereo_ears_config_maps_left_and_right_channels(self) -> None:
        endpoint = AudioEndpoint(
            name="Microfoon (USBAudio1.0)",
            instance_id="SWD\\MMDEVAPI\\test",
            status="OK",
        )

        config = build_stereo_ears_config(endpoint)

        self.assertEqual(config.mode, "single_stereo_endpoint")
        self.assertEqual(config.expected_channels, 2)
        self.assertEqual(config.left.role, "left_ear")
        self.assertEqual(config.left.channel, 0)
        self.assertEqual(config.right.role, "right_ear")
        self.assertEqual(config.right.channel, 1)

    def test_status_reads_saved_ears_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ears.json"
            endpoint = AudioEndpoint(
                name="Microfoon (USBAudio1.0)",
                instance_id="SWD\\MMDEVAPI\\test",
                status="OK",
            )
            path.write_text(build_stereo_ears_config(endpoint).to_json(), encoding="utf-8")
            core = AudioSensorCore(settings=Settings(audio_ears_config_path=path))

            status = core.status_text()

            self.assertIn("links=Microfoon (USBAudio1.0) kanaal 0", status)
            self.assertIn("rechts=Microfoon (USBAudio1.0) kanaal 1", status)


if __name__ == "__main__":
    unittest.main()
