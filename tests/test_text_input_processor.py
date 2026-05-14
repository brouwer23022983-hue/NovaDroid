from __future__ import annotations

import unittest

from Nova_ai.config import Settings
from Nova_ai.text_input_processor import build_text_input_processor


class TextInputProcessorTests(unittest.TestCase):
    def test_typed_text_becomes_direct_request_event(self) -> None:
        processor = build_text_input_processor(Settings())

        result = processor.process_text("Bekijk je code")

        self.assertEqual(result.event.source, "text")
        self.assertEqual(result.event.kind, "typed_request")
        self.assertIn("request", result.event.tags)
        self.assertIn("project", result.event.tags)
        self.assertIn("code", result.event.tags)
        self.assertGreaterEqual(result.event.salience, 0.70)

    def test_empty_text_is_disabled(self) -> None:
        processor = build_text_input_processor(Settings())

        result = processor.process_text("   ")

        self.assertFalse(result.event.enabled)
        self.assertEqual(result.reason, "leeg")


if __name__ == "__main__":
    unittest.main()
