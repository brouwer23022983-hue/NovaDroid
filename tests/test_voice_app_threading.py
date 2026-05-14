from __future__ import annotations

import queue
import threading
import time
import unittest
from types import MethodType

from Nova_ai.voice_app import NovaVoiceApp


class VoiceAppThreadingTests(unittest.TestCase):
    def test_answer_queue_is_processed_by_reply_worker(self) -> None:
        app = NovaVoiceApp.__new__(NovaVoiceApp)
        app.reply_queue = queue.Queue()
        app.stop_event = threading.Event()
        app.reply_lock = threading.Lock()
        handled: list[tuple[str, str]] = []
        activities: list[tuple[str, str]] = []

        def answer_and_speak(self: NovaVoiceApp, user_text: str, source: str) -> None:
            handled.append((user_text, source))

        def activity(self: NovaVoiceApp, source: str, message: str) -> None:
            activities.append((source, message))

        app._answer_and_speak = MethodType(answer_and_speak, app)
        app._activity = MethodType(activity, app)

        worker = threading.Thread(target=app._reply_loop, daemon=True)
        worker.start()
        app._enqueue_answer("  hallo   nova  ", "spraak")

        deadline = time.monotonic() + 2.0
        while not handled and time.monotonic() < deadline:
            time.sleep(0.02)

        app.stop_event.set()
        app.reply_queue.put(None)
        worker.join(timeout=2.0)

        self.assertEqual(handled, [("hallo nova", "spraak")])
        self.assertTrue(any("queued" in message for _source, message in activities))


if __name__ == "__main__":
    unittest.main()
