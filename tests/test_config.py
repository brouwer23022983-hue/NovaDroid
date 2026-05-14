from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Nova_ai.config import (
    Settings,
    _fallback_provider_from_env,
    _provider_from_env,
    _teacher_provider_from_env,
)
from Nova_ai.providers import (
    FallbackProvider,
    LocalLlamaServerProvider,
    OpenAIProvider,
    build_provider,
)


class ConfigTests(unittest.TestCase):
    def test_provider_prefers_explicit_env(self) -> None:
        with patch.dict(os.environ, {"NOVA_PROVIDER": "mock"}, clear=True):
            self.assertEqual(_provider_from_env(), "mock")

    def test_provider_defaults_to_local_when_model_files_exist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            exe = root / "llama-cli.exe"
            model = root / "nova.gguf"
            exe.write_text("", encoding="utf-8")
            model.write_text("", encoding="utf-8")

            with patch.dict(
                os.environ,
                {
                    "NOVA_LOCAL_MODEL_EXE": str(exe),
                    "NOVA_LOCAL_MODEL_PATH": str(model),
                    "OPENAI_API_KEY": "test-key",
                },
                clear=True,
            ):
                self.assertEqual(_provider_from_env(), "local")

    def test_provider_uses_openai_only_without_local_model(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-key",
                "NOVA_LOCAL_MODEL_EXE": "missing-llama.exe",
                "NOVA_LOCAL_MODEL_PATH": "missing-model.gguf",
            },
            clear=True,
            ):
                self.assertEqual(_provider_from_env(), "openai")

    def test_build_provider_accepts_local_server(self) -> None:
        provider = build_provider(Settings(provider="local_server"))

        self.assertIsInstance(provider, LocalLlamaServerProvider)

    def test_build_provider_wraps_openai_with_local_fallback(self) -> None:
        provider = build_provider(
            Settings(provider="openai", fallback_provider="local_server")
        )

        self.assertIsInstance(provider, FallbackProvider)

    def test_fallback_provider_can_be_disabled(self) -> None:
        with patch.dict(os.environ, {"NOVA_FALLBACK_PROVIDER": "none"}, clear=True):
            self.assertEqual(_fallback_provider_from_env(), "")

    def test_teacher_provider_prefers_local_model_over_openai_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            exe = root / "llama-cli.exe"
            model = root / "nova.gguf"
            exe.write_text("", encoding="utf-8")
            model.write_text("", encoding="utf-8")

            with patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "test-key",
                    "NOVA_LOCAL_MODEL_EXE": str(exe),
                    "NOVA_LOCAL_MODEL_PATH": str(model),
                },
                clear=True,
            ):
                self.assertEqual(_teacher_provider_from_env(), "local")

    def test_teacher_provider_uses_explicit_local_server(self) -> None:
        with patch.dict(os.environ, {"NOVA_PROVIDER": "local_server"}, clear=True):
            self.assertEqual(_teacher_provider_from_env(), "local_server")

    def test_build_provider_keeps_openai_direct_without_fallback(self) -> None:
        provider = build_provider(Settings(provider="openai", fallback_provider=""))

        self.assertIsInstance(provider, OpenAIProvider)

    def test_subconscious_settings_from_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NOVA_SUBCONSCIOUS_AUDIO_ENABLED": "false",
                "NOVA_AUDIO_PATTERN_MEMORY_ENABLED": "false",
                "NOVA_AUDIO_PATTERN_MEMORY_PATH": "data/test_audio_patterns.json",
                "NOVA_AUDIO_PATTERN_MATCH_THRESHOLD": "0.66",
                "NOVA_AUDIO_PATTERN_MAX_PATTERNS": "33",
                "NOVA_VISION_DRIVER": "json",
                "NOVA_VISION_STATE_PATH": "data/test_vision.json",
                "NOVA_VISION_CAMERA_INDEX": "2",
                "NOVA_VISION_CAMERA_BACKEND": "msmf",
                "NOVA_VISION_CAMERA_FOURCC": "YUY2",
                "NOVA_VISION_CAMERA_WIDTH": "800",
                "NOVA_VISION_CAMERA_HEIGHT": "600",
                "NOVA_VISION_CAMERA_FLIP_HORIZONTAL": "false",
                "NOVA_VISION_CAMERA_PROBE_COUNT": "4",
                "NOVA_VISION_LIVE_ENABLED": "true",
                "NOVA_VISION_SKELETON_OVERLAY_ENABLED": "true",
                "NOVA_VISION_LIVE_STATE_PATH": "data/test_vision_live.json",
                "NOVA_VISION_PATTERN_MEMORY_PATH": "data/test_visual_patterns.json",
                "NOVA_EYE_STATE_PATH": "data/test_eye_state.json",
                "NOVA_EYE_PATTERN_MEMORY_PATH": "data/test_eye_patterns.json",
                "NOVA_VISION_LIVE_INTERVAL_SECONDS": "0.1",
                "NOVA_VISION_LIVE_STATE_INTERVAL_SECONDS": "0.25",
                "NOVA_VISION_LIVE_ACTIVITY_INTERVAL_SECONDS": "1.75",
                "NOVA_VISION_PATTERN_LEARNING_RATE": "0.2",
                "NOVA_VISION_PATTERN_MATCH_THRESHOLD": "0.3",
                "NOVA_VISION_MAX_PATTERNS": "9",
                "NOVA_VISUAL_CORTEX_STATE_PATH": "data/test_visual_cortex.json",
                "NOVA_WORLD_MODEL_STATE_PATH": "data/test_world_model.json",
                "NOVA_SENSORIUM_STATE_PATH": "data/test_sensorium.json",
                "NOVA_SENSORIUM_STATE_INTERVAL_SECONDS": "1.25",
                "NOVA_SENSORIUM_TICK_ENABLED": "false",
                "NOVA_SENSORIUM_TICK_SECONDS": "0.2",
                "NOVA_LIVE_STREAM_ENABLED": "false",
                "NOVA_LIVE_STREAM_STATE_PATH": "data/test_live_stream.json",
                "NOVA_LIVE_STREAM_STATE_INTERVAL_SECONDS": "1.5",
                "NOVA_LIVE_STREAM_MAX_SIGNALS": "55",
                "NOVA_LIVE_STREAM_MAX_INTENTS": "21",
                "NOVA_LIVE_STREAM_INTENT_THRESHOLD": "0.67",
                "NOVA_WEB_LEARNING_ENABLED": "false",
                "NOVA_WEB_LEARNING_AUTONOMY_ENABLED": "false",
                "NOVA_WEB_LEARNING_STATE_PATH": "data/test_web_learning.json",
                "NOVA_WEB_LEARNING_SOURCE": "wikipedia",
                "NOVA_WEB_LEARNING_LANGUAGE": "nl",
                "NOVA_WEB_LEARNING_COOLDOWN_SECONDS": "123.5",
                "NOVA_WEB_LEARNING_SCAN_INTERVAL_SECONDS": "7.5",
                "NOVA_WEB_LEARNING_TIMEOUT_SECONDS": "5",
                "NOVA_WEB_LEARNING_MIN_CONFIDENCE": "0.61",
                "NOVA_WEB_LEARNING_MAX_SUMMARY_CHARS": "321",
                "NOVA_CHATGPT_BRIDGE_ENABLED": "false",
                "NOVA_CHATGPT_BRIDGE_STATE_PATH": "data/test_chatgpt_bridge.json",
                "NOVA_CHATGPT_BRIDGE_URL": "https://chatgpt.com/c/test",
                "NOVA_CHATGPT_BRIDGE_DRIVER": "chrome_manual",
                "NOVA_CHATGPT_BRIDGE_PREFIX": "Ik ben Nova core, en ik heb een vraag.",
                "NOVA_CHATGPT_BRIDGE_MIN_WAIT_SECONDS": "31.5",
                "NOVA_CHATGPT_BRIDGE_AUTO_OPEN": "false",
                "NOVA_CHATGPT_BRIDGE_AUTO_CLIPBOARD": "false",
                "NOVA_CHATGPT_BRIDGE_MAX_CONTEXT_CHARS": "432",
                "NOVA_SENSOR_MAP_PATH": "data/test_sensor_map.json",
                "NOVA_HUMAN_FUNCTION_MAP_PATH": "data/test_human_functions.json",
                "NOVA_BODY_PROFILE_PATH": "data/test_body_profile.json",
                "NOVA_FEELING_STATE_PATH": "data/test_feeling.json",
                "NOVA_BODY_RUNTIME_STATE_PATH": "data/test_body_runtime.json",
                "NOVA_BODY_INPUT_DRIVER": "json",
                "NOVA_BODY_INPUT_STATE_PATH": "data/test_body_input.json",
                "NOVA_BODY_BRIDGE_DRIVER": "serial_json",
                "NOVA_BODY_BRIDGE_SERIAL_PORT": "COM9",
                "NOVA_BODY_BRIDGE_SERIAL_BAUD": "57600",
                "NOVA_BODY_BRIDGE_TIMEOUT_SECONDS": "1.5",
                "NOVA_REFLEX_OUTPUT_PATH": "data/test_reflex.json",
                "NOVA_MOTION_OUTPUT_PATH": "data/test_motion.json",
                "NOVA_ANDROID_BRAIN_STATE_PATH": "data/test_android_brain.json",
                "NOVA_NEURO_ANATOMY_STATE_PATH": "data/test_neuro_anatomy.json",
                "NOVA_INPUT_REGULATOR_ENABLED": "false",
                "NOVA_PERCEPTION_BUS_MAX_EVENTS": "123",
                "NOVA_CONSCIOUS_WORKSPACE_ENABLED": "false",
                "NOVA_CONSCIOUS_WORKSPACE_STATE_PATH": "data/test_workspace.json",
                "NOVA_CONSCIOUS_WORKSPACE_TICK_SECONDS": "0.4",
                "NOVA_CONSCIOUS_WORKSPACE_SALIENCE_THRESHOLD": "0.33",
                "NOVA_CONSCIOUS_WORKSPACE_MAX_EVENTS": "44",
                "NOVA_CONSCIOUS_WORKSPACE_MAX_FOCUS": "6",
                "NOVA_NEURO_BRAIN_ENABLED": "false",
                "NOVA_NEURO_STATE_PATH": "data/test_neuro.json",
                "NOVA_NEURAL_CORE_ENABLED": "false",
                "NOVA_NEURAL_STATE_PATH": "data/test_neural.json",
                "NOVA_NEURAL_LEARNING_RATE": "0.08",
                "NOVA_NEURAL_DECAY": "0.25",
                "NOVA_NEURAL_MAX_CONCEPTS": "42",
                "NOVA_COGNITIVE_CORE_ENABLED": "false",
                "NOVA_COGNITIVE_STATE_PATH": "data/test_cognitive.json",
                "NOVA_COGNITIVE_WEIGHTS_PATH": "data/test_cognitive_weights.json",
                "NOVA_COGNITIVE_TRAINING_LOG_PATH": "data/test_cognitive_training.jsonl",
                "NOVA_COGNITIVE_LEARNING_RATE": "0.09",
                "NOVA_COGNITIVE_MAX_WORKING_ITEMS": "5",
                "NOVA_DRIVE_VALUE_ENABLED": "false",
                "NOVA_DRIVE_VALUE_STATE_PATH": "data/test_drive_value.json",
                "NOVA_AWARENESS_CORE_ENABLED": "false",
                "NOVA_AWARENESS_STATE_PATH": "data/test_awareness.json",
                "NOVA_AWARENESS_JOURNAL_PATH": "data/test_awareness.jsonl",
                "NOVA_AWARENESS_SEED_PATH": "data/test_seed.yaml",
                "NOVA_SENSOR_ARRAY_ENABLED": "true",
                "NOVA_SENSOR_ARRAY_DRIVER": "json",
                "NOVA_SENSOR_ARRAY_STATE_PATH": "data/test_sensor_array.json",
                "NOVA_SYSTEM_TEST_COMMAND": "python -m pytest tests",
                "NOVA_SYSTEM_TEST_TIMEOUT_SECONDS": "321",
                "NOVA_SUBCONSCIOUS_PATH": "data/test_sub.jsonl",
                "NOVA_SUBCONSCIOUS_MAX_OBSERVATIONS": "12",
                "NOVA_SUBCONSCIOUS_CONTEXT_LIMIT": "3",
                "NOVA_SUBCONSCIOUS_MIN_CHARS": "9",
                "NOVA_LOCAL_GPU_LAYERS": "20",
            },
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertEqual(settings.local_gpu_layers, 20)
        self.assertEqual(settings.vision_driver, "json")
        self.assertEqual(settings.vision_state_path, Path("data/test_vision.json"))
        self.assertEqual(settings.vision_camera_index, 2)
        self.assertEqual(settings.vision_camera_backend, "msmf")
        self.assertEqual(settings.vision_camera_fourcc, "YUY2")
        self.assertEqual(settings.vision_camera_width, 800)
        self.assertEqual(settings.vision_camera_height, 600)
        self.assertFalse(settings.vision_camera_flip_horizontal)
        self.assertEqual(settings.vision_camera_probe_count, 4)
        self.assertTrue(settings.vision_live_enabled)
        self.assertTrue(settings.vision_skeleton_overlay_enabled)
        self.assertEqual(settings.vision_live_state_path, Path("data/test_vision_live.json"))
        self.assertEqual(settings.vision_pattern_memory_path, Path("data/test_visual_patterns.json"))
        self.assertEqual(settings.eye_state_path, Path("data/test_eye_state.json"))
        self.assertEqual(settings.eye_pattern_memory_path, Path("data/test_eye_patterns.json"))
        self.assertEqual(settings.vision_live_interval_seconds, 0.1)
        self.assertEqual(settings.vision_live_state_interval_seconds, 0.25)
        self.assertEqual(settings.vision_live_activity_interval_seconds, 1.75)
        self.assertEqual(settings.vision_pattern_learning_rate, 0.2)
        self.assertEqual(settings.vision_pattern_match_threshold, 0.3)
        self.assertEqual(settings.vision_max_patterns, 9)
        self.assertEqual(settings.visual_cortex_state_path, Path("data/test_visual_cortex.json"))
        self.assertEqual(settings.world_model_state_path, Path("data/test_world_model.json"))
        self.assertEqual(settings.sensorium_state_path, Path("data/test_sensorium.json"))
        self.assertEqual(settings.sensorium_state_interval_seconds, 1.25)
        self.assertFalse(settings.sensorium_tick_enabled)
        self.assertEqual(settings.sensorium_tick_seconds, 0.2)
        self.assertFalse(settings.live_stream_enabled)
        self.assertEqual(settings.live_stream_state_path, Path("data/test_live_stream.json"))
        self.assertEqual(settings.live_stream_state_interval_seconds, 1.5)
        self.assertEqual(settings.live_stream_max_signals, 55)
        self.assertEqual(settings.live_stream_max_intents, 21)
        self.assertEqual(settings.live_stream_intent_threshold, 0.67)
        self.assertFalse(settings.web_learning_enabled)
        self.assertFalse(settings.web_learning_autonomy_enabled)
        self.assertEqual(settings.web_learning_state_path, Path("data/test_web_learning.json"))
        self.assertEqual(settings.web_learning_source, "wikipedia")
        self.assertEqual(settings.web_learning_language, "nl")
        self.assertEqual(settings.web_learning_cooldown_seconds, 123.5)
        self.assertEqual(settings.web_learning_scan_interval_seconds, 7.5)
        self.assertEqual(settings.web_learning_timeout_seconds, 5)
        self.assertEqual(settings.web_learning_min_confidence, 0.61)
        self.assertEqual(settings.web_learning_max_summary_chars, 321)
        self.assertFalse(settings.chatgpt_bridge_enabled)
        self.assertEqual(settings.chatgpt_bridge_state_path, Path("data/test_chatgpt_bridge.json"))
        self.assertEqual(settings.chatgpt_bridge_url, "https://chatgpt.com/c/test")
        self.assertEqual(settings.chatgpt_bridge_driver, "chrome_manual")
        self.assertEqual(settings.chatgpt_bridge_prefix, "Ik ben Nova core, en ik heb een vraag.")
        self.assertEqual(settings.chatgpt_bridge_min_wait_seconds, 31.5)
        self.assertFalse(settings.chatgpt_bridge_auto_open)
        self.assertFalse(settings.chatgpt_bridge_auto_clipboard)
        self.assertEqual(settings.chatgpt_bridge_max_context_chars, 432)
        self.assertEqual(settings.sensor_map_path, Path("data/test_sensor_map.json"))
        self.assertEqual(settings.human_function_map_path, Path("data/test_human_functions.json"))
        self.assertEqual(settings.body_profile_path, Path("data/test_body_profile.json"))
        self.assertEqual(settings.feeling_state_path, Path("data/test_feeling.json"))
        self.assertEqual(settings.body_runtime_state_path, Path("data/test_body_runtime.json"))
        self.assertEqual(settings.body_input_driver, "json")
        self.assertEqual(settings.body_input_state_path, Path("data/test_body_input.json"))
        self.assertEqual(settings.body_bridge_driver, "serial_json")
        self.assertEqual(settings.body_bridge_serial_port, "COM9")
        self.assertEqual(settings.body_bridge_serial_baud, 57600)
        self.assertEqual(settings.body_bridge_timeout_seconds, 1.5)
        self.assertEqual(settings.reflex_output_path, Path("data/test_reflex.json"))
        self.assertEqual(settings.motion_output_path, Path("data/test_motion.json"))
        self.assertEqual(settings.android_brain_state_path, Path("data/test_android_brain.json"))
        self.assertEqual(settings.neuro_anatomy_state_path, Path("data/test_neuro_anatomy.json"))
        self.assertFalse(settings.input_regulator_enabled)
        self.assertEqual(settings.perception_bus_max_events, 123)
        self.assertFalse(settings.conscious_workspace_enabled)
        self.assertEqual(settings.conscious_workspace_state_path, Path("data/test_workspace.json"))
        self.assertEqual(settings.conscious_workspace_tick_seconds, 0.4)
        self.assertEqual(settings.conscious_workspace_salience_threshold, 0.33)
        self.assertEqual(settings.conscious_workspace_max_events, 44)
        self.assertEqual(settings.conscious_workspace_max_focus, 6)
        self.assertFalse(settings.neuro_brain_enabled)
        self.assertEqual(settings.neuro_state_path, Path("data/test_neuro.json"))
        self.assertFalse(settings.neural_core_enabled)
        self.assertEqual(settings.neural_state_path, Path("data/test_neural.json"))
        self.assertEqual(settings.neural_learning_rate, 0.08)
        self.assertEqual(settings.neural_decay, 0.25)
        self.assertEqual(settings.neural_max_concepts, 42)
        self.assertFalse(settings.cognitive_core_enabled)
        self.assertEqual(settings.cognitive_state_path, Path("data/test_cognitive.json"))
        self.assertEqual(settings.cognitive_weights_path, Path("data/test_cognitive_weights.json"))
        self.assertEqual(settings.cognitive_training_log_path, Path("data/test_cognitive_training.jsonl"))
        self.assertEqual(settings.cognitive_learning_rate, 0.09)
        self.assertEqual(settings.cognitive_max_working_items, 5)
        self.assertFalse(settings.drive_value_enabled)
        self.assertEqual(settings.drive_value_state_path, Path("data/test_drive_value.json"))
        self.assertFalse(settings.awareness_core_enabled)
        self.assertEqual(settings.awareness_state_path, Path("data/test_awareness.json"))
        self.assertEqual(settings.awareness_journal_path, Path("data/test_awareness.jsonl"))
        self.assertEqual(settings.awareness_seed_path, Path("data/test_seed.yaml"))
        self.assertTrue(settings.sensor_array_enabled)
        self.assertEqual(settings.sensor_array_driver, "json")
        self.assertEqual(settings.sensor_array_state_path, Path("data/test_sensor_array.json"))
        self.assertEqual(settings.system_test_command, "python -m pytest tests")
        self.assertEqual(settings.system_test_timeout_seconds, 321)
        self.assertFalse(settings.subconscious_audio_enabled)
        self.assertFalse(settings.audio_pattern_memory_enabled)
        self.assertEqual(settings.audio_pattern_memory_path, Path("data/test_audio_patterns.json"))
        self.assertEqual(settings.audio_pattern_match_threshold, 0.66)
        self.assertEqual(settings.audio_pattern_max_patterns, 33)
        self.assertEqual(settings.subconscious_path, Path("data/test_sub.jsonl"))
        self.assertEqual(settings.subconscious_max_observations, 12)
        self.assertEqual(settings.subconscious_context_limit, 3)
        self.assertEqual(settings.subconscious_min_chars, 9)

    def test_thought_settings_from_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NOVA_THOUGHTS_ENABLED": "false",
                "NOVA_THOUGHTS_PATH": "data/test_thoughts.jsonl",
                "NOVA_THOUGHT_TICK_SECONDS": "2.5",
                "NOVA_THOUGHT_MAX_ENTRIES": "11",
                "NOVA_THOUGHT_CONTEXT_LIMIT": "2",
                "NOVA_LLM_COGNITION_ENABLED": "true",
                "NOVA_LLM_COGNITION_PATH": "data/test_llm_cognition.jsonl",
                "NOVA_LLM_COGNITION_MAX_ENTRIES": "22",
                "NOVA_LLM_COGNITION_MAX_OUTPUT_TOKENS": "33",
                "NOVA_LLM_COGNITION_RETRY_SECONDS": "1.5",
                "NOVA_LLM_COGNITION_INTERVAL_SECONDS": "7.5",
                "NOVA_LLM_COGNITION_USER_PAUSE_SECONDS": "6.25",
                "NOVA_LLM_COGNITION_TIMEOUT_SECONDS": "19",
                "NOVA_PRESENCE_ENABLED": "false",
                "NOVA_PRESENCE_PATH": "data/test_presence.jsonl",
                "NOVA_PRESENCE_TICK_SECONDS": "3.5",
                "NOVA_PRESENCE_INPUT_WAIT_SECONDS": "1.25",
                "NOVA_PRESENCE_MAX_ENTRIES": "13",
                "NOVA_PRESENCE_CONTEXT_LIMIT": "4",
                "NOVA_PRESENCE_AUTONOMY_LEVEL": "observe",
                "NOVA_AUTONOMY_ENABLED": "false",
                "NOVA_AUTONOMY_PATH": "data/test_autonomy.jsonl",
                "NOVA_AUTONOMY_TICK_SECONDS": "4.5",
                "NOVA_AUTONOMY_MIN_INITIATIVE": "0.55",
                "NOVA_AUTONOMY_COOLDOWN_SECONDS": "12.5",
                "NOVA_AUTONOMY_MAX_ENTRIES": "17",
            },
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertFalse(settings.thoughts_enabled)
        self.assertEqual(settings.thoughts_path, Path("data/test_thoughts.jsonl"))
        self.assertEqual(settings.thoughts_tick_seconds, 2.5)
        self.assertEqual(settings.thoughts_max_entries, 11)
        self.assertEqual(settings.thoughts_context_limit, 2)
        self.assertTrue(settings.llm_cognition_enabled)
        self.assertEqual(settings.llm_cognition_path, Path("data/test_llm_cognition.jsonl"))
        self.assertEqual(settings.llm_cognition_max_entries, 22)
        self.assertEqual(settings.llm_cognition_max_output_tokens, 33)
        self.assertEqual(settings.llm_cognition_retry_seconds, 1.5)
        self.assertEqual(settings.llm_cognition_interval_seconds, 7.5)
        self.assertEqual(settings.llm_cognition_user_pause_seconds, 6.25)
        self.assertEqual(settings.llm_cognition_timeout_seconds, 19)
        self.assertFalse(settings.presence_enabled)
        self.assertEqual(settings.presence_path, Path("data/test_presence.jsonl"))
        self.assertEqual(settings.presence_tick_seconds, 3.5)
        self.assertEqual(settings.presence_input_wait_seconds, 1.25)
        self.assertEqual(settings.presence_max_entries, 13)
        self.assertEqual(settings.presence_context_limit, 4)
        self.assertEqual(settings.presence_autonomy_level, "observe")
        self.assertFalse(settings.autonomy_enabled)
        self.assertEqual(settings.autonomy_path, Path("data/test_autonomy.jsonl"))
        self.assertEqual(settings.autonomy_tick_seconds, 4.5)
        self.assertEqual(settings.autonomy_min_initiative, 0.55)
        self.assertEqual(settings.autonomy_cooldown_seconds, 12.5)
        self.assertEqual(settings.autonomy_max_entries, 17)

    def test_sleep_settings_from_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NOVA_SLEEP_ENABLED": "false",
                "NOVA_SLEEP_STATE_PATH": "data/test_sleep.json",
                "NOVA_SLEEP_LOG_PATH": "data/test_sleep.jsonl",
                "NOVA_SLEEP_LAYERS_STATE_PATH": "data/test_sleep_layers.json",
                "NOVA_SLEEP_DREAM_ENABLED": "false",
                "NOVA_SLEEP_DREAM_STATE_PATH": "data/test_sleep_dream.json",
                "NOVA_SLEEP_DREAM_MAX_FRAMES": "6",
                "NOVA_SLEEP_TICK_SECONDS": "120",
                "NOVA_SLEEP_MESSAGE_LIMIT": "25",
                "NOVA_SLEEP_MAX_LOG_ENTRIES": "33",
            },
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertFalse(settings.sleep_enabled)
        self.assertEqual(settings.sleep_state_path, Path("data/test_sleep.json"))
        self.assertEqual(settings.sleep_log_path, Path("data/test_sleep.jsonl"))
        self.assertEqual(settings.sleep_layers_state_path, Path("data/test_sleep_layers.json"))
        self.assertFalse(settings.sleep_dream_enabled)
        self.assertEqual(settings.sleep_dream_state_path, Path("data/test_sleep_dream.json"))
        self.assertEqual(settings.sleep_dream_max_frames, 6)
        self.assertEqual(settings.sleep_tick_seconds, 120.0)
        self.assertEqual(settings.sleep_message_limit, 25)
        self.assertEqual(settings.sleep_max_log_entries, 33)

    def test_teacher_settings_from_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NOVA_TEACHER_ENABLED": "true",
                "NOVA_TEACHER_PROVIDER": "mock",
                "NOVA_TEACHER_FALLBACK_PROVIDER": "none",
                "NOVA_TEACHER_MODEL": "gpt-test",
                "NOVA_TEACHER_QUEUE_PATH": "data/test_teacher_queue.jsonl",
                "NOVA_TEACHER_LESSONS_PATH": "data/test_teacher_lessons.jsonl",
                "NOVA_TEACHER_STATE_PATH": "data/test_teacher_state.json",
                "NOVA_TEACHER_SYSTEM_PROMPT_PATH": "data/test_teacher_prompt.txt",
                "NOVA_TEACHER_POLL_SECONDS": "7.5",
                "NOVA_TEACHER_MAX_ITEMS_PER_RUN": "4",
                "NOVA_TEACHER_CONTEXT_LIMIT": "5",
                "NOVA_TEACHER_MAX_OUTPUT_TOKENS": "700",
                "NOVA_TEACHER_AUTONOMY_ENABLED": "false",
                "NOVA_TEACHER_AUTONOMY_INTERVAL_SECONDS": "90",
                "NOVA_TEACHER_CURRICULUM_ENABLED": "false",
                "NOVA_TEACHER_CURRICULUM_PATH": "data/test_curriculum.json",
                "NOVA_TEACHER_CURRICULUM_STATE_PATH": "data/test_school_state.json",
                "NOVA_TEACHER_CURRICULUM_PASSES_PER_UNIT": "3",
                "NOVA_TEACHER_ROOM_ENABLED": "false",
                "NOVA_TEACHER_ROOM_IDLE_SECONDS": "12.5",
                "NOVA_TEACHER_ROOM_MAX_ROUNDS": "4",
            },
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertTrue(settings.teacher_enabled)
        self.assertEqual(settings.teacher_provider, "mock")
        self.assertEqual(settings.teacher_fallback_provider, "")
        self.assertEqual(settings.teacher_model, "gpt-test")
        self.assertEqual(settings.teacher_queue_path, Path("data/test_teacher_queue.jsonl"))
        self.assertEqual(settings.teacher_lessons_path, Path("data/test_teacher_lessons.jsonl"))
        self.assertEqual(settings.teacher_state_path, Path("data/test_teacher_state.json"))
        self.assertEqual(settings.teacher_system_prompt_path, Path("data/test_teacher_prompt.txt"))
        self.assertEqual(settings.teacher_poll_seconds, 7.5)
        self.assertEqual(settings.teacher_max_items_per_run, 4)
        self.assertEqual(settings.teacher_context_limit, 5)
        self.assertEqual(settings.teacher_max_output_tokens, 700)
        self.assertFalse(settings.teacher_autonomy_enabled)
        self.assertEqual(settings.teacher_autonomy_interval_seconds, 90.0)
        self.assertFalse(settings.teacher_curriculum_enabled)
        self.assertEqual(settings.teacher_curriculum_path, Path("data/test_curriculum.json"))
        self.assertEqual(settings.teacher_curriculum_state_path, Path("data/test_school_state.json"))
        self.assertEqual(settings.teacher_curriculum_passes_per_unit, 3)
        self.assertFalse(settings.teacher_room_enabled)
        self.assertEqual(settings.teacher_room_idle_seconds, 12.5)
        self.assertEqual(settings.teacher_room_max_rounds, 4)


if __name__ == "__main__":
    unittest.main()
