from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_env_file(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _int_from_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _float_from_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _bool_from_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "ja", "on"}


def _provider_from_env() -> str:
    provider = os.environ.get("NOVA_PROVIDER") or os.environ.get("COBRO_PROVIDER")
    if provider:
        return provider.lower()

    local_model_exe = Path(
        os.environ.get("NOVA_LOCAL_MODEL_EXE", "tools/llama.cpp/llama-cli.exe")
    )
    local_model_path = Path(
        os.environ.get(
            "NOVA_LOCAL_MODEL_PATH",
            "models/GEITje-7B-ultra-sft.Q4_K_M.gguf",
        )
    )
    if local_model_exe.exists() and local_model_path.exists():
        return "local"

    if os.environ.get("OPENAI_API_KEY"):
        return "openai"

    return "mock"


def _local_model_available_from_env() -> bool:
    local_model_exe = Path(
        os.environ.get("NOVA_LOCAL_MODEL_EXE", "tools/llama.cpp/llama-cli.exe")
    )
    local_model_path = Path(
        os.environ.get(
            "NOVA_LOCAL_MODEL_PATH",
            "models/GEITje-7B-ultra-sft.Q4_K_M.gguf",
        )
    )
    return local_model_exe.exists() and local_model_path.exists()


def _fallback_provider_from_env() -> str:
    value = os.environ.get("NOVA_FALLBACK_PROVIDER", "local_server").strip().lower()
    if value in {"", "none", "off", "false", "no", "nee", "uit", "disabled"}:
        return ""
    return value


def _teacher_provider_from_env() -> str:
    value = os.environ.get("NOVA_TEACHER_PROVIDER")
    if value:
        return value.strip().lower()
    runtime_provider = (
        os.environ.get("NOVA_PROVIDER") or os.environ.get("COBRO_PROVIDER") or ""
    ).strip().lower()
    if runtime_provider in {"local_server", "llama-server", "server"}:
        return runtime_provider
    if runtime_provider in {"local", "llama", "llama.cpp"}:
        return runtime_provider
    if _local_model_available_from_env():
        return "local"
    return "openai" if os.environ.get("OPENAI_API_KEY") else "mock"


def _teacher_fallback_provider_from_env() -> str:
    value = os.environ.get("NOVA_TEACHER_FALLBACK_PROVIDER", "").strip().lower()
    if value in {"", "none", "off", "false", "no", "nee", "uit", "disabled"}:
        return ""
    return value


@dataclass(frozen=True)
class Settings:
    bot_name: str = "Nova"
    provider: str = "mock"
    fallback_provider: str = "local_server"
    openai_model: str = "gpt-5.2"
    local_model_exe: Path = Path("tools/llama.cpp/llama-cli.exe")
    local_model_path: Path = Path("models/GEITje-7B-ultra-sft.Q4_K_M.gguf")
    local_context_tokens: int = 1024
    local_threads: int = 8
    local_threads_batch: int = 8
    local_batch_size: int = 64
    local_ubatch_size: int = 64
    local_gpu_layers: int = 0
    local_timeout_seconds: int = 180
    local_temperature: float = 0.35
    local_server_url: str = "http://127.0.0.1:8091"
    local_prompt_format: str = "auto"
    memory_path: Path = Path("data/nova_memory.sqlite3")
    max_output_tokens: int = 128
    reasoning_effort: str = "medium"
    robot_driver: str = "simulated"
    robot_state_path: Path = Path("data/nova_robot_state.json")
    robot_max_speed_percent: int = 40
    robot_motion_enabled: bool = False
    system_root_path: Path = Path(".")
    system_notes_path: Path = Path("data/nova_system_notes.log")
    system_full_access: bool = False
    system_project_write: bool = False
    system_audit_path: Path = Path("data/nova_system_audit.log")
    system_test_command: str = ""
    system_test_timeout_seconds: int = 180
    audio_ears_config_path: Path = Path("data/nova_audio_ears.json")
    audio_pattern_memory_enabled: bool = True
    audio_pattern_memory_path: Path = Path("data/nova_audio_patterns.json")
    audio_pattern_match_threshold: float = 0.72
    audio_pattern_max_patterns: int = 256
    vision_driver: str = "simulated"
    vision_state_path: Path = Path("data/nova_vision_state.json")
    vision_camera_index: int = 0
    vision_camera_backend: str = "dshow"
    vision_camera_fourcc: str = "MJPG"
    vision_camera_width: int = 640
    vision_camera_height: int = 480
    vision_camera_fps: float = 30.0
    vision_camera_flip_horizontal: bool = True
    vision_camera_probe_count: int = 6
    vision_live_enabled: bool = False
    vision_skeleton_overlay_enabled: bool = False
    vision_live_state_path: Path = Path("data/nova_vision_live_state.json")
    vision_pattern_memory_path: Path = Path("data/nova_visual_patterns.json")
    eye_state_path: Path = Path("data/nova_eye_state.json")
    eye_pattern_memory_path: Path = Path("data/nova_eye_patterns.json")
    vision_live_interval_seconds: float = 1.0 / 30.0
    vision_analysis_fps: float = 8.0
    vision_live_state_interval_seconds: float = 0.5
    vision_live_activity_interval_seconds: float = 2.0
    vision_pattern_learning_rate: float = 0.15
    vision_pattern_match_threshold: float = 0.22
    vision_max_patterns: int = 128
    visual_cortex_state_path: Path = Path("data/nova_visual_cortex_state.json")
    world_model_state_path: Path = Path("data/nova_world_model_state.json")
    sensorium_state_path: Path = Path("data/nova_sensorium_state.json")
    sensorium_state_interval_seconds: float = 1.0
    sensorium_tick_enabled: bool = True
    sensorium_tick_seconds: float = 0.1
    live_stream_enabled: bool = True
    live_stream_state_path: Path = Path("data/nova_live_stream_state.json")
    live_stream_state_interval_seconds: float = 1.0
    live_stream_max_signals: int = 256
    live_stream_max_intents: int = 128
    live_stream_intent_threshold: float = 0.58
    web_learning_enabled: bool = True
    web_learning_autonomy_enabled: bool = True
    web_learning_state_path: Path = Path("data/nova_web_learning_state.json")
    web_learning_source: str = "wikipedia"
    web_learning_language: str = "nl"
    web_learning_cooldown_seconds: float = 3600.0
    web_learning_scan_interval_seconds: float = 20.0
    web_learning_timeout_seconds: int = 8
    web_learning_min_confidence: float = 0.50
    web_learning_max_summary_chars: int = 700
    chatgpt_bridge_enabled: bool = True
    chatgpt_bridge_state_path: Path = Path("data/nova_chatgpt_bridge.json")
    chatgpt_bridge_url: str = ""
    chatgpt_bridge_driver: str = "chrome_manual"
    chatgpt_bridge_prefix: str = "Ik ben Nova core, en ik heb een vraag."
    chatgpt_bridge_min_wait_seconds: float = 30.0
    chatgpt_bridge_auto_open: bool = True
    chatgpt_bridge_auto_clipboard: bool = True
    chatgpt_bridge_max_context_chars: int = 900
    sensor_map_path: Path = Path("data/nova_sensor_map.json")
    human_function_map_path: Path = Path("data/nova_human_function_map.json")
    body_profile_path: Path = Path("data/nova_body_profile.json")
    feeling_state_path: Path = Path("data/nova_feeling_state.json")
    body_runtime_state_path: Path = Path("data/nova_body_runtime_state.json")
    body_input_driver: str = "simulated"
    body_input_state_path: Path = Path("data/nova_body_input.json")
    body_bridge_driver: str = "simulated"
    body_bridge_serial_port: str = ""
    body_bridge_serial_baud: int = 115200
    body_bridge_timeout_seconds: float = 2.0
    reflex_output_path: Path = Path("data/nova_reflex_output.json")
    motion_output_path: Path = Path("data/nova_motion_output.json")
    android_brain_state_path: Path = Path("data/nova_android_brain_state.json")
    neuro_anatomy_state_path: Path = Path("data/nova_neuro_anatomy_state.json")
    input_regulator_enabled: bool = True
    perception_bus_max_events: int = 512
    conscious_workspace_enabled: bool = True
    conscious_workspace_state_path: Path = Path("data/nova_conscious_workspace.json")
    conscious_workspace_tick_seconds: float = 0.25
    conscious_workspace_salience_threshold: float = 0.18
    conscious_workspace_max_events: int = 96
    conscious_workspace_max_focus: int = 8
    neuro_brain_enabled: bool = True
    neuro_state_path: Path = Path("data/nova_neuro_brain_state.json")
    neural_core_enabled: bool = True
    neural_state_path: Path = Path("data/nova_neural_network.json")
    neural_learning_rate: float = 0.04
    neural_decay: float = 0.30
    neural_max_concepts: int = 512
    cognitive_core_enabled: bool = True
    cognitive_state_path: Path = Path("data/nova_cognitive_state.json")
    cognitive_weights_path: Path = Path("data/nova_cognitive_weights.json")
    cognitive_training_log_path: Path = Path("data/training/nova_cognitive_training.jsonl")
    cognitive_learning_rate: float = 0.04
    cognitive_max_working_items: int = 8
    drive_value_enabled: bool = True
    drive_value_state_path: Path = Path("data/nova_drive_value_state.json")
    teacher_enabled: bool = False
    teacher_provider: str = "mock"
    teacher_fallback_provider: str = ""
    teacher_model: str = "gpt-5.2"
    teacher_queue_path: Path = Path("data/teacher/nova_to_teacher.jsonl")
    teacher_lessons_path: Path = Path("data/teacher/teacher_to_nova.jsonl")
    teacher_state_path: Path = Path("data/teacher/teacher_state.json")
    teacher_system_prompt_path: Path = Path("data/teacher/teacher_system_prompt.txt")
    teacher_poll_seconds: float = 20.0
    teacher_max_items_per_run: int = 2
    teacher_context_limit: int = 3
    teacher_max_output_tokens: int = 512
    teacher_autonomy_enabled: bool = False
    teacher_autonomy_interval_seconds: float = 600.0
    teacher_curriculum_enabled: bool = True
    teacher_curriculum_path: Path = Path("data/teacher/nova_school_curriculum.json")
    teacher_curriculum_state_path: Path = Path("data/teacher/nova_school_state.json")
    teacher_curriculum_passes_per_unit: int = 2
    teacher_room_enabled: bool = True
    teacher_room_idle_seconds: float = 10.0
    teacher_room_max_rounds: int = 1
    awareness_core_enabled: bool = True
    awareness_state_path: Path = Path("data/nova_awareness_state.json")
    awareness_journal_path: Path = Path("data/nova_awareness_journal.jsonl")
    awareness_seed_path: Path = Path("nova_core/config/nova_core_seed.yaml")
    sensor_array_enabled: bool = False
    sensor_array_driver: str = "off"
    sensor_array_state_path: Path = Path("data/nova_sensor_array.json")
    speech_input_engine: str = "whisper"
    speech_input_language: str = "nl"
    speech_input_model: str = "small"
    speech_input_device_hint: str = "USBAudio1.0"
    speech_input_sample_rate: int = 16000
    speech_input_listen_timeout_seconds: int = 30
    speech_input_phrase_timeout_seconds: int = 12
    speech_input_start_threshold: float = 0.018
    speech_input_silence_threshold: float = 0.006
    speech_input_silence_seconds: float = 0.8
    talk_require_wake_word: bool = False
    talk_wake_words: str = "nova"
    talk_min_request_chars: int = 2
    subconscious_audio_enabled: bool = True
    subconscious_path: Path = Path("data/nova_subconscious.jsonl")
    subconscious_max_observations: int = 200
    subconscious_context_limit: int = 8
    subconscious_min_chars: int = 6
    thoughts_enabled: bool = True
    thoughts_path: Path = Path("data/nova_thoughts.jsonl")
    thoughts_tick_seconds: float = 3.0
    thoughts_max_entries: int = 300
    thoughts_context_limit: int = 4
    llm_cognition_enabled: bool = False
    llm_cognition_path: Path = Path("data/nova_llm_cognition.jsonl")
    llm_cognition_max_entries: int = 120
    llm_cognition_max_output_tokens: int = 48
    llm_cognition_retry_seconds: float = 2.0
    llm_cognition_interval_seconds: float = 20.0
    llm_cognition_user_pause_seconds: float = 10.0
    llm_cognition_timeout_seconds: int = 8
    presence_enabled: bool = True
    presence_path: Path = Path("data/nova_presence.jsonl")
    presence_tick_seconds: float = 2.0
    presence_input_wait_seconds: float = 2.0
    presence_max_entries: int = 300
    presence_context_limit: int = 3
    presence_autonomy_level: str = "suggest"
    autonomy_enabled: bool = True
    autonomy_path: Path = Path("data/nova_autonomy_state.jsonl")
    autonomy_tick_seconds: float = 5.0
    autonomy_min_initiative: float = 0.48
    autonomy_cooldown_seconds: float = 0.0
    autonomy_max_entries: int = 300
    sleep_enabled: bool = True
    sleep_state_path: Path = Path("data/nova_sleep_state.json")
    sleep_log_path: Path = Path("data/nova_sleep_log.jsonl")
    sleep_layers_state_path: Path = Path("data/nova_sleep_layers.json")
    sleep_dream_enabled: bool = True
    sleep_dream_state_path: Path = Path("data/nova_sleep_dream.json")
    sleep_dream_max_frames: int = 4
    sleep_tick_seconds: float = 60.0
    sleep_message_limit: int = 80
    sleep_max_log_entries: int = 240
    voice_engine: str = "piper"
    voice_enabled: bool = False
    voice_name: str = "nl_NL-mls-medium"
    voice_rate: int = -10
    voice_volume: int = 90
    voice_only: bool = False
    voice_language: str = "nl-NL"
    piper_exe_path: Path = Path("tools/piper/piper/piper.exe")
    piper_model_path: Path = Path("voices/nl_NL-mls-medium.onnx")
    piper_config_path: Path = Path("voices/nl_NL-mls-medium.onnx.json")
    piper_speaker_id: int = 6
    azure_speech_key: str = ""
    azure_speech_region: str = "westeurope"

    @classmethod
    def from_env(cls) -> "Settings":
        load_env_file()

        return cls(
            bot_name=os.environ.get("BOT_NAME", "Nova"),
            provider=_provider_from_env(),
            fallback_provider=_fallback_provider_from_env(),
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-5.2"),
            local_model_exe=Path(
                os.environ.get("NOVA_LOCAL_MODEL_EXE", "tools/llama.cpp/llama-cli.exe")
            ).resolve(),
            local_model_path=Path(
                os.environ.get(
                    "NOVA_LOCAL_MODEL_PATH",
                    "models/GEITje-7B-ultra-sft.Q4_K_M.gguf",
                )
            ).resolve(),
            local_context_tokens=_int_from_env("NOVA_LOCAL_CONTEXT_TOKENS", 1024),
            local_threads=_int_from_env("NOVA_LOCAL_THREADS", 8),
            local_threads_batch=_int_from_env("NOVA_LOCAL_THREADS_BATCH", 8),
            local_batch_size=_int_from_env("NOVA_LOCAL_BATCH_SIZE", 64),
            local_ubatch_size=_int_from_env("NOVA_LOCAL_UBATCH_SIZE", 64),
            local_gpu_layers=_int_from_env("NOVA_LOCAL_GPU_LAYERS", 0),
            local_timeout_seconds=_int_from_env("NOVA_LOCAL_TIMEOUT_SECONDS", 180),
            local_temperature=_float_from_env("NOVA_LOCAL_TEMPERATURE", 0.35),
            local_server_url=os.environ.get(
                "NOVA_LOCAL_SERVER_URL", "http://127.0.0.1:8091"
            ).rstrip("/"),
            local_prompt_format=os.environ.get(
                "NOVA_LOCAL_PROMPT_FORMAT", "auto"
            ).lower(),
            memory_path=Path(
                os.environ.get(
                    "NOVA_MEMORY_PATH",
                    os.environ.get("COBRO_MEMORY_PATH", "data/nova_memory.sqlite3"),
                )
            ),
            max_output_tokens=_int_from_env(
                "NOVA_MAX_OUTPUT_TOKENS",
                _int_from_env("COBRO_MAX_OUTPUT_TOKENS", 128),
            ),
            reasoning_effort=os.environ.get(
                "NOVA_REASONING_EFFORT",
                os.environ.get("COBRO_REASONING_EFFORT", "medium"),
            ),
            robot_driver=os.environ.get("NOVA_ROBOT_DRIVER", "simulated").lower(),
            robot_state_path=Path(
                os.environ.get("NOVA_ROBOT_STATE_PATH", "data/nova_robot_state.json")
            ),
            robot_max_speed_percent=_int_from_env("NOVA_ROBOT_MAX_SPEED_PERCENT", 40),
            robot_motion_enabled=_bool_from_env("NOVA_ROBOT_MOTION_ENABLED", False),
            system_root_path=Path(os.environ.get("NOVA_SYSTEM_ROOT", ".")).resolve(),
            system_notes_path=Path(
                os.environ.get("NOVA_SYSTEM_NOTES_PATH", "data/nova_system_notes.log")
            ),
            system_full_access=_bool_from_env("NOVA_SYSTEM_FULL_ACCESS", False),
            system_project_write=_bool_from_env("NOVA_SYSTEM_PROJECT_WRITE", False),
            system_audit_path=Path(
                os.environ.get("NOVA_SYSTEM_AUDIT_PATH", "data/nova_system_audit.log")
            ),
            system_test_command=os.environ.get("NOVA_SYSTEM_TEST_COMMAND", ""),
            system_test_timeout_seconds=_int_from_env("NOVA_SYSTEM_TEST_TIMEOUT_SECONDS", 180),
            audio_ears_config_path=Path(
                os.environ.get("NOVA_AUDIO_EARS_CONFIG_PATH", "data/nova_audio_ears.json")
            ),
            audio_pattern_memory_enabled=_bool_from_env("NOVA_AUDIO_PATTERN_MEMORY_ENABLED", True),
            audio_pattern_memory_path=Path(
                os.environ.get("NOVA_AUDIO_PATTERN_MEMORY_PATH", "data/nova_audio_patterns.json")
            ),
            audio_pattern_match_threshold=_float_from_env("NOVA_AUDIO_PATTERN_MATCH_THRESHOLD", 0.72),
            audio_pattern_max_patterns=_int_from_env("NOVA_AUDIO_PATTERN_MAX_PATTERNS", 256),
            vision_driver=os.environ.get("NOVA_VISION_DRIVER", "simulated").lower(),
            vision_state_path=Path(
                os.environ.get("NOVA_VISION_STATE_PATH", "data/nova_vision_state.json")
            ),
            vision_camera_index=_int_from_env("NOVA_VISION_CAMERA_INDEX", 0),
            vision_camera_backend=os.environ.get("NOVA_VISION_CAMERA_BACKEND", "dshow").lower(),
            vision_camera_fourcc=os.environ.get("NOVA_VISION_CAMERA_FOURCC", "MJPG"),
            vision_camera_width=_int_from_env("NOVA_VISION_CAMERA_WIDTH", 640),
            vision_camera_height=_int_from_env("NOVA_VISION_CAMERA_HEIGHT", 480),
            vision_camera_fps=_float_from_env("NOVA_VISION_CAMERA_FPS", 30.0),
            vision_camera_flip_horizontal=_bool_from_env("NOVA_VISION_CAMERA_FLIP_HORIZONTAL", True),
            vision_camera_probe_count=_int_from_env("NOVA_VISION_CAMERA_PROBE_COUNT", 6),
            vision_live_enabled=_bool_from_env("NOVA_VISION_LIVE_ENABLED", False),
            vision_skeleton_overlay_enabled=_bool_from_env("NOVA_VISION_SKELETON_OVERLAY_ENABLED", False),
            vision_live_state_path=Path(
                os.environ.get("NOVA_VISION_LIVE_STATE_PATH", "data/nova_vision_live_state.json")
            ),
            vision_pattern_memory_path=Path(
                os.environ.get("NOVA_VISION_PATTERN_MEMORY_PATH", "data/nova_visual_patterns.json")
            ),
            eye_state_path=Path(
                os.environ.get("NOVA_EYE_STATE_PATH", "data/nova_eye_state.json")
            ),
            eye_pattern_memory_path=Path(
                os.environ.get("NOVA_EYE_PATTERN_MEMORY_PATH", "data/nova_eye_patterns.json")
            ),
            vision_live_interval_seconds=_float_from_env("NOVA_VISION_LIVE_INTERVAL_SECONDS", 1.0 / 30.0),
            vision_analysis_fps=_float_from_env("NOVA_VISION_ANALYSIS_FPS", 8.0),
            vision_live_state_interval_seconds=_float_from_env(
                "NOVA_VISION_LIVE_STATE_INTERVAL_SECONDS",
                0.5,
            ),
            vision_live_activity_interval_seconds=_float_from_env(
                "NOVA_VISION_LIVE_ACTIVITY_INTERVAL_SECONDS",
                2.0,
            ),
            vision_pattern_learning_rate=_float_from_env("NOVA_VISION_PATTERN_LEARNING_RATE", 0.15),
            vision_pattern_match_threshold=_float_from_env("NOVA_VISION_PATTERN_MATCH_THRESHOLD", 0.22),
            vision_max_patterns=_int_from_env("NOVA_VISION_MAX_PATTERNS", 128),
            visual_cortex_state_path=Path(
                os.environ.get("NOVA_VISUAL_CORTEX_STATE_PATH", "data/nova_visual_cortex_state.json")
            ),
            world_model_state_path=Path(
                os.environ.get("NOVA_WORLD_MODEL_STATE_PATH", "data/nova_world_model_state.json")
            ),
            sensorium_state_path=Path(
                os.environ.get("NOVA_SENSORIUM_STATE_PATH", "data/nova_sensorium_state.json")
            ),
            sensorium_state_interval_seconds=_float_from_env("NOVA_SENSORIUM_STATE_INTERVAL_SECONDS", 1.0),
            sensorium_tick_enabled=_bool_from_env("NOVA_SENSORIUM_TICK_ENABLED", True),
            sensorium_tick_seconds=_float_from_env("NOVA_SENSORIUM_TICK_SECONDS", 0.1),
            live_stream_enabled=_bool_from_env("NOVA_LIVE_STREAM_ENABLED", True),
            live_stream_state_path=Path(
                os.environ.get("NOVA_LIVE_STREAM_STATE_PATH", "data/nova_live_stream_state.json")
            ),
            live_stream_state_interval_seconds=_float_from_env("NOVA_LIVE_STREAM_STATE_INTERVAL_SECONDS", 1.0),
            live_stream_max_signals=_int_from_env("NOVA_LIVE_STREAM_MAX_SIGNALS", 256),
            live_stream_max_intents=_int_from_env("NOVA_LIVE_STREAM_MAX_INTENTS", 128),
            live_stream_intent_threshold=_float_from_env("NOVA_LIVE_STREAM_INTENT_THRESHOLD", 0.58),
            web_learning_enabled=_bool_from_env("NOVA_WEB_LEARNING_ENABLED", True),
            web_learning_autonomy_enabled=_bool_from_env("NOVA_WEB_LEARNING_AUTONOMY_ENABLED", True),
            web_learning_state_path=Path(
                os.environ.get("NOVA_WEB_LEARNING_STATE_PATH", "data/nova_web_learning_state.json")
            ),
            web_learning_source=os.environ.get("NOVA_WEB_LEARNING_SOURCE", "wikipedia").lower(),
            web_learning_language=os.environ.get("NOVA_WEB_LEARNING_LANGUAGE", "nl").lower(),
            web_learning_cooldown_seconds=_float_from_env("NOVA_WEB_LEARNING_COOLDOWN_SECONDS", 3600.0),
            web_learning_scan_interval_seconds=_float_from_env("NOVA_WEB_LEARNING_SCAN_INTERVAL_SECONDS", 20.0),
            web_learning_timeout_seconds=_int_from_env("NOVA_WEB_LEARNING_TIMEOUT_SECONDS", 8),
            web_learning_min_confidence=_float_from_env("NOVA_WEB_LEARNING_MIN_CONFIDENCE", 0.50),
            web_learning_max_summary_chars=_int_from_env("NOVA_WEB_LEARNING_MAX_SUMMARY_CHARS", 700),
            chatgpt_bridge_enabled=_bool_from_env("NOVA_CHATGPT_BRIDGE_ENABLED", True),
            chatgpt_bridge_state_path=Path(
                os.environ.get("NOVA_CHATGPT_BRIDGE_STATE_PATH", "data/nova_chatgpt_bridge.json")
            ),
            chatgpt_bridge_url=os.environ.get("NOVA_CHATGPT_BRIDGE_URL", ""),
            chatgpt_bridge_driver=os.environ.get("NOVA_CHATGPT_BRIDGE_DRIVER", "chrome_manual").lower(),
            chatgpt_bridge_prefix=os.environ.get(
                "NOVA_CHATGPT_BRIDGE_PREFIX",
                "Ik ben Nova core, en ik heb een vraag.",
            ),
            chatgpt_bridge_min_wait_seconds=_float_from_env("NOVA_CHATGPT_BRIDGE_MIN_WAIT_SECONDS", 30.0),
            chatgpt_bridge_auto_open=_bool_from_env("NOVA_CHATGPT_BRIDGE_AUTO_OPEN", True),
            chatgpt_bridge_auto_clipboard=_bool_from_env("NOVA_CHATGPT_BRIDGE_AUTO_CLIPBOARD", True),
            chatgpt_bridge_max_context_chars=_int_from_env("NOVA_CHATGPT_BRIDGE_MAX_CONTEXT_CHARS", 900),
            sensor_map_path=Path(
                os.environ.get("NOVA_SENSOR_MAP_PATH", "data/nova_sensor_map.json")
            ),
            human_function_map_path=Path(
                os.environ.get("NOVA_HUMAN_FUNCTION_MAP_PATH", "data/nova_human_function_map.json")
            ),
            body_profile_path=Path(
                os.environ.get("NOVA_BODY_PROFILE_PATH", "data/nova_body_profile.json")
            ),
            feeling_state_path=Path(
                os.environ.get("NOVA_FEELING_STATE_PATH", "data/nova_feeling_state.json")
            ),
            body_runtime_state_path=Path(
                os.environ.get("NOVA_BODY_RUNTIME_STATE_PATH", "data/nova_body_runtime_state.json")
            ),
            body_input_driver=os.environ.get("NOVA_BODY_INPUT_DRIVER", "simulated").lower(),
            body_input_state_path=Path(
                os.environ.get("NOVA_BODY_INPUT_STATE_PATH", "data/nova_body_input.json")
            ),
            body_bridge_driver=os.environ.get("NOVA_BODY_BRIDGE_DRIVER", "simulated").lower(),
            body_bridge_serial_port=os.environ.get("NOVA_BODY_BRIDGE_SERIAL_PORT", ""),
            body_bridge_serial_baud=_int_from_env("NOVA_BODY_BRIDGE_SERIAL_BAUD", 115200),
            body_bridge_timeout_seconds=_float_from_env("NOVA_BODY_BRIDGE_TIMEOUT_SECONDS", 2.0),
            reflex_output_path=Path(
                os.environ.get("NOVA_REFLEX_OUTPUT_PATH", "data/nova_reflex_output.json")
            ),
            motion_output_path=Path(
                os.environ.get("NOVA_MOTION_OUTPUT_PATH", "data/nova_motion_output.json")
            ),
            android_brain_state_path=Path(
                os.environ.get("NOVA_ANDROID_BRAIN_STATE_PATH", "data/nova_android_brain_state.json")
            ),
            neuro_anatomy_state_path=Path(
                os.environ.get("NOVA_NEURO_ANATOMY_STATE_PATH", "data/nova_neuro_anatomy_state.json")
            ),
            input_regulator_enabled=_bool_from_env("NOVA_INPUT_REGULATOR_ENABLED", True),
            perception_bus_max_events=_int_from_env("NOVA_PERCEPTION_BUS_MAX_EVENTS", 512),
            conscious_workspace_enabled=_bool_from_env("NOVA_CONSCIOUS_WORKSPACE_ENABLED", True),
            conscious_workspace_state_path=Path(
                os.environ.get(
                    "NOVA_CONSCIOUS_WORKSPACE_STATE_PATH",
                    "data/nova_conscious_workspace.json",
                )
            ),
            conscious_workspace_tick_seconds=_float_from_env(
                "NOVA_CONSCIOUS_WORKSPACE_TICK_SECONDS",
                0.25,
            ),
            conscious_workspace_salience_threshold=_float_from_env(
                "NOVA_CONSCIOUS_WORKSPACE_SALIENCE_THRESHOLD",
                0.18,
            ),
            conscious_workspace_max_events=_int_from_env("NOVA_CONSCIOUS_WORKSPACE_MAX_EVENTS", 96),
            conscious_workspace_max_focus=_int_from_env("NOVA_CONSCIOUS_WORKSPACE_MAX_FOCUS", 8),
            neuro_brain_enabled=_bool_from_env("NOVA_NEURO_BRAIN_ENABLED", True),
            neuro_state_path=Path(
                os.environ.get("NOVA_NEURO_STATE_PATH", "data/nova_neuro_brain_state.json")
            ),
            neural_core_enabled=_bool_from_env("NOVA_NEURAL_CORE_ENABLED", True),
            neural_state_path=Path(
                os.environ.get("NOVA_NEURAL_STATE_PATH", "data/nova_neural_network.json")
            ),
            neural_learning_rate=_float_from_env("NOVA_NEURAL_LEARNING_RATE", 0.04),
            neural_decay=_float_from_env("NOVA_NEURAL_DECAY", 0.30),
            neural_max_concepts=_int_from_env("NOVA_NEURAL_MAX_CONCEPTS", 512),
            cognitive_core_enabled=_bool_from_env("NOVA_COGNITIVE_CORE_ENABLED", True),
            cognitive_state_path=Path(
                os.environ.get("NOVA_COGNITIVE_STATE_PATH", "data/nova_cognitive_state.json")
            ),
            cognitive_weights_path=Path(
                os.environ.get("NOVA_COGNITIVE_WEIGHTS_PATH", "data/nova_cognitive_weights.json")
            ),
            cognitive_training_log_path=Path(
                os.environ.get("NOVA_COGNITIVE_TRAINING_LOG_PATH", "data/training/nova_cognitive_training.jsonl")
            ),
            cognitive_learning_rate=_float_from_env("NOVA_COGNITIVE_LEARNING_RATE", 0.04),
            cognitive_max_working_items=_int_from_env("NOVA_COGNITIVE_MAX_WORKING_ITEMS", 8),
            drive_value_enabled=_bool_from_env("NOVA_DRIVE_VALUE_ENABLED", True),
            drive_value_state_path=Path(
                os.environ.get("NOVA_DRIVE_VALUE_STATE_PATH", "data/nova_drive_value_state.json")
            ),
            teacher_enabled=_bool_from_env("NOVA_TEACHER_ENABLED", False),
            teacher_provider=_teacher_provider_from_env(),
            teacher_fallback_provider=_teacher_fallback_provider_from_env(),
            teacher_model=os.environ.get(
                "NOVA_TEACHER_MODEL",
                os.environ.get("OPENAI_MODEL", "gpt-5.2"),
            ),
            teacher_queue_path=Path(
                os.environ.get("NOVA_TEACHER_QUEUE_PATH", "data/teacher/nova_to_teacher.jsonl")
            ),
            teacher_lessons_path=Path(
                os.environ.get("NOVA_TEACHER_LESSONS_PATH", "data/teacher/teacher_to_nova.jsonl")
            ),
            teacher_state_path=Path(
                os.environ.get("NOVA_TEACHER_STATE_PATH", "data/teacher/teacher_state.json")
            ),
            teacher_system_prompt_path=Path(
                os.environ.get("NOVA_TEACHER_SYSTEM_PROMPT_PATH", "data/teacher/teacher_system_prompt.txt")
            ),
            teacher_poll_seconds=_float_from_env("NOVA_TEACHER_POLL_SECONDS", 20.0),
            teacher_max_items_per_run=_int_from_env("NOVA_TEACHER_MAX_ITEMS_PER_RUN", 2),
            teacher_context_limit=_int_from_env("NOVA_TEACHER_CONTEXT_LIMIT", 3),
            teacher_max_output_tokens=_int_from_env("NOVA_TEACHER_MAX_OUTPUT_TOKENS", 512),
            teacher_autonomy_enabled=_bool_from_env("NOVA_TEACHER_AUTONOMY_ENABLED", False),
            teacher_autonomy_interval_seconds=_float_from_env(
                "NOVA_TEACHER_AUTONOMY_INTERVAL_SECONDS",
                600.0,
            ),
            teacher_curriculum_enabled=_bool_from_env("NOVA_TEACHER_CURRICULUM_ENABLED", False),
            teacher_curriculum_path=Path(
                os.environ.get("NOVA_TEACHER_CURRICULUM_PATH", "data/teacher/nova_school_curriculum.json")
            ),
            teacher_curriculum_state_path=Path(
                os.environ.get("NOVA_TEACHER_CURRICULUM_STATE_PATH", "data/teacher/nova_school_state.json")
            ),
            teacher_curriculum_passes_per_unit=_int_from_env("NOVA_TEACHER_CURRICULUM_PASSES_PER_UNIT", 2),
            teacher_room_enabled=_bool_from_env("NOVA_TEACHER_ROOM_ENABLED", False),
            teacher_room_idle_seconds=_float_from_env("NOVA_TEACHER_ROOM_IDLE_SECONDS", 10.0),
            teacher_room_max_rounds=_int_from_env("NOVA_TEACHER_ROOM_MAX_ROUNDS", 1),
            awareness_core_enabled=_bool_from_env("NOVA_AWARENESS_CORE_ENABLED", True),
            awareness_state_path=Path(
                os.environ.get("NOVA_AWARENESS_STATE_PATH", "data/nova_awareness_state.json")
            ),
            awareness_journal_path=Path(
                os.environ.get("NOVA_AWARENESS_JOURNAL_PATH", "data/nova_awareness_journal.jsonl")
            ),
            awareness_seed_path=Path(
                os.environ.get("NOVA_AWARENESS_SEED_PATH", "nova_core/config/nova_core_seed.yaml")
            ),
            sensor_array_enabled=_bool_from_env("NOVA_SENSOR_ARRAY_ENABLED", False),
            sensor_array_driver=os.environ.get("NOVA_SENSOR_ARRAY_DRIVER", "off").lower(),
            sensor_array_state_path=Path(
                os.environ.get("NOVA_SENSOR_ARRAY_STATE_PATH", "data/nova_sensor_array.json")
            ),
            speech_input_engine=os.environ.get("NOVA_SPEECH_INPUT_ENGINE", "whisper").lower(),
            speech_input_language=os.environ.get("NOVA_SPEECH_INPUT_LANGUAGE", "nl"),
            speech_input_model=os.environ.get("NOVA_SPEECH_INPUT_MODEL", "small"),
            speech_input_device_hint=os.environ.get("NOVA_SPEECH_INPUT_DEVICE_HINT", "USBAudio1.0"),
            speech_input_sample_rate=_int_from_env("NOVA_SPEECH_INPUT_SAMPLE_RATE", 16000),
            speech_input_listen_timeout_seconds=_int_from_env("NOVA_SPEECH_INPUT_LISTEN_TIMEOUT_SECONDS", 30),
            speech_input_phrase_timeout_seconds=_int_from_env("NOVA_SPEECH_INPUT_PHRASE_TIMEOUT_SECONDS", 12),
            speech_input_start_threshold=_float_from_env("NOVA_SPEECH_INPUT_START_THRESHOLD", 0.018),
            speech_input_silence_threshold=_float_from_env("NOVA_SPEECH_INPUT_SILENCE_THRESHOLD", 0.006),
            speech_input_silence_seconds=_float_from_env("NOVA_SPEECH_INPUT_SILENCE_SECONDS", 0.8),
            talk_require_wake_word=_bool_from_env("NOVA_TALK_REQUIRE_WAKE_WORD", False),
            talk_wake_words=os.environ.get("NOVA_TALK_WAKE_WORDS", "nova"),
            talk_min_request_chars=_int_from_env("NOVA_TALK_MIN_REQUEST_CHARS", 2),
            subconscious_audio_enabled=_bool_from_env("NOVA_SUBCONSCIOUS_AUDIO_ENABLED", True),
            subconscious_path=Path(
                os.environ.get("NOVA_SUBCONSCIOUS_PATH", "data/nova_subconscious.jsonl")
            ),
            subconscious_max_observations=_int_from_env("NOVA_SUBCONSCIOUS_MAX_OBSERVATIONS", 200),
            subconscious_context_limit=_int_from_env("NOVA_SUBCONSCIOUS_CONTEXT_LIMIT", 8),
            subconscious_min_chars=_int_from_env("NOVA_SUBCONSCIOUS_MIN_CHARS", 6),
            thoughts_enabled=_bool_from_env("NOVA_THOUGHTS_ENABLED", True),
            thoughts_path=Path(
                os.environ.get("NOVA_THOUGHTS_PATH", "data/nova_thoughts.jsonl")
            ),
            thoughts_tick_seconds=_float_from_env("NOVA_THOUGHT_TICK_SECONDS", 3.0),
            thoughts_max_entries=_int_from_env("NOVA_THOUGHT_MAX_ENTRIES", 300),
            thoughts_context_limit=_int_from_env("NOVA_THOUGHT_CONTEXT_LIMIT", 4),
            llm_cognition_enabled=_bool_from_env("NOVA_LLM_COGNITION_ENABLED", False),
            llm_cognition_path=Path(
                os.environ.get("NOVA_LLM_COGNITION_PATH", "data/nova_llm_cognition.jsonl")
            ),
            llm_cognition_max_entries=_int_from_env("NOVA_LLM_COGNITION_MAX_ENTRIES", 120),
            llm_cognition_max_output_tokens=_int_from_env("NOVA_LLM_COGNITION_MAX_OUTPUT_TOKENS", 48),
            llm_cognition_retry_seconds=_float_from_env("NOVA_LLM_COGNITION_RETRY_SECONDS", 2.0),
            llm_cognition_interval_seconds=_float_from_env("NOVA_LLM_COGNITION_INTERVAL_SECONDS", 20.0),
            llm_cognition_user_pause_seconds=_float_from_env("NOVA_LLM_COGNITION_USER_PAUSE_SECONDS", 10.0),
            llm_cognition_timeout_seconds=_int_from_env("NOVA_LLM_COGNITION_TIMEOUT_SECONDS", 8),
            presence_enabled=_bool_from_env("NOVA_PRESENCE_ENABLED", True),
            presence_path=Path(
                os.environ.get("NOVA_PRESENCE_PATH", "data/nova_presence.jsonl")
            ),
            presence_tick_seconds=_float_from_env("NOVA_PRESENCE_TICK_SECONDS", 2.0),
            presence_input_wait_seconds=_float_from_env("NOVA_PRESENCE_INPUT_WAIT_SECONDS", 2.0),
            presence_max_entries=_int_from_env("NOVA_PRESENCE_MAX_ENTRIES", 300),
            presence_context_limit=_int_from_env("NOVA_PRESENCE_CONTEXT_LIMIT", 3),
            presence_autonomy_level=os.environ.get("NOVA_PRESENCE_AUTONOMY_LEVEL", "suggest").lower(),
            autonomy_enabled=_bool_from_env("NOVA_AUTONOMY_ENABLED", True),
            autonomy_path=Path(
                os.environ.get("NOVA_AUTONOMY_PATH", "data/nova_autonomy_state.jsonl")
            ),
            autonomy_tick_seconds=_float_from_env("NOVA_AUTONOMY_TICK_SECONDS", 5.0),
            autonomy_min_initiative=_float_from_env("NOVA_AUTONOMY_MIN_INITIATIVE", 0.48),
            autonomy_cooldown_seconds=_float_from_env("NOVA_AUTONOMY_COOLDOWN_SECONDS", 0.0),
            autonomy_max_entries=_int_from_env("NOVA_AUTONOMY_MAX_ENTRIES", 300),
            sleep_enabled=_bool_from_env("NOVA_SLEEP_ENABLED", True),
            sleep_state_path=Path(
                os.environ.get("NOVA_SLEEP_STATE_PATH", "data/nova_sleep_state.json")
            ),
            sleep_log_path=Path(
                os.environ.get("NOVA_SLEEP_LOG_PATH", "data/nova_sleep_log.jsonl")
            ),
            sleep_layers_state_path=Path(
                os.environ.get("NOVA_SLEEP_LAYERS_STATE_PATH", "data/nova_sleep_layers.json")
            ),
            sleep_dream_enabled=_bool_from_env("NOVA_SLEEP_DREAM_ENABLED", True),
            sleep_dream_state_path=Path(
                os.environ.get("NOVA_SLEEP_DREAM_STATE_PATH", "data/nova_sleep_dream.json")
            ),
            sleep_dream_max_frames=_int_from_env("NOVA_SLEEP_DREAM_MAX_FRAMES", 4),
            sleep_tick_seconds=_float_from_env("NOVA_SLEEP_TICK_SECONDS", 60.0),
            sleep_message_limit=_int_from_env("NOVA_SLEEP_MESSAGE_LIMIT", 80),
            sleep_max_log_entries=_int_from_env("NOVA_SLEEP_MAX_LOG_ENTRIES", 240),
            voice_engine=os.environ.get("NOVA_VOICE_ENGINE", "piper").lower(),
            voice_enabled=_bool_from_env("NOVA_VOICE_ENABLED", False),
            voice_name=os.environ.get("NOVA_VOICE_NAME", "nl_NL-mls-medium"),
            voice_rate=_int_from_env("NOVA_VOICE_RATE", -10),
            voice_volume=_int_from_env("NOVA_VOICE_VOLUME", 90),
            voice_only=_bool_from_env("NOVA_VOICE_ONLY", False),
            voice_language=os.environ.get("NOVA_VOICE_LANGUAGE", "nl-NL"),
            piper_exe_path=Path(
                os.environ.get("NOVA_PIPER_EXE", "tools/piper/piper/piper.exe")
            ).resolve(),
            piper_model_path=Path(
                os.environ.get("NOVA_PIPER_MODEL", "voices/nl_NL-mls-medium.onnx")
            ).resolve(),
            piper_config_path=Path(
                os.environ.get("NOVA_PIPER_CONFIG", "voices/nl_NL-mls-medium.onnx.json")
            ).resolve(),
            piper_speaker_id=_int_from_env("NOVA_PIPER_SPEAKER_ID", 6),
            azure_speech_key=os.environ.get("AZURE_SPEECH_KEY", ""),
            azure_speech_region=os.environ.get("AZURE_SPEECH_REGION", "westeurope"),
        )
