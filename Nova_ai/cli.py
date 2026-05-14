from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from dataclasses import replace

from .android_brain_core import AndroidBrainCore
from .brain import NovaBrain
from .body_hardware_bridge import (
    bridge_pipeline_text,
    build_body_hardware_bridge,
)
from .body_input_core import build_body_input_core
from .body_profile_core import build_body_profile_core
from .audio_sensor_core import build_audio_sensor_core
from .body_runtime_core import build_body_runtime_core
from .config import Settings
from .code_ops_core import build_code_ops_core
from .drive_value_core import DriveValueCore
from .feeling_core import build_feeling_core
from .human_function_core import build_human_function_core
from .human_sensor_core import build_human_sensor_core
from .input_regulator_core import build_input_regulator_core
from .memory import MemoryStore
from .manipulation_core import ManipulationCore
from .motion_mixer_core import (
    build_motion_mixer_core,
    motion_plan_text,
    parse_virtual_muscle_intents,
)
from .neuro_anatomy_core import build_neuro_anatomy_core
from .neuro_brain_core import build_neuro_brain_core
from .processor_hub import build_processor_hub
from .providers import build_provider
from .reflex_core import build_reflex_core, reflex_output_text
from .robot_core import RobotCore, build_robot_core
from .sensorium_core import SensoriumCore
from .sensor_array_processor import build_sensor_array_processor
from .speech_input_core import (
    build_speech_input_core,
    filter_talk_request,
    should_stop_talk_mode,
)
from .system_core import SystemCore, build_system_core
from .trainer_core import build_teacher_core
from .voice_core import VoiceCore, build_voice_core


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="Nova_ai")
    parser.add_argument("--once", help="Voer een enkele chatboodschap uit en stop.")
    parser.add_argument("--robot", help="Voer een robot-core commando uit en stop.")
    parser.add_argument("--system", help="Voer een system-core commando uit en stop.")
    parser.add_argument("--voice", help="Voer een voice-core commando uit en stop.")
    parser.add_argument("--ears", help="Voer een audio-oren commando uit en stop.")
    parser.add_argument("--vision", nargs="?", const="status", help="Toon vision-core status/frame.")
    parser.add_argument("--vision-live", nargs="?", const="status", help="Toon live camerafeed/patroongeheugen status.")
    parser.add_argument("--visual-cortex", nargs="?", const="status", help="Toon retina/LGN/V1/V2/V4/MT vision-flow.")
    parser.add_argument("--world-model", nargs="?", const="status", help="Toon Nova depth/segmentation/occupancy world-model.")
    parser.add_argument("--sensorium", nargs="?", const="status", help="Toon gecombineerde vision/hearing/body/movement state.")
    parser.add_argument("--input-regulator", nargs="?", const="status", help="Toon input-routing processor status.")
    parser.add_argument("--processors", nargs="?", const="status", help="Toon alle logische input-processors.")
    parser.add_argument("--awareness", nargs="?", const="status", help="Toon Nova AwarenessCore state/context.")
    parser.add_argument("--neural", nargs="?", const="status", help="Toon Nova's lokale neural network-laag.")
    parser.add_argument("--anatomy", nargs="?", const="status", help="Toon de brain/body anatomy map uit de aangeleverde schema's.")
    parser.add_argument("--neuro", nargs="?", const="status", help="Toon Nova's mensbrein-achtige digitale neuro-flow.")
    parser.add_argument("--cognitive", nargs="?", const="status", help="Toon Nova's werkgeheugen/aandacht/actiepoort laag.")
    parser.add_argument("--drive", nargs="?", const="status", help="Toon Nova's emergente drive/value-druklaag.")
    parser.add_argument("--sensor-array", nargs="?", const="status", help="Toon toekomstige gyro/IMU sensor-array processor.")
    parser.add_argument("--sensors", nargs="?", const="status", help="Toon menselijke zintuigen -> machine sensor-map.")
    parser.add_argument("--functions", nargs="?", const="status", help="Toon menselijke functies -> Nova core/module-map.")
    parser.add_argument("--body-profile", nargs="?", const="status", help="Toon/schrijf Nova's fysieke body-shell kandidaatprofiel.")
    parser.add_argument("--feeling", nargs="?", const="status", help="Toon Nova's lokale gevoelslaag voor touch/druk/warmte/body-boundary.")
    parser.add_argument("--body", nargs="?", const="status", help="Toon complete body-runtime voor alle menselijke functie-cores.")
    parser.add_argument("--body-input", nargs="?", const="status", help="Lees body-input signalen voor de runtime.")
    parser.add_argument("--body-bridge", nargs="?", const="status", help="Lees hardware en schrijf body-input JSON.")
    parser.add_argument("--reflex", nargs="?", const="status", help="Toon veilige reflex-output vanuit body-runtime.")
    parser.add_argument("--motion", nargs="?", const="status", help="Mix virtual muscles naar veilige actuator-targets.")
    parser.add_argument("--android-brain", "--brain-map", dest="android_brain", nargs="?", const="status", help="Toon android brain architectuur/runtime.")
    parser.add_argument("--modules", action="store_true", help="Toon Nova's runtime module-core status en stop.")
    parser.add_argument("--subconscious", action="store_true", help="Toon lokale subconscious audio-status en recente observaties.")
    parser.add_argument("--thoughts", action="store_true", help="Toon lokale thought-loop status en recente gedachten.")
    parser.add_argument("--think-once", action="store_true", help="Maak een lokale thought tick zonder API-call en stop.")
    parser.add_argument("--presence", nargs="?", const="status", help="Toon lokale presence/autonomy status.")
    parser.add_argument("--autonomy", nargs="?", const="status", help="Toon Nova's drive/memory/workspace autonomie-intentie.")
    parser.add_argument("--chatgpt-bridge", nargs="?", const="status", help="Toon of maak een vraag voor Nova's ChatGPT-browserbridge.")
    parser.add_argument("--llm-introspection", nargs="?", const="status", help="Analyseer lokale LLM-denktank als black-box.")
    parser.add_argument("--sleep", nargs="?", const="status", help="Toon of bestuur lokale slaap/memory-maintenance.")
    parser.add_argument("--listen-once", action="store_true", help="Luister een keer via de microfoon en toon de herkende tekst.")
    parser.add_argument("--talk", action="store_true", help="Handsfree praten: microfoon in, Nova-stem uit, geen antwoordtekst.")
    parser.add_argument("--voice-app", action="store_true", help="Open een scherm met spraakinputtekst; Nova antwoordt alleen met stem.")
    parser.add_argument("--teacher", nargs="?", const="watch", help="Start/bestuur aparte LLM-teacher app: status, once, watch, lessons.")
    parser.add_argument("--teacher-app", action="store_true", help="Open zichtbare Nova Teacher app met queue, acties en lessen.")
    parser.add_argument("--codeops", nargs="?", const="status", help="Inspecteer/patch/test code veilig binnen projectroot.")
    parser.add_argument("--plan", help="Maak een veilig manipulatieplan en stop.")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.teacher_app:
        from .teacher_app import run_teacher_app

        return run_teacher_app(settings=settings)

    if args.teacher:
        return _run_teacher_command(args.teacher, settings)

    if args.body_profile:
        print(build_body_profile_core(settings).handle_console_command(args.body_profile))
        return 0

    if args.feeling:
        print(build_feeling_core(settings).handle_console_command(args.feeling))
        return 0

    memory = MemoryStore(settings.memory_path)

    try:
        provider = build_provider(settings)
    except Exception as exc:  # pragma: no cover - user-facing startup path
        print(f"Kon AI-backend niet starten: {exc}", file=sys.stderr)
        return 1

    brain = NovaBrain(settings=settings, memory=memory, provider=provider)
    robot = build_robot_core(settings)
    system = build_system_core(settings)
    codeops = build_code_ops_core(settings)
    voice = build_voice_core(settings)
    ears = build_audio_sensor_core(settings)
    sensors = build_human_sensor_core(settings)
    input_regulator = build_input_regulator_core(settings)
    processors = build_processor_hub(settings)
    neural = brain.neural_core
    anatomy = build_neuro_anatomy_core(settings)
    neuro = build_neuro_brain_core(settings)
    cognitive = brain.cognitive_core
    drive_value = brain.drive_value
    sensor_array = build_sensor_array_processor(settings)
    functions = build_human_function_core(settings)
    body = build_body_runtime_core(settings)
    body_input = build_body_input_core(settings)
    body_bridge = build_body_hardware_bridge(settings)
    reflex = build_reflex_core(settings)
    motion = build_motion_mixer_core(settings)
    android_brain = brain.android_brain
    sensorium = brain.sensorium
    speech = build_speech_input_core(settings)
    manipulation = ManipulationCore(settings=settings, provider=provider)

    if args.robot:
        result = robot.handle_console_command(args.robot)
        print(f"robot> {result.message}")
        return 0 if result.ok else 1

    if args.system:
        result = system.handle_console_command(args.system)
        print(f"system> {result.message}")
        return 0 if result.ok else 1

    if args.voice:
        result = voice.handle_console_command(args.voice)
        print(f"voice> {result.message}")
        return 0 if result.ok else 1

    if args.ears:
        return _run_ears_command(args.ears, ears)

    if args.vision:
        print(sensorium.vision.handle_console_command(args.vision))
        return 0

    if args.vision_live:
        print(brain.vision_live.handle_console_command(args.vision_live))
        return 0

    if args.visual_cortex:
        command = "cortex" if args.visual_cortex in {"", "status"} else args.visual_cortex
        print(sensorium.vision.handle_console_command(command))
        return 0

    if args.world_model:
        command = "world" if args.world_model in {"", "status"} else args.world_model
        print(sensorium.vision.handle_console_command(command))
        return 0

    if args.sensorium:
        print(sensorium.handle_console_command(args.sensorium))
        return 0

    if args.input_regulator:
        print(input_regulator.handle_console_command(args.input_regulator))
        return 0

    if args.processors:
        print(processors.handle_console_command(args.processors))
        return 0

    if args.awareness:
        print(_run_awareness_command(args.awareness, brain))
        return 0

    if args.neural:
        print(neural.handle_console_command(args.neural))
        return 0

    if args.anatomy:
        print(anatomy.handle_console_command(args.anatomy))
        return 0

    if args.neuro:
        print(neuro.handle_console_command(args.neuro))
        return 0

    if args.cognitive:
        print(cognitive.handle_console_command(args.cognitive))
        return 0

    if args.drive:
        print(_run_drive_command(args.drive, drive_value, brain.modules, sensorium, memory))
        return 0

    if args.sensor_array:
        print(sensor_array.handle_console_command(args.sensor_array))
        return 0

    if args.sensors:
        print(sensors.handle_console_command(args.sensors))
        return 0

    if args.functions:
        print(functions.handle_console_command(args.functions))
        return 0

    if args.body_input:
        print(body_input.handle_console_command(args.body_input))
        return 0

    if args.body_bridge:
        print(_run_body_bridge_command(args.body_bridge, body_bridge, body, reflex))
        return 0

    if args.body:
        print(_run_body_runtime_command(args.body, body, body_input, reflex))
        return 0

    if args.reflex:
        print(_run_reflex_command(args.reflex, body, body_input, reflex))
        return 0

    if args.motion:
        print(_run_motion_command(args.motion, motion, body, body_input, reflex))
        return 0

    if args.android_brain:
        print(_run_android_brain_command(args.android_brain, android_brain, brain.modules, sensorium, body_input, body, reflex))
        return 0

    if args.modules:
        print(brain.module_status_text())
        return 0

    if args.subconscious:
        print(brain.subconscious.status_text())
        context = brain.subconscious.context_text()
        if context:
            print(context)
        return 0

    if args.think_once:
        snapshot = brain.thoughts.tick(trigger="manual")
        print(brain.thought_status_text())
        if snapshot:
            print(f"thought> {snapshot.summary}")
        return 0

    if args.thoughts:
        print(brain.thought_status_text())
        context = brain.thoughts.context_text()
        if context:
            print(context)
        return 0

    if args.presence:
        print(brain.presence.handle_console_command(args.presence))
        return 0

    if args.autonomy:
        print(brain.autonomy.handle_console_command(args.autonomy))
        return 0

    if args.chatgpt_bridge:
        print(brain.chatgpt_bridge.handle_console_command(args.chatgpt_bridge))
        return 0

    if args.llm_introspection:
        print(brain.llm_introspection.profile().context_text())
        print(brain.llm_introspection.behavior_report().context_text())
        return 0

    if args.sleep:
        print(brain.sleep_handle_command(args.sleep))
        return 0

    if args.listen_once:
        result = speech.listen_once()
        if result.ok:
            print(result.text)
            return 0
        print(f"listen> {result.message}")
        return 1

    if args.codeops:
        result = codeops.handle_console_command(args.codeops)
        print(f"codeops> {result.message}")
        return 0 if result.ok else 1

    if args.plan:
        plan = manipulation.plan(args.plan)
        print(plan.to_json())
        return 0

    if args.once:
        return _run_chat_once(args.once, brain, settings, voice)

    if args.talk:
        brain.start_thinking()
        try:
            return _run_talk_loop(brain, settings, voice, speech)
        finally:
            brain.stop_thinking()

    if args.voice_app:
        from .voice_app import run_voice_app

        return run_voice_app(settings=settings, brain=brain, voice=voice, speech=speech)

    print(
        f"{settings.bot_name} core gestart "
        f"(ai={settings.provider}, robot={settings.robot_driver}). Typ /help voor hulp."
    )
    brain.start_thinking()
    try:
        while True:
            try:
                user_text = input("jij> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0

            if not user_text:
                continue

            command_result = _handle_command(
                user_text,
                brain,
                memory,
                robot,
                system,
                codeops,
                voice,
                ears,
                sensors,
                functions,
                drive_value,
                body,
                body_input,
                body_bridge,
                reflex,
                motion,
                android_brain,
                sensorium,
                manipulation,
            )
            if command_result == "quit":
                return 0
            if command_result == "handled":
                continue

            _run_chat_once(user_text, brain, settings, voice)
    finally:
        brain.stop_thinking()

    return 0


def _run_talk_loop(
    brain: NovaBrain,
    settings: Settings,
    voice: VoiceCore,
    speech: object,
) -> int:
    voice.enabled = True
    voice.voice_only = True
    print(f"{settings.bot_name} talk-mode gestart. Zeg 'Nova stop' om te stoppen.")
    print(f"speech> {speech.status_text()}")
    if settings.talk_require_wake_word:
        print(f"talk> API-call alleen na wake-word: {settings.talk_wake_words}")

    while True:
        result = speech.listen_once()
        if not result.ok:
            if result.message != "Geen spraak gehoord.":
                print(f"listen> {result.message}")
            continue

        user_text = result.text.strip()
        if not user_text:
            continue
        if should_stop_talk_mode(user_text):
            return 0

        gate = filter_talk_request(
            user_text,
            wake_words=settings.talk_wake_words,
            require_wake_word=settings.talk_require_wake_word,
            min_request_chars=settings.talk_min_request_chars,
        )
        if not gate.should_answer:
            stored = brain.subconscious.add_observation(user_text, source="microfoon")
            if not stored and gate.reason != "geen wake-word":
                print(f"talk> lokaal genegeerd: {gate.reason}")
            continue

        _run_chat_once(gate.text, brain, settings, voice)


def _run_teacher_command(command: str, settings: Settings) -> int:
    teacher = build_teacher_core(settings)
    lowered = command.strip().lower() or "watch"
    if lowered in {"status", "state"}:
        print(f"teacher> {teacher.status_text()}")
        return 0
    if lowered in {"lessons", "lesson", "recent"}:
        print(teacher.lessons_text())
        return 0
    if lowered in {"curriculum", "school", "programma"}:
        print(teacher.curriculum_text())
        return 0
    if lowered in {"queue", "pending"}:
        pending = teacher.pending_events(limit=20)
        if not pending:
            print("teacher> geen pending trainingsitems.")
            return 0
        for event in pending:
            print(f"{event.created_at} {event.id}: {event.user_text[:90]}")
        return 0
    if lowered in {"once", "run-once", "tick"}:
        return _run_teacher_once(teacher, settings)
    if lowered in {"watch", "start", "loop"}:
        print(f"teacher> watch gestart. provider={settings.teacher_provider}, poll={settings.teacher_poll_seconds:g}s")
        while True:
            _run_teacher_once(teacher, settings)
            time.sleep(max(2.0, settings.teacher_poll_seconds))
    print("teacher> onbekend commando. Gebruik: status, once, watch, lessons, queue, curriculum.")
    return 1


def _run_teacher_once(teacher: object, settings: Settings) -> int:
    teacher_settings = replace(
        settings,
        provider=settings.teacher_provider,
        fallback_provider=settings.teacher_fallback_provider,
        openai_model=settings.teacher_model,
        max_output_tokens=settings.teacher_max_output_tokens,
        voice_only=False,
    )
    try:
        provider = build_provider(teacher_settings)
        lessons = teacher.run_once(provider=provider, provider_settings=teacher_settings)
    except Exception as exc:  # pragma: no cover - provider/network runtime path
        print(f"teacher> fout: {exc.__class__.__name__}: {exc}")
        return 1
    if not lessons:
        print("teacher> geen pending trainingsitems.")
        return 0
    for lesson in lessons:
        print(f"teacher> les {lesson.event_id}: {lesson.context_line()}")
    return 0


def _run_drive_command(
    command: str,
    drive_value: DriveValueCore,
    modules: object,
    sensorium: SensoriumCore,
    memory: MemoryStore,
) -> str:
    lowered = command.strip().lower()
    if lowered in {"live", "read", "tick"}:
        snapshot = drive_value.evaluate(
            memories=memory.list_memories(limit=12),
            module_snapshot=modules.last_snapshot,
            sensorium_snapshot=sensorium.capture_snapshot(),
        )
        return snapshot.context_text()
    if lowered in {"json", "snapshot"}:
        snapshot = drive_value.evaluate(
            memories=memory.list_memories(limit=12),
            module_snapshot=modules.last_snapshot,
            sensorium_snapshot=sensorium.capture_snapshot(),
        )
        return snapshot.to_json()
    if lowered in {"write", "save", "opslaan", "write-live"}:
        snapshot = drive_value.evaluate(
            memories=memory.list_memories(limit=12),
            module_snapshot=modules.last_snapshot,
            sensorium_snapshot=sensorium.capture_snapshot(),
        )
        return drive_value.write_snapshot(snapshot)
    return drive_value.handle_console_command(command)


def _run_chat_once(
    user_text: str,
    brain: NovaBrain,
    settings: Settings,
    voice: VoiceCore,
) -> int:
    try:
        result = brain.chat_turn(user_text)
    except Exception as exc:  # pragma: no cover - depends on provider/network
        print(f"{settings.bot_name}> Er ging iets mis: {exc}")
        return 1

    for item in result.learned:
        if not voice.voice_only:
            print(f"geleerd: {item.key} = {item.value}")

    if voice.voice_only:
        voice.speak(result.answer)
    else:
        print_wrapped(f"{settings.bot_name}> {result.answer}")
        voice.speak_auto(result.answer)
    return 0


def _handle_command(
    user_text: str,
    brain: NovaBrain,
    memory: MemoryStore,
    robot: RobotCore,
    system: SystemCore,
    codeops: object,
    voice: VoiceCore,
    ears: object,
    sensors: object,
    functions: object,
    drive_value: DriveValueCore,
    body: object,
    body_input: object,
    body_bridge: object,
    reflex: object,
    motion: object,
    android_brain: AndroidBrainCore,
    sensorium: SensoriumCore,
    manipulation: ManipulationCore,
) -> str | None:
    lowered = user_text.lower()
    if lowered in {"/quit", "/exit", "stop"}:
        return "quit"

    if lowered == "/help":
        print(
            textwrap.dedent(
                """
                Commando's:
                  /memory          toon herinneringen
                  /forget sleutel  verwijder een herinnering
                  /robot status    toon robot-core status
                  /robot arm       sta motorcommando's toe
                  /robot stop      zet motoren op 0%
                  /system status   toon systeemkoppeling
                  /system ls       lijst projectbestanden
                  /system read pad lees tekstbestand binnen projectroot
                  /system write-tested pad -- tekst  schrijf pas definitief na build/test
                  /system append-tested pad -- tekst voeg toe met build/test en rollback
                  /system validate  draai projectvalidatie
                  /system write pad -- tekst  directe schrijfroute binnen projectroot
                  /system append pad -- tekst directe appendroute binnen projectroot
                  /system shell x  shellcommando alleen als full-access aan staat
                  /codeops status  toon codeops toolstatus
                  /codeops inspect pad  lees map/bestand in projectroot
                  /codeops plan doel    maak klein patchplan
                  /codeops patch pad -- tekst  schrijf minimale patch
                  /codeops test [cmd]   run allowlisted testcommando
                  /codeops report        toon laatste codeops rapport
                  /voice status    toon spraak-core status
                  /voice say tekst spreek tekst uit
                  /thoughts        toon lokale thought-loop status
                  /presence        toon lokale presence/autonomy status
                  /sleep           toon lokale slaap/memory-maintenance
                  /sleep start     slaapstand aan: model uit, geheugen laag pitje ordenen
                  /sleep stop      slaapstand uit
                  /voice on/off    zet auto-spraak aan of uit
                  /ears status     toon linker/rechter microfoonconfig
                  /ears detect     detecteer microfoons
                  /ears configure  zet USB stereo mic als links/rechts oor
                  /ears monitor    toon live links/rechts oor-meter
                  /vision          toon vision-core status/frame
                  /sensorium       toon gecombineerde vision/hearing/body/movement state
                  /awareness       toon Nova AwarenessCore state/context
                  /neural          toon lokale neural network-laag
                  /drive           toon emergente drive/value-druklaag
                  /sensors         toon menselijke zintuigen -> machine sensor-map
                  /functions       toon menselijke functies -> Nova core/module-map
                  /body            toon complete body-runtime state
                  /body live       lees body-input en schrijf body/reflex state
                  /body-input      toon ruwe body-input signalen
                  /body-bridge     lees hardware en schrijf body-input JSON
                  /reflex          toon veilige motor-intent
                  /motion          mix virtual muscles naar actuator-targets
                  /brain           toon android brain architectuur/runtime
                  /plan opdracht   maak veilig manipulatieplan
                  /quit            stop Nova

                Leerzinnen:
                  Mijn naam is Sam
                  Noem me Sam
                  Ik hou van korte antwoorden
                  Onthoud dat ik graag Nederlands praat
                """
            ).strip()
        )
        return "handled"

    if lowered == "/robot":
        print(f"robot> {robot.status_text()}")
        return "handled"

    if lowered.startswith("/robot "):
        command = user_text.split(" ", 1)[1].strip()
        result = robot.handle_console_command(command)
        print(f"robot> {result.message}")
        return "handled"

    if lowered == "/system":
        print(f"system> {system.status_text()}")
        return "handled"

    if lowered.startswith("/system "):
        command = user_text.split(" ", 1)[1].strip()
        result = system.handle_console_command(command)
        print(f"system> {result.message}")
        return "handled"

    if lowered == "/codeops":
        result = codeops.handle_console_command("status")
        print(f"codeops> {result.message}")
        return "handled"

    if lowered.startswith("/codeops "):
        command = user_text.split(" ", 1)[1].strip()
        result = codeops.handle_console_command(command)
        print(f"codeops> {result.message}")
        return "handled"

    if lowered == "/voice":
        print(f"voice> {voice.status_text()}")
        return "handled"

    if lowered.startswith("/voice "):
        command = user_text.split(" ", 1)[1].strip()
        result = voice.handle_console_command(command)
        print(f"voice> {result.message}")
        return "handled"

    if lowered == "/ears":
        print(f"ears> {ears.status_text()}")
        return "handled"

    if lowered.startswith("/ears "):
        command = user_text.split(" ", 1)[1].strip()
        _run_ears_command(command, ears)
        return "handled"

    if lowered == "/vision":
        print(f"vision> {sensorium.vision.handle_console_command('status')}")
        return "handled"

    if lowered.startswith("/vision "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"vision> {sensorium.vision.handle_console_command(command)}")
        return "handled"

    if lowered == "/sensorium":
        print(f"sensorium> {sensorium.handle_console_command('status')}")
        return "handled"

    if lowered.startswith("/sensorium "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"sensorium> {sensorium.handle_console_command(command)}")
        return "handled"

    if lowered == "/awareness":
        print(f"awareness> {_run_awareness_command('status', brain)}")
        return "handled"

    if lowered.startswith("/awareness "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"awareness> {_run_awareness_command(command, brain)}")
        return "handled"

    if lowered == "/neural":
        print(f"neural> {brain.neural_core.handle_console_command('status')}")
        return "handled"

    if lowered.startswith("/neural "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"neural> {brain.neural_core.handle_console_command(command)}")
        return "handled"

    if lowered == "/drive":
        print(f"drive> {_run_drive_command('status', drive_value, brain.modules, sensorium, memory)}")
        return "handled"

    if lowered.startswith("/drive "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"drive> {_run_drive_command(command, drive_value, brain.modules, sensorium, memory)}")
        return "handled"

    if lowered == "/sensors":
        print(f"sensors> {sensors.handle_console_command('status')}")
        return "handled"

    if lowered.startswith("/sensors "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"sensors> {sensors.handle_console_command(command)}")
        return "handled"

    if lowered == "/functions":
        print(f"functions> {functions.handle_console_command('status')}")
        return "handled"

    if lowered.startswith("/functions "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"functions> {functions.handle_console_command(command)}")
        return "handled"

    if lowered == "/body":
        print(f"body> {_run_body_runtime_command('status', body, body_input, reflex)}")
        return "handled"

    if lowered.startswith("/body "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"body> {_run_body_runtime_command(command, body, body_input, reflex)}")
        return "handled"

    if lowered == "/body-input":
        print(f"body-input> {body_input.handle_console_command('status')}")
        return "handled"

    if lowered.startswith("/body-input "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"body-input> {body_input.handle_console_command(command)}")
        return "handled"

    if lowered == "/body-bridge":
        print(f"body-bridge> {_run_body_bridge_command('status', body_bridge, body, reflex)}")
        return "handled"

    if lowered.startswith("/body-bridge "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"body-bridge> {_run_body_bridge_command(command, body_bridge, body, reflex)}")
        return "handled"

    if lowered == "/reflex":
        print(f"reflex> {_run_reflex_command('status', body, body_input, reflex)}")
        return "handled"

    if lowered.startswith("/reflex "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"reflex> {_run_reflex_command(command, body, body_input, reflex)}")
        return "handled"

    if lowered == "/motion":
        print(f"motion> {_run_motion_command('status', motion, body, body_input, reflex)}")
        return "handled"

    if lowered.startswith("/motion "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"motion> {_run_motion_command(command, motion, body, body_input, reflex)}")
        return "handled"

    if lowered == "/brain":
        print(f"brain> {_run_android_brain_command('status', android_brain, brain.modules, sensorium, body_input, body, reflex)}")
        return "handled"

    if lowered.startswith("/brain "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"brain> {_run_android_brain_command(command, android_brain, brain.modules, sensorium, body_input, body, reflex)}")
        return "handled"

    voice_feedback = _handle_voice_feedback(lowered, voice)
    if voice_feedback:
        print(f"voice> {voice_feedback.message}")
        return "handled"

    if lowered.startswith("/plan "):
        instruction = user_text.split(" ", 1)[1].strip()
        plan = manipulation.plan(instruction)
        if voice.voice_only:
            voice.speak(plan.spoken_summary())
        else:
            print(f"plan> {plan.to_json()}")
        return "handled"

    if lowered == "/memory":
        memories = memory.list_memories()
        if not memories:
            print("Nog geen herinneringen.")
            return "handled"
        for item in memories:
            print(f"{item.key}: {item.value}")
        return "handled"

    if lowered == "/thoughts":
        print(f"thoughts> {brain.thought_status_text()}")
        context = brain.thoughts.context_text()
        if context:
            print(context)
        return "handled"

    if lowered == "/presence":
        print(f"presence> {brain.presence.handle_console_command('status')}")
        return "handled"

    if lowered.startswith("/presence "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"presence> {brain.presence.handle_console_command(command)}")
        return "handled"

    if lowered == "/sleep":
        print(f"sleep> {brain.sleep_handle_command('status')}")
        return "handled"

    if lowered.startswith("/sleep "):
        command = user_text.split(" ", 1)[1].strip()
        print(f"sleep> {brain.sleep_handle_command(command)}")
        return "handled"

    if lowered.startswith("/forget "):
        key = user_text.split(" ", 1)[1].strip().lower()
        if not key:
            print("Geef een sleutel op, bijvoorbeeld: /forget naam")
            return "handled"
        if memory.delete_memory(key):
            print(f"Vergeten: {key}")
        else:
            print(f"Niet gevonden: {key}")
        return "handled"

    return None


def _run_ears_command(command: str, ears: object) -> int:
    lowered = command.strip().lower()
    try:
        if lowered in {"status", ""}:
            print(f"ears> {ears.status_text()}")
            return 0
        if lowered == "detect":
            print(ears.detect_text())
            return 0
        if lowered in {"configure", "config", "setup"}:
            config = ears.configure_stereo_ears()
            print(
                "ears> links/rechts ingesteld: "
                f"{config.device_name} kanaal {config.left.channel}/{config.right.channel}"
            )
            return 0
        if lowered in {"monitor", "screen", "scherm"}:
            from .ear_monitor import run_ear_monitor

            return run_ear_monitor(ears.settings)
    except Exception as exc:
        print(f"ears> fout: {exc}")
        return 1

    print("ears> onbekend commando. Gebruik: status, detect, configure, monitor")
    return 1


def _run_body_runtime_command(command: str, body: object, body_input: object, reflex: object) -> str:
    lowered = command.strip().lower()
    if lowered in {"live", "read", "tick", "pipeline", "complete"}:
        sample = body_input.read_sample()
        snapshot = body.evaluate(sample.signals)
        output = reflex.evaluate(snapshot)
        return "\n".join(
            [
                _body_input_line(sample),
                _body_snapshot_line(snapshot),
                f"reflex: {reflex_output_text(output)}",
            ]
        )
    if lowered in {"write-live", "save-live", "write-complete"}:
        sample = body_input.read_sample()
        snapshot = body.evaluate(sample.signals)
        output = reflex.evaluate(snapshot)
        return "\n".join(
            [
                body.write_snapshot(snapshot),
                reflex.write_output(output),
                _body_snapshot_line(snapshot),
                f"reflex: {reflex_output_text(output)}",
            ]
        )
    return body.handle_console_command(command)


def _run_reflex_command(command: str, body: object, body_input: object, reflex: object) -> str:
    lowered = command.strip().lower()
    if lowered in {"", "status"}:
        return reflex.status_text()
    if lowered in {"live", "read", "tick"}:
        sample = body_input.read_sample()
        snapshot = body.evaluate(sample.signals)
        return reflex_output_text(reflex.evaluate(snapshot))
    if lowered in {"demo", "nominal"}:
        return reflex_output_text(reflex.evaluate(body.demo_snapshot()))
    if lowered in {"fault-demo", "fault", "veiligheid"}:
        return reflex_output_text(reflex.evaluate(body.fault_demo_snapshot()))
    if lowered in {"json", "snapshot"}:
        sample = body_input.read_sample()
        snapshot = body.evaluate(sample.signals)
        return reflex.evaluate(snapshot).to_json()
    if lowered in {"write", "save", "opslaan"}:
        sample = body_input.read_sample()
        snapshot = body.evaluate(sample.signals)
        return reflex.write_output(reflex.evaluate(snapshot))
    return "Onbekend reflex commando. Gebruik: status, live, demo, fault-demo, json, write."


def _run_motion_command(command: str, motion: object, body: object, body_input: object, reflex: object) -> str:
    command_text = command.strip()
    lowered = command_text.lower()
    if lowered in {"", "status"}:
        return motion.status_text()
    if lowered in {"map", "actuators", "actuator-map", "lijst", "list"}:
        return motion.map_text()

    if lowered in {"demo", "nominal"}:
        output = reflex.evaluate(body.demo_snapshot())
        return motion_plan_text(motion.mix(motion.demo_intents(), output))
    if lowered in {"fault-demo", "fault", "veiligheid"}:
        output = reflex.evaluate(body.fault_demo_snapshot())
        return motion_plan_text(motion.mix(motion.demo_intents(), output))

    intent_text = command_text
    if lowered.startswith("mix "):
        intent_text = command_text.split(" ", 1)[1].strip()
    elif lowered.startswith("write "):
        intent_text = command_text.split(" ", 1)[1].strip()
    elif lowered in {"live", "read", "tick", "neutral", "json", "snapshot", "write", "save", "opslaan"}:
        intent_text = ""

    intents = parse_virtual_muscle_intents(intent_text)
    sample = body_input.read_sample()
    snapshot = body.evaluate(sample.signals)
    output = reflex.evaluate(snapshot)
    plan = motion.mix(intents, output)

    if lowered in {"json", "snapshot"}:
        return plan.to_json()
    if lowered == "write" or lowered.startswith("write ") or lowered in {"save", "opslaan"}:
        return "\n".join([motion.write_plan(plan), motion_plan_text(plan)])
    if lowered.startswith("mix ") or intents or lowered in {"live", "read", "tick", "neutral"}:
        return motion_plan_text(plan)
    return (
        "Onbekend motion commando. Gebruik: status, map, demo, fault-demo, "
        "live, mix jaw_open=0.5, json, write."
    )


def _run_body_bridge_command(command: str, bridge: object, body: object, reflex: object) -> str:
    lowered = command.strip().lower()
    if lowered in {"", "status", "read", "sample", "tick", "json", "snapshot", "protocol"}:
        return bridge.handle_console_command(command)
    if lowered in {"write", "save", "opslaan"}:
        return bridge.write_sample()
    if lowered in {"live", "write-live", "pipeline", "complete"}:
        sample = bridge.read_sample()
        bridge_message = bridge.write_sample(sample)
        snapshot = body.evaluate(sample.signals)
        output = reflex.evaluate(snapshot)
        return "\n".join(
            [
                bridge_message,
                body.write_snapshot(snapshot),
                reflex.write_output(output),
                bridge_pipeline_text(bridge=bridge, snapshot=snapshot, output=output),
            ]
        )
    return "Onbekend body-bridge commando. Gebruik: status, read, json, write, live, protocol."


def _run_android_brain_command(
    command: str,
    android_brain: AndroidBrainCore,
    modules: object,
    sensorium: SensoriumCore,
    body_input: object,
    body: object,
    reflex: object,
) -> str:
    lowered = command.strip().lower()
    if lowered in {"", "status", "plan", "list", "lijst"} or lowered.startswith("detail "):
        return android_brain.handle_console_command(command)
    if lowered in {"live", "read", "tick", "runtime"}:
        sensorium_snapshot = sensorium.capture_snapshot()
        sample = body_input.read_sample()
        body_snapshot = body.evaluate(sample.signals)
        reflex_output = reflex.evaluate(body_snapshot)
        snapshot = android_brain.evaluate(
            module_snapshot=modules.last_snapshot,
            sensorium_snapshot=sensorium_snapshot,
            body_snapshot=body_snapshot,
            reflex_output=reflex_output,
        )
        return snapshot.context_text()
    if lowered in {"json", "snapshot"}:
        sensorium_snapshot = sensorium.capture_snapshot()
        sample = body_input.read_sample()
        body_snapshot = body.evaluate(sample.signals)
        reflex_output = reflex.evaluate(body_snapshot)
        return android_brain.evaluate(
            module_snapshot=modules.last_snapshot,
            sensorium_snapshot=sensorium_snapshot,
            body_snapshot=body_snapshot,
            reflex_output=reflex_output,
        ).to_json()
    if lowered in {"write", "save", "opslaan", "write-live"}:
        sensorium_snapshot = sensorium.capture_snapshot()
        sensorium.write_snapshot(sensorium_snapshot)
        sample = body_input.read_sample()
        body_snapshot = body.evaluate(sample.signals)
        reflex_output = reflex.evaluate(body_snapshot)
        snapshot = android_brain.evaluate(
            module_snapshot=modules.last_snapshot,
            sensorium_snapshot=sensorium_snapshot,
            body_snapshot=body_snapshot,
            reflex_output=reflex_output,
        )
        return android_brain.write_snapshot(snapshot)
    if lowered.startswith("text "):
        text = command.split(" ", 1)[1].strip()
        module_snapshot = modules.update(text)
        sensorium_snapshot = sensorium.capture_snapshot()
        sample = body_input.read_sample()
        body_snapshot = body.evaluate(sample.signals)
        reflex_output = reflex.evaluate(body_snapshot)
        return android_brain.evaluate(
            user_text=text,
            module_snapshot=module_snapshot,
            sensorium_snapshot=sensorium_snapshot,
            body_snapshot=body_snapshot,
            reflex_output=reflex_output,
        ).context_text()
    return "Onbekend brain commando. Gebruik: status, live, json, write, detail <regio>, text <zin>."


def _run_awareness_command(command: str, brain: NovaBrain) -> str:
    lowered = command.strip().lower()
    if lowered in {"", "status"}:
        summary = brain.awareness.get_state_summary()
        return (
            f"awareness=aan, mode={summary['mode']}, focus={summary['current_focus']}, "
            f"load={summary['load']}, confidence={summary['confidence']}, "
            f"actions={len(summary['pending_actions'])}, state_path={brain.settings.awareness_state_path}"
        )
    if lowered in {"context", "llm"}:
        return json.dumps(brain.awareness.get_llm_context(), ensure_ascii=False, indent=2)
    if lowered in {"json", "summary"}:
        return json.dumps(brain.awareness.get_state_summary(), ensure_ascii=False, indent=2)
    if lowered in {"tick", "live", "read"}:
        brain._awareness_tick("manual")
        return json.dumps(brain.awareness.get_state_summary(), ensure_ascii=False, indent=2)
    return "Onbekend awareness commando. Gebruik: status, tick, context, json."


def _body_input_line(sample: object) -> str:
    state = "ok" if sample.ok else "error"
    errors = "" if sample.ok else f", errors={len(sample.errors)}"
    return f"input: driver={sample.driver}, state={state}, signals={len(sample.signals)}{errors}"


def _body_snapshot_line(snapshot: object) -> str:
    critical = sum(1 for event in snapshot.safety_events if event.severity == "critical")
    watch = sum(1 for event in snapshot.safety_events if event.severity == "watch")
    return (
        f"body: mode={snapshot.mode}, homeostasis={snapshot.homeostasis_score:.2f}, "
        f"states={len(snapshot.states)}, critical={critical}, watch={watch}"
    )


def _handle_voice_feedback(lowered: str, voice: VoiceCore) -> object | None:
    if "te snel" in lowered or (
        "praat" in lowered and any(word in lowered for word in {"langzamer", "rustiger"})
    ):
        return voice.handle_console_command("slower")
    if "te langzaam" in lowered or (
        "praat" in lowered and "sneller" in lowered
    ):
        return voice.handle_console_command("faster")
    return None


def print_wrapped(text: str) -> None:
    prefix, _, rest = text.partition("> ")
    if rest:
        print(f"{prefix}>")
        print(textwrap.fill(rest, width=88))
    else:
        print(textwrap.fill(text, width=88))
