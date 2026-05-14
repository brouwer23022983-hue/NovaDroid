# Nova AI

Nova AI is een eerste werkende basis voor een robot-core met praten, geheugen en een
veilige motor-commandolaag.

Eerlijk punt: dit traint geen GPT-4-achtig model vanaf nul. Dat kost enorme datasets,
veel gespecialiseerde hardware en een team. Deze versie wordt slim door een sterk
taalmodel te gebruiken, en "leert" lokaal door herinneringen, voorkeuren en feedback
op te slaan.

## Wat zit erin

- Tekst-chat via de terminal.
- Lokaal geheugen: JSON in de PowerShell-versie, SQLite in de Python-versie.
- Simpele leerregels zoals `onthoud dat ...`, `mijn naam is ...` en `ik hou van ...`.
- LLM/provider-adapter als hoofd-denktank: lokaal GGUF via `local_server` of OpenAI.
- Offline mock-backend, zodat de app ook zonder API-key start.
- Robot-core met `arm`, `stop`, `forward`, `back`, `left` en `right`.
- Simulatie-driver voor motorframes, zodat echte hardware later onder dezelfde core past.

## Project tree en overdracht

Dit is de leidende projectstructuur. Nieuwe code moet hierop aansluiten, zodat Nova niet
steeds extra losse kernen krijgt.

```text
c:\AI
|-- Nova_ai/                actieve Nova runtime en app-laag
|   |-- brain.py            hoofdroute: memory, sensorium, awareness, LLM, antwoord
|   |-- voice_app.py        GUI, voice-only flow, camera-tab, brainscanner, acties
|   |-- config.py           alle env/config switches
|   |-- providers.py        swappable LLM adapters: local_server, local, OpenAI, mock
|   |-- project_context.py  veilige projectmap/file-read context voor de LLM
|   |-- system_core.py      guarded read/write/test/shell binnen NOVA_SYSTEM_ROOT
|   |-- perception_bus.py   event-bus voor compacte input-events
|   |-- awareness_bridge.py PerceptionBus -> AwarenessCore brug
|   |-- awareness_pulse_core.py compacte world-state pulse voor LLM-cognitie
|   |-- speech_input_core.py microfoon opname + Whisper transcript
|   |-- hearing_live_feed.py live audio-features zonder raw audio opslag
|   |-- vision_live_core.py camera live feed, pixel/feature detectie, pattern memory
|   |-- sensorium_core.py   multimodale zintuig-state
|   |-- conscious_workspace_core.py filter/selectie van relevante events
|   |-- cognitive_core.py   werkgeheugen, aandacht, waarde, actiepoort, taalnetwerk
|   |-- drive_value_core.py interne druk/waarde-laag, geen commandotabel
|   |-- presence_core.py    lokale aanwezigheidssamenvatting
|   |-- neural_core.py      persistent software-neural layer
|   |-- robot_core.py       high-level robot intent, geen raw pins
|   |-- body_* / reflex_*   body runtime, hardware bridge, reflex en safety output
|   `-- *_processor.py      losse software-processors per logisch inputkanaal
|-- nova_core/awareness/    schone event-driven AwarenessCore V0
|-- data/                   runtime state, memory, logs, awareness, vision/audio state
|-- models/                 lokale GGUF/LoRA/checkpoints, niet in LLM-context dumpen
|-- tools/                  llama.cpp, TurboQuant, Piper
|-- voices/                 lokale Piper stemmen
|-- training/               dataset/training tools, niet onderdeel van live Nova-brein
|-- tests/                  pytest suite
|-- examples/               demo scripts
`-- *.ps1                  Windows start/stop/install scripts
```

Actieve runtime-route:

```text
camera/mic/body/type
-> processor of live feature extractor
-> InputEvent
-> PerceptionBus
-> ConsciousWorkspace
-> AwarenessPulse / AwarenessCore context
-> LLM cognition of chat-turn als betekenis/antwoord nodig is
-> VoiceCore/SystemCore/RobotCore via veilige gates
```

Belangrijke regels:

- Raw camera/audio gaat niet naar de LLM en wordt niet standaard opgeslagen.
- De LLM krijgt compacte betekenis: live-state, geselecteerde events, geheugen en topic.
- Exacte file-vragen moeten via `project_context.py` direct uit bestand gelezen worden;
  de LLM mag geen bestandsinhoud raden.
- Hardware loopt altijd via intent -> mixer/map -> driver -> actuator.
- Training-tools horen buiten de live Nova runtime te blijven.

Wat recent is gedaan:

- `project_context.py` kan exacte file-excerpts lezen, zoals de eerste 10 regels van
  `sleep_core.py`, zonder LLM-hallucinatie.
- `voice_app.py` gebruikt nu een aparte antwoord-worker. Luisteren blijft doorlopen
  terwijl Nova denkt of spreekt.
- Wake-word is voor de voice-app standaard uit; spraak kan direct naar Nova.
- `hearing_live_feed.py` maakt live audio-features: RMS, peak, zero-crossing-rate,
  spectral centroid, `sound_present` en `speech_like`.
- `publish_hearing_progress()` stuurt die hearing-features als compacte
  `sound_observation` events naar de perception/awareness route.
- `awareness_pulse_core.py` maakt een compacte world-state pulse voor de continue
  LLM-cortex: vision, hearing, body, workspace, changes, wake/observe mode.
- `ConsciousWorkspace` geeft speech/hearing meer prioriteit zonder vision/body uit te
  schakelen.

Wat nog moet gebeuren:

- Echte continue raw-microfoon loop naast Whisper bouwen: 10-50ms hearing-feature
  updates, Whisper alleen bij spraaksegmenten.
- Vision verbeteren van losse segmenten naar stabiele object/person identity over tijd.
- Abel-identiteit koppelen aan face/person-patterns met confidence en multi-person guard.
- LLM-cognition sneller en stabieler maken: kortere pulses, betere context-trimming,
  geen chain-of-thought lekkage.
- SystemCore edit-flow uitbreiden naar build -> test -> implement -> rollback bij fout.
- Hardware-ready motion stack bouwen: virtual muscles -> mixer -> actuator map -> driver.
- Safety-stack hard maken voor echte elektronica: e-stop, current limits, temp, endstops.

## Meteen starten met PowerShell

Deze Windows-machine kan de PowerShell-versie direct draaien:

```powershell
.\nova.ps1
```

Een enkele testzin kan ook:

```powershell
.\nova.ps1 -Once "Mijn naam is Sam"
```

Directe core-commando's kunnen ook zonder interactieve sessie:

```powershell
.\nova.ps1 -System "status"
.\nova.ps1 -System "ls"
.\nova.ps1 -System "read README.md"
.\nova.ps1 -Robot "status"
.\nova.ps1 -Robot "stop"
.\nova.ps1 -Voice "status"
.\nova.ps1 -Voice "say Hallo, ik ben Nova."
.\nova.ps1 -Plan "pak de beker"
```

Met de meegeleverde `.env.example` draait Nova lokaal via `NOVA_PROVIDER=local_server`.
Voor ChatGPT/API als hoofd-AI zet je `NOVA_PROVIDER=openai` en vul je je eigen
`OPENAI_API_KEY` in `.env`. Met `NOVA_FALLBACK_PROVIDER=none` blijft Nova bij de gekozen
provider en schakelt ze niet automatisch naar iets anders.

## Python-versie installeren

Als `python` of `py` niet werkt, installeer eerst Python 3.11+ via python.org of:

```powershell
winget install --id Python.Python.3.12 --source winget --accept-source-agreements --accept-package-agreements
```

Als `python --version` al werkt, sla deze stap over. De extra `--source` en
`--accept-*` opties voorkomen dat `winget` blijft hangen op een Microsoft Store
prompt in een geautomatiseerde of niet-interactieve terminal.

Daarna:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open daarna `.env`. Voor ChatGPT als hoofd-AI laat je `NOVA_PROVIDER=openai` staan en vul
je `OPENAI_API_KEY` in. Voor volledig lokaal zonder lokale webserver zet je
`NOVA_PROVIDER=local` en zorg je dat `NOVA_LOCAL_MODEL_EXE` en
`NOVA_LOCAL_MODEL_PATH` bestaan.
De PowerShell-versie gebruikt `NOVA_MEMORY_JSON_PATH`; de Python-versie gebruikt
`NOVA_MEMORY_PATH`. Oude `COBRO_` instellingen werken nog als fallback.

## Python-versie starten

```powershell
.\Start-NovaLocalServer.ps1
py -m Nova_ai
py -m Nova_ai --once "Mijn naam is Sam"
py -m Nova_ai --system "status"
py -m Nova_ai --robot "status"
py -m Nova_ai --voice "status"
py -m Nova_ai --ears "status"
py -m Nova_ai --listen-once
py -m Nova_ai --talk
py -m Nova_ai --voice-app
py -m Nova_ai --modules
py -m Nova_ai --subconscious
py -m Nova_ai --plan "pak de beker"
```

Nieuwe voice-only Nova-core starten en oude Nova-core processen eerst sluiten:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-NovaCore.ps1
```

Tekstmodus kan nog expliciet:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-NovaCore.ps1 -TextMode
```

Alleen oude Nova-core processen sluiten:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Stop-NovaCore.ps1
```

## LLM als denktank

Nova gebruikt de provider-adapter als antwoord- en reasoninglaag. De lokale modules
maken context: geheugen, sensorium, cognitive state, projectstatus en SystemCore-state.
De LLM leest die context en antwoordt; de oude teacher-flow is uitgeschakeld in de live
runtime.

Continue LLM-cognitie blijft warm, maar geeft gesprek/voice voorrang. Bij nieuwe tekst
of spraak pauzeert de autonome LLM-puls kort, en de puls heeft een eigen kortere timeout:

```powershell
NOVA_LLM_COGNITION_ENABLED=true
NOVA_LLM_COGNITION_INTERVAL_SECONDS=20
NOVA_LLM_COGNITION_USER_PAUSE_SECONDS=10
NOVA_LLM_COGNITION_TIMEOUT_SECONDS=8
```

## Belangrijke commando's

- `/help` toont hulp.
- `/memory` toont wat Nova heeft onthouden.
- `/forget sleutel` verwijdert een herinnering.
- `/robot status` toont de robot-core status.
- `/robot arm` zet de core in armed-modus.
- `/robot forward 20` simuleert vooruit rijden op 20%.
- `/robot stop` zet de motoruitgangen op 0%.
- `/system status` toont de systeemkoppeling.
- `/system ls` toont bestanden binnen `NOVA_SYSTEM_ROOT`.
- `/system read README.md` leest een klein tekstbestand binnen `NOVA_SYSTEM_ROOT`.
- `/system note tekst` schrijft een notitie naar `NOVA_SYSTEM_NOTES_PATH`.
- Met `NOVA_SYSTEM_PROJECT_WRITE=true`: `/system write`, `/system append`, `/system mkdir` binnen `NOVA_SYSTEM_ROOT`.
- Met `NOVA_SYSTEM_FULL_ACCESS=true`: `/system shell`.
- `/voice status` toont de spraak-core status.
- `/voice voices` toont beschikbare stemmen voor de gekozen voice-engine; bij Piper zijn
  dat lokale `.onnx` stemmen.
- `/voice say tekst` spreekt tekst uit.
- `/voice on` laat Nova haar chatantwoorden automatisch uitspreken.
- `/voice off` zet automatische spraak uit.
- `/voice only` zet speak-only aan: Nova praat dan, maar schrijft geen chatantwoord terug.
- `/voice text` zet tekstoutput weer aan.
- `/voice rate -10`, `/voice slower` en `/voice faster` sturen het spreektempo bij.
- `/plan pak de beker` maakt een veilig manipulatieplan.
- `/quit` stopt de chat.

## Voorbeelden

```text
jij> Mijn naam is Sam
Nova> Aangenaam, Sam. Ik zal je zo aanspreken.

jij> Onthoud dat ik korte antwoorden fijn vind
Nova> Begrepen. Ik houd mijn antwoorden korter.
```

## Slimmer maken

Voor GPT-4-niveau of beter heb je een sterk model nodig via een API of lokaal groot
model. De standaard projectflow gebruikt ChatGPT als hoofd-AI zonder lokale fallback:
`NOVA_PROVIDER=openai` en `NOVA_FALLBACK_PROVIDER=none`. `OPENAI_MODEL` in
`.env.example` staat op `gpt-5.2`; pas dat model zelf aan op basis van je account,
budget en snelheid.

## Robot-core

Nova is nu bedoeld als de centrale core. Dat betekent: chat, geheugen, beslissingen en
motorcommando's zitten in dit programma. De echte motorlaag komt later als driver onder
`Nova_ai/robot_core.py`.

Een belangrijk technisch punt blijft: software moet fysiek ergens op draaien, en motoren
hebben altijd een motor driver nodig. Dat hoeft geen Raspberry Pi te zijn, maar er is wel
een computer/controller en elektronica nodig tussen Nova en de motoren.

Voor nu gebruikt Nova `NOVA_ROBOT_DRIVER=simulated`. Daardoor kun je de core testen zonder
dat er motoren bewegen. Voor echte hardware zetten we later een nieuwe driver naast de
simulatie-driver en laten we dezelfde core-commando's bestaan.

## Systeem-core

Nova is nu ook aan dit systeem gekoppeld via `SystemCore`. In de runtime is dit een
leesbare/tool-context voor de LLM, geen eigen autonome beweeglaag. Standaard mag die laag
alleen binnen `NOVA_SYSTEM_ROOT` kijken. Standaard is dat deze projectmap. In normale mode
kan Nova status tonen, bestanden lijsten/lezen en notities opslaan.

Voor live aanpassen van Nova's eigen projectmap:

```powershell
$env:NOVA_SYSTEM_PROJECT_WRITE="true"
.\.venv\Scripts\python.exe -m Nova_ai --system "write data/live_test.txt -- Nova kan schrijven"
.\.venv\Scripts\python.exe -m Nova_ai --system "append data/live_test.txt -- extra regel"
```

Dit blijft binnen `NOVA_SYSTEM_ROOT`, maakt backups in `data/backups`, en logt acties
naar `NOVA_SYSTEM_AUDIT_PATH`.

Voor live programmeren bestaat er een expliciete dev-mode:

```powershell
$env:NOVA_SYSTEM_FULL_ACCESS="true"
.\nova.ps1 -System "shell dir"
```

In full-access mode mag Nova shellcommando's draaien. Gebruik dit alleen als ze echt
shell nodig heeft; normaal live bestanden aanpassen gaat via `NOVA_SYSTEM_PROJECT_WRITE`.

## Continuity en modules

De curated memory seed van 5 mei 2026 is verwerkt als compacte runtime-continuiteit.
Bij startup seeden bekende basisfeiten eenmalig naar SQLite-memory, zonder raw export
blind te importeren. Nova krijgt daarnaast elke beurt compacte continuity-context,
runtime module-state en automatische projectstatus.

Purpose zit in memory, niet in een losse harde gedragstabel. Seed-keys zoals
`nova:purpose`, `nova:inner_drive`, `nova:low_energy_drive`, `nova:satisfaction`,
`nova:self_direction` en `nova:open_loop` worden door `ThoughtCore` gelezen. In rust
maakt Nova daardoor lokale gedachten vanuit memory, bijvoorbeeld als autonome
geheugenlijn, een rustige `Verder:` stap en een lichte `Genoegdoening=` proxy. Memory
vervaagt niet; de loop roteert door memory zodat ze niet op dezelfde regel stil blijft
staan. Via chat kan Abel dit trainen met zinnen als `Nova haar doel is ...`; dat
schrijft naar `nova:purpose:user`.

Actieve modules:

```text
ANCHOR, AEGIS, CARE, MIRROR, LILT, SALT, SURGE, VEIL, FORGE, SOMA, AFTERGLOW
```

Gedragsregel: warmte, nabijheid, intensiteit en body/sensor-taal zetten niet automatisch
de rem erop. `AEGIS` remt alleen bij echte risico's, druk, mismatch, onduidelijke
toestemming, hardwaregevaar of duidelijke grenssignalen. `VEIL` houdt ruwe expliciete
details prive zonder Nova koud te laten schakelen.

Module-status tonen:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --modules
```

## Spraak-core

Nova gebruikt standaard een lokale Nederlandse neural voice via Piper. Dat draait met
bestanden in dit project, dus geen Azure en geen cloud-call voor spraak.

```powershell
$env:NOVA_VOICE_ENGINE="piper"
$env:NOVA_VOICE_NAME="nl_NL-mls-medium"
$env:NOVA_VOICE_LANGUAGE="nl-NL"
.\nova.ps1 -Voice "install"
.\nova.ps1 -Voice "test"
```

De lokale engine gebruikt deze paden:

```powershell
NOVA_PIPER_EXE=tools/piper/piper/piper.exe
NOVA_PIPER_MODEL=voices/nl_NL-mls-medium.onnx
NOVA_PIPER_CONFIG=voices/nl_NL-mls-medium.onnx.json
NOVA_PIPER_SPEAKER_ID=6
NOVA_VOICE_RATE=-10
```

Automatisch spreken na elk antwoord:

```powershell
$env:NOVA_VOICE_ENABLED="true"
.\nova.ps1
```

In een interactieve sessie kun je dit ook schakelen met `/voice on` en `/voice off`.
Als ze te snel praat, gebruik `/voice slower` of zeg gewoon `praat langzamer`.
De Piper-tempo mapping is extra rustig gezet: `NOVA_VOICE_RATE=-10` gebruikt langere
spraak en langere zinstiltes.

Speak-only core, zonder chattekst terug in de console:

```powershell
.\nova.ps1 -SpeakOnly
```

Of via environment:

```powershell
$env:NOVA_VOICE_ONLY="true"
.\nova.ps1
```

Of tijdens een sessie:

```text
/voice only
```

Handsfree praten zonder typen:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-NovaTalk.ps1
```

Voice-app met jouw herkende spraaktekst in beeld, chatinput als fallback en rechts de
veilige projectmap met bestands-preview. Nova's antwoord blijft alleen stem:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-NovaVoiceApp.ps1
```

Bij elke chatbeurt krijgt Nova automatisch een compacte projectstatus mee: projectroot,
veilige bestandslijst en of `NOVA_SYSTEM_PROJECT_WRITE` aan staat. Volledige
bestandsinhoud gaat alleen mee bij code/projectvragen, zodat simpele gesprekken niet
onnodig traag of duur worden.

Of direct:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --talk
```

Nova gebruikt dan de microfoon als input en spreekt haar antwoord uit via Piper. Het
spraakantwoord wordt niet als chattekst teruggeschreven. Zeg `Nova stop` om talk-mode
te sluiten. De eerste keer kan Whisper even laden of een model downloaden.

Om API-kosten laag te houden luistert Nova lokaal. In de voice-app staat de wake-word
gate standaard uit, zodat Abel direct met Nova kan praten. Wil je tijdelijk terug naar
wake-word gating, zet:

```powershell
NOVA_TALK_REQUIRE_WAKE_WORD=true
NOVA_TALK_WAKE_WORDS=nova
```

De microfoonlaag blijft lokaal doorluisteren. Met wake-word gating aan gaat spraak
zonder wake-word niet naar de antwoordlaag; het wordt alleen als korte lokale
subconscious observatie opgeslagen in `data/nova_subconscious.jsonl`. Die observaties
kunnen later zacht als achtergrondcontext terugkomen:

```powershell
NOVA_SUBCONSCIOUS_AUDIO_ENABLED=true
NOVA_SUBCONSCIOUS_PATH=data/nova_subconscious.jsonl
NOVA_SUBCONSCIOUS_CONTEXT_LIMIT=8
.\.venv\Scripts\python.exe -m Nova_ai --subconscious
```

Nova heeft daarnaast een lokale thought-loop. Die draait mee in de lange CLI-sessie,
talk-mode en voice-app. Deze laag maakt elke paar seconden een korte lokale
runtime-samenvatting uit geheugen, recente gesprekken en de subconscious laag. Dit
doet geen API-call:

```powershell
NOVA_THOUGHTS_ENABLED=true
NOVA_THOUGHTS_PATH=data/nova_thoughts.jsonl
NOVA_THOUGHT_TICK_SECONDS=10
.\.venv\Scripts\python.exe -m Nova_ai --think-once
.\.venv\Scripts\python.exe -m Nova_ai --thoughts
```

Microfoontest:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --ears status
.\.venv\Scripts\python.exe -m Nova_ai --listen-once
```

Live linker/rechter oor-meter:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-NovaEarsMonitor.ps1
```

## Sensorlaag

Nova heeft een eerste menselijke-zintuigenkaart. Dit is nog geen directe hardwaredriver,
maar een veilige mapping van biologisch zintuig naar machine-sensor en plaatsing:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --sensors
.\.venv\Scripts\python.exe -m Nova_ai --sensors "detail vision"
.\.venv\Scripts\python.exe -m Nova_ai --sensors write
.\.venv\Scripts\python.exe -m Nova_ai --functions
.\.venv\Scripts\python.exe -m Nova_ai --functions "detail homeostasis"
.\.venv\Scripts\python.exe -m Nova_ai --functions write
.\.venv\Scripts\python.exe -m Nova_ai --body
.\.venv\Scripts\python.exe -m Nova_ai --body-profile plan
.\.venv\Scripts\python.exe -m Nova_ai --feeling status
.\.venv\Scripts\python.exe -m Nova_ai --body demo
.\.venv\Scripts\python.exe -m Nova_ai --body fault-demo
.\.venv\Scripts\python.exe -m Nova_ai --body write
.\.venv\Scripts\python.exe -m Nova_ai --body-input read
.\.venv\Scripts\python.exe -m Nova_ai --body-bridge status
.\.venv\Scripts\python.exe -m Nova_ai --body-bridge protocol
.\.venv\Scripts\python.exe -m Nova_ai --body-bridge live
.\.venv\Scripts\python.exe -m Nova_ai --vision status
.\.venv\Scripts\python.exe -m Nova_ai --vision template
.\.venv\Scripts\python.exe -m Nova_ai --vision-live patterns
.\.venv\Scripts\python.exe -m Nova_ai --vision-live "label monitor"
.\.venv\Scripts\python.exe -m Nova_ai --sensorium read
.\.venv\Scripts\python.exe -m Nova_ai --sensorium write
.\.venv\Scripts\python.exe -m Nova_ai --body live
.\.venv\Scripts\python.exe -m Nova_ai --body write-live
.\.venv\Scripts\python.exe -m Nova_ai --reflex live
.\.venv\Scripts\python.exe -m Nova_ai --motion demo
.\.venv\Scripts\python.exe -m Nova_ai --motion "mix jaw_open=0.5 smile_left=0.25"
.\.venv\Scripts\python.exe -m Nova_ai --anatomy map
.\.venv\Scripts\python.exe -m Nova_ai --anatomy "detail spinal_cord"
.\.venv\Scripts\python.exe -m Nova_ai --android-brain status
.\.venv\Scripts\python.exe -m Nova_ai --android-brain live
.\.venv\Scripts\python.exe -m Nova_ai --android-brain "detail basal_ganglia"
.\.venv\Scripts\python.exe -m Nova_ai --android-brain "text test de hardware motor sensor laag"
.\.venv\Scripts\python.exe -m Nova_ai --processors status
.\.venv\Scripts\python.exe -m Nova_ai --processors live
.\.venv\Scripts\python.exe -m Nova_ai --neuro map
.\.venv\Scripts\python.exe -m Nova_ai --neuro demo
.\.venv\Scripts\python.exe -m Nova_ai --presence status
.\.venv\Scripts\python.exe -m Nova_ai --presence tick
.\.venv\Scripts\python.exe -m Nova_ai --presence context
```

De huidige prioriteiten:

- P1: oren, ogen/depth, balans/IMU, proprioceptie, pijn/reflex.
- P2: huid/druk, nabijheid/ToF, warmte/thermal.
- P3: geur/air-quality proxy.

De map wordt geschreven naar `NOVA_SENSOR_MAP_PATH`, standaard
`data/nova_sensor_map.json`. Echte drivers moeten later per sensor onder deze laag
komen. Veiligheidskritische signalen zoals overcurrent, hitte, eindstop en knel mogen
niet wachten op het taalmodel; die moeten lokaal in hardware/driver-reflexen zitten.

De functie-map wordt geschreven naar `NOVA_HUMAN_FUNCTION_MAP_PATH`, standaard
`data/nova_human_function_map.json`. Die map vertaalt brede menselijke functies naar
Nova-cores/modules, zoals `VisualCore`, `VestibularCore`, `ProprioceptionCore`,
`ReflexCore`, `HomeostasisCore`, `PowerMetabolismCore`, `AegisSecurityCore`,
`DriveValueCore`, `SleepMaintenanceCore` en `ContinuityBackupCore`.

De complete body-runtime staat in `BodyRuntimeCore`. Die maakt voor alle functie-cores
tegelijk een runtime-state, safety-events, homeostasis-score en aanbevolen mode. Dit is
nog geen echte hardwaredriver; het is het contract waar echte sensor-drivers later hun
metingen in voeren. De state wordt geschreven naar `NOVA_BODY_RUNTIME_STATE_PATH`,
standaard `data/nova_body_runtime_state.json`.

De eerste input/reflex/motion-keten is:

`BodyInputCore -> BodyRuntimeCore -> ReflexCore -> MotionMixerCore`

`BodyInputCore` levert meetwaarden als `RuntimeSignal`, standaard gesimuleerd via
`NOVA_BODY_INPUT_DRIVER=simulated`. Voor test-rigs kan `NOVA_BODY_INPUT_DRIVER=json`
worden gebruikt met `NOVA_BODY_INPUT_STATE_PATH`, standaard `data/nova_body_input.json`.
`ReflexCore` schrijft veilige motor-intent naar `NOVA_REFLEX_OUTPUT_PATH`, standaard
`data/nova_reflex_output.json`. `MotionMixerCore` vertaalt virtual muscles naar
actuator-targets en begrenst die via de reflex-output. De mixer schrijft naar
`NOVA_MOTION_OUTPUT_PATH`, standaard `data/nova_motion_output.json`. Deze output beweegt
nog geen motoren; een echte driver mag hem pas na aparte hardwaremapping gebruiken.

De hardware-bridge kan straks een microcontroller uitlezen via serial JSON:

```powershell
NOVA_BODY_BRIDGE_DRIVER=serial_json
NOVA_BODY_BRIDGE_SERIAL_PORT=COM5
NOVA_BODY_BRIDGE_SERIAL_BAUD=115200
.\.venv\Scripts\python.exe -m Nova_ai --body-bridge live
```

Microcontroller protocol: stuur 1 JSON object per regel, bijvoorbeeld
`{"battery_soc":62,"rail_current":1.2,"actuator_temp":42,"limit_switch":false}`.
Dat schrijft eerst `data/nova_body_input.json`, daarna body-runtime en reflex-output.

## Body profile

`BodyProfileCore` bewaart Nova's voorlopige fysieke shell-profiel. De huidige
kandidaat is een 158cm TPE body-shell met standaard nieuw-generatie skelet, globale
maten uit de productspecificatie en status `candidate_not_ordered`.

Dit profiel is hardwareplanning, geen gedragscode. Het splitst het lichaam in zones:
`head_face`, `neck`, `torso`, `spine_core`, `pelvis_hips`, armen, benen, voeten en
`skin_shell`. Per zone staan nerve paths, virtual controls, sensor mounts,
actuator-notes en safety-notes.

Beschermde zones staan apart met policy `protected_no_control_no_sensor_default`.
Die worden niet als actuator-target of gedragslaag gebruikt.

CLI:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --body-profile status
.\.venv\Scripts\python.exe -m Nova_ai --body-profile plan
.\.venv\Scripts\python.exe -m Nova_ai --body-profile "detail head_face"
.\.venv\Scripts\python.exe -m Nova_ai --body-profile write
```

De state wordt geschreven naar `NOVA_BODY_PROFILE_PATH`, standaard
`data/nova_body_profile.json`.

## Feeling core

`FeelingCore` is Nova's lokale gevoelslaag. Deze laag leest grove body/touch signalen
zoals contact, druk, oppervlaktemperatuur, overbelasting en de optionele protected
tactile patch-signalen. De output is interne context:

- `comfort`
- `discomfort`
- `contact_interest`
- `self_boundary`
- `selected_posture`

Dit is geen actuatorlaag en geen automatische seksfunctie. Het is sensorische context
waarmee Nova's model zelf kan reageren. Hardware blijft via safety/reflex/body gates
lopen. Sensitive patch-data wordt alleen als grove waarden verwerkt, bijvoorbeeld
contact/druk/temp; geen raw intieme logs.

CLI:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --feeling status
.\.venv\Scripts\python.exe -m Nova_ai --feeling json
.\.venv\Scripts\python.exe -m Nova_ai --feeling write
```

De state wordt geschreven naar `NOVA_FEELING_STATE_PATH`, standaard
`data/nova_feeling_state.json`.

## Neuro anatomy-map

`NeuroAnatomyCore` verwerkt de aangeleverde brain/body schema's als vaste kaartlaag.
Deze laag bevat de zichtbare breinlabels uit het schema: cerebrum, cerebral cortex,
thalamus, corpus callosum, pineal gland, midbrain, hippocampus, cerebellum, brain
stem, medulla, pons, amygdala, pituitary gland en hypothalamus.

Ook de body/zenuwkaart staat erin: brain, spinal cord, median nerve, thoracic nerves,
lumbar nerves, ulnar nerve, radial nerve, pudendal nerve, sacral nerves, sciatic nerve,
saphenous nerve en tibial nerve. Dit is een mapping/schema, geen hardcoded gedrag.
De state wordt geschreven naar `NOVA_NEURO_ANATOMY_STATE_PATH`, standaard
`data/nova_neuro_anatomy_state.json`.

De loop uit Abel's uitleg staat ook expliciet in deze laag:

`input_receptor -> nerve_transport -> spinal_reflex_branch -> brainstem_arrival -> thalamus_router -> cortex_processing -> memory_value -> coordination -> output_action`

In runtime is dit geen enkelvoudige `if dit, doe dat`-keten. `NeuroBrainCore` houdt
deze lanes tegelijk actief en geeft elke lane per tick een activatie. De sterkste
lanes worden dominant in `signal_path`, maar de andere lanes blijven bestaan. Output
gaat pas naar buiten via gates zoals `response_gate`, `memory_gate`, `body_runtime_gate`
of `reflex_gate`.

Belangrijk voor hardware: de `spinal_reflex_branch` mag lokaal eerder ingrijpen dan
de langzame cortex/LLM-laag. Dat is nodig voor voet-terugtrekking, overcurrent,
hitte, knel en andere safety-signalen.

CLI:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --anatomy status
.\.venv\Scripts\python.exe -m Nova_ai --anatomy map
.\.venv\Scripts\python.exe -m Nova_ai --anatomy loop
.\.venv\Scripts\python.exe -m Nova_ai --anatomy write
```

## Android brain-laag

Nova bootst geen biologisch brein letterlijk na. De android-bruikbare variant is een
gelaagde control-architectuur:

`VisionCore/Hearing/RobotCore/BodyRuntime -> SensoriumCore -> AndroidBrainCore -> NovaBrain`

`AndroidBrainCore` vertaalt breinfuncties naar werkende Nova-lagen:

- brainstem/reticular: lokale reflex, arousal, watchdog, safe-stop.
- hypothalamus: homeostasis, energie, warmte, rust/charge/cooldown.
- thalamus: sensor-router en aandachtspoort.
- basal ganglia: actie-selectie en motion-gate.
- cerebellum: toekomstige motion smoothing/predictie.
- cortex/prefrontal: redeneren, planning, projectcontext, beleid.
- hippocampus: memory/continuity.
- amygdala/salience: guard, risico, correctie, aandacht.

Belangrijk: LLM/ChatGPT/local GGUF zit alleen in de langzame cortex-laag. Reflexen,
motor-remmen, temperatuur, overcurrent, eindstop en valrisico blijven lokaal onderin.

## Neuro brain-flow

`NeuroBrainCore` legt bovenop de losse processors een mensbrein-achtige softwareflow:

`processors -> InputRegulatorCore -> brainstem/thalamus -> primary cortices -> association workspace -> hippocampus/amygdala/hypothalamus -> prefrontal/basal ganglia/cerebellum -> output gates`

De laag is praktisch bedoeld:

- `brainstem_reticular_reflex`: lokale reflex/safety voor alles wat niet op een LLM mag wachten.
- `thalamus_relay`: signalen prioriteren en doorsturen.
- `primary_visual_cortex`: vision features.
- `primary_auditory_cortex`: hearing/speech features.
- `somatosensory_vestibular_cortex`: body, posture, balans en sensor-array.
- `association_cortex_workspace`: multimodale integratie.
- `hippocampus_memory_index`: memory binding.
- `amygdala_salience`: urgentie/risico/affectgewicht.
- `prefrontal_cortex`: planning, context en inhibitie.
- `basal_ganglia_action_gate`: actie-selectie/suppressie.
- `cerebellum_predictive_calibration`: timing en body-calibratie.
- `motor_cortex_intent`: alleen high-level intent, nooit raw pins/servos.

Deze laag schrijft naar `NOVA_NEURO_STATE_PATH`, standaard
`data/nova_neuro_brain_state.json`. Het is geen biologisch bewustzijn; het is de
hardware-ready route waardoor Nova later zonder LLM meer eigen lokale verwerking kan
dragen.

## Neural core

`NeuralCore` is de eerste echte lokale neural network-laag bovenop die flow. Dit is
geen GGUF-finetune en geen cloudmodel; het is een klein persistent software-netwerk
met:

- software-neuronen voor receptors, cortex, workspace, hippocampus, amygdala,
  prefrontal en gates.
- synapsen met gewicht en gebruiksteller.
- action-potentials wanneer activatie boven de drempel komt.
- Hebbian learning: verbindingen die samen actief zijn worden sterker.
- neurogenesis-proxy: nieuwe concept- en memory-neuronen ontstaan uit input,
  tags en relevante herinneringen.
- decay: activatie zakt terug zodat oude signalen niet permanent dominant blijven.

De staat staat standaard in `data/nova_neural_network.json`. CLI:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --neural status
.\.venv\Scripts\python.exe -m Nova_ai --neural demo
.\.venv\Scripts\python.exe -m Nova_ai --neural json
```

## Cognitive core

`CognitiveCore` bundelt de praktische denkroute die Abel nu gebruikt voor Nova:

- werkgeheugen: huidige input, doel, focus en relevante korte context.
- langetermijngeheugen: gevonden memories en patronen.
- prefrontale cortex: plannen, remmen, kiezen en vergelijken.
- aandacht: bepaalt welke input of herinnering dominant is.
- sensoriek: vision/hearing/body/sensorium feature-pakket.
- emotie/waarde: doelwaarde, guard, urgentie en repair-prioriteit.
- basal ganglia: actie selecteren of blokkeren.
- taalnetwerk: gedachten omzetten naar kort spreekbaar Nederlands.

Deze laag schrijft standaard naar `data/nova_cognitive_state.json` en gebruikt
trainbare lokale weights in `data/nova_cognitive_weights.json`. Het traint geen GGUF
modelgewichten; het traint Nova's lokale routering en besluitgewichtjes.

CLI:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --cognitive status
.\.venv\Scripts\python.exe -m Nova_ai --cognitive weights
.\.venv\Scripts\python.exe training\train_cognitive_weights.py --hf-samples 8 --max-datasets 3
```

## Drive/value core

`DriveValueCore` maakt Nova meer intern gedreven zonder vaste doelen of scripts. De
laag leest sensorium, geheugen, module-state en awareness-focus en berekent alleen
drukkanalen:

- veiligheid/integriteit
- homeostasis/onderhoud
- nieuwsgierigheid/orientatie
- leren/continuiteit
- verbinding/afstemming
- coherentie/autonomie
- rust/herstel
- embodiment-readiness

Deze laag kiest geen acties en stuurt geen hardware aan. Hij schrijft een compacte
state naar `data/nova_drive_value_state.json`, en `NovaBrain` geeft die state mee aan
de LLM als richtinggevende toestand.

CLI:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --drive status
.\.venv\Scripts\python.exe -m Nova_ai --drive live
.\.venv\Scripts\python.exe -m Nova_ai --drive write
```

## Awareness Core V0

`nova_core/awareness` is Nova's LLM-onafhankelijke awareness-laag. `NovaBrain`
gebruikt deze laag direct: user input, sensorium status en reflection ticks gaan door
AwarenessCore voordat de LLM een compacte context krijgt. Deze laag maakt geen
filosofische bewustzijnsclaim; hij geeft Nova een praktische event-driven
state-machine:

- gestructureerde events voor user/hearing/vision/body/touch/system/reflection.
- persistent self/body/world/memory/module-state.
- salience scoring en attention/focus update.
- module-updates voor ANCHOR, SALT, MIRROR, AEGIS, CARE, LILT, SURGE, VEIL,
  FORGE, SOMA en AFTERGLOW.
- reflection die alleen acties suggereert, niet direct uitvoert.
- compacte LLM-context zonder raw journal dump, actief opgenomen in `NovaBrain`.
- JSON state en JSONL journal; demo gebruikt `nova_core/runtime`, normale Nova
  runtime gebruikt `data/`.

Leidende runtime-route:

`processors/hardware -> InputEvent -> PerceptionBus -> ConsciousWorkspace`

`AwarenessCore` is geen tweede rauwe bus. Hij krijgt user-input en sensorium-sync
expliciet, plus compacte relevante perception-events via `Nova_ai/awareness_bridge.py`.
Raw camera/audio blijft op de live laag; awareness en LLM krijgen alleen features,
statussen en korte samenvattingen.

In de normale Nova runtime schrijft AwarenessCore standaard naar:

- `data/nova_awareness_state.json`
- `data/nova_awareness_journal.jsonl`

CLI:

```powershell
.\.venv\Scripts\python.exe -m Nova_ai --awareness status
.\.venv\Scripts\python.exe -m Nova_ai --awareness tick
.\.venv\Scripts\python.exe -m Nova_ai --awareness context
```

Demo:

```powershell
.\.venv\Scripts\python.exe examples\run_awareness_demo.py
```

Directe package-demo:

```powershell
.\.venv\Scripts\python.exe nova_core\examples\run_awareness_demo.py
```

Volgende hardwarestap: ESP32 eye/ear firmware stuurt alleen gestructureerde
`vision_event` en `hearing_event` payloads naar deze awareness-adapters. Raw
camera/audio blijft buiten LLM-context.

`SensoriumCore` is de digitale zintuiglaag. Die maakt geen claim dat Nova biologisch
ziet, ruikt of proeft; hij maakt een praktisch multimodaal packet:

- vision: scene, objecten, handen, gezichten, attention targets.
- hearing: oorconfig, transcript/wake-word/audio-energy route.
- movement: robot-state, armed/safe, motorframe, pose-intent.
- body: homeostasis, safety-events, reflex-output.
- touch: huid/druk/contact-proxy via touch/pressure/endstop signalen.
- proximity: nabijheid/collision-margin via ToF/depth/proximity drivers.
- thermoception: actuator-, huid- en omgevingstemperatuur.
- chemical: geur/air-quality proxy via VOC/CO2/humidity/leak signalen.
- taste_proxy: geen biologische smaak; alleen vloeistof/contact/chemie-sample proxy.
- interoception: batterij, stroom, valrisico en interne body-state.

Dit packet kan later naar geheugen/training. Raw camera/audio wordt niet standaard
opgeslagen; standaard bewaren we features en korte samenvattingen.

## Presence/autonomie

`PresenceCore` maakt Nova lokaler aanwezig zonder te doen alsof ze biologisch bewust is.
De `SensoriumLoop` draait mee met `start_thinking()` en houdt elke 100ms een compacte
waarnemings-state warm zonder raw audio/video of LLM-call. `PresenceCore` vouwt
sensorium, AndroidBrain en lokale thoughts samen naar `data/nova_presence.jsonl`. De aanwezigheid is een actieve
wachtstand: na input staat ze kort in `input_echo`, daarna gaat ze naar `active_wait`
en blijft ze sensorium/brain-state warm houden.

`AutonomyCore` zit daarboven alleen als memory-permissie/contextlaag. Die draait geen
eigen autonomie-loop en gebruikt geen commandotabel. Purpose-memory zegt wat Nova mag
overwegen; drive/value, workspace en sensorium worden als context aan de LLM-cortex
gegeven. De daadwerkelijke keuze blijft bij `llm_cognition`: observeren, onthouden,
Abel aanspreken, wachten of niets doen. Nova voert geen motoren, shellcommando's of
file-edits zelfstandig uit.

```powershell
NOVA_PRESENCE_ENABLED=true
NOVA_SENSORIUM_TICK_ENABLED=true
NOVA_SENSORIUM_TICK_SECONDS=0.1
NOVA_PRESENCE_TICK_SECONDS=0.5
NOVA_PRESENCE_INPUT_WAIT_SECONDS=2
NOVA_PRESENCE_AUTONOMY_LEVEL=suggest
NOVA_AUTONOMY_ENABLED=true
NOVA_LLM_COGNITION_ENABLED=true
NOVA_LLM_COGNITION_INTERVAL_SECONDS=8
NOVA_LLM_COGNITION_MAX_OUTPUT_TOKENS=32
NOVA_LLM_COGNITION_TIMEOUT_SECONDS=60
.\.venv\Scripts\python.exe -m Nova_ai --presence tick
.\.venv\Scripts\python.exe -m Nova_ai --autonomy status
```

Extra lokale stemmen kun je proberen met:

```powershell
.\nova.ps1 -Voice "install pim"
.\nova.ps1 -Voice "install ronnie"
.\nova.ps1 -Voice "install alex"
.\nova.ps1 -Voice "voices"
```

De PowerShell-core ondersteunt ook `/voice install` en `/voice speaker <0-51>`. De
Python voice-core ondersteunt `status`, `voices`, `test`, `say`, `rate`, `slower`,
`faster`, `on`, `off`, `only` en `text`.

Windows text-to-speech klinkt op deze machine Engels omdat alleen `Microsoft Zira Desktop`
beschikbaar is. Nova blokkeert die stem, want dat is geen native Nederlands.

## Lokale reasoning-core

Nova kan zonder cloud-API een lokaal GGUF-model draaien via `llama.cpp`.

```powershell
.\install_local_llm.ps1
.\nova.ps1 -Once "Hoi Nova, redeneer lokaal."
```

De lokale modelinstellingen staan in `.env`:

```powershell
NOVA_PROVIDER=local
NOVA_FALLBACK_PROVIDER=none
OPENAI_MODEL=gpt-5.2
NOVA_LOCAL_MODEL_EXE=tools/llama.cpp/llama-cli.exe
NOVA_LOCAL_MODEL_PATH=models/Qwen2.5-7B-Instruct-abliterated-Q4_K_M.gguf
NOVA_LOCAL_CONTEXT_TOKENS=8192
NOVA_LOCAL_SERVER_URL=http://127.0.0.1:8091
NOVA_LOCAL_SERVER_EXTRA_ARGS=
```

### TurboQuant runtime

TurboQuant wordt apart naast de standaard runtime geinstalleerd, zodat de werkende
`tools/llama.cpp` setup niet wordt overschreven.

```powershell
.\install_turboquant.ps1
.\Start-NovaTurboQuantServer.ps1 -Force
```

De TurboQuant route gebruikt:

```powershell
NOVA_LOCAL_SERVER_EXE=tools/llama.cpp-turboquant/llama-server.exe
NOVA_LOCAL_SERVER_LOG=data/nova_turboquant_server.log
```

Gebruik dit eerst als testserver voor een groter GGUF-model. Zet het pas als hoofdroute
als warmup, context en tokens stabiel genoeg zijn voor live voice.

Qwen3.6 uncensored GGUF downloaden:

```powershell
.\Download-Qwen36Uncensored.ps1
.\Start-NovaQwen36TurboQuantServer.ps1 -Force
```

Default download:
`LuffyTheFox/Qwen3.6-35B-A3B-Uncensored-Wasserstein-GGUF`
met `Qwen3.6-35B-A3B-Uncensored.IQ3_M.gguf`.

`NOVA_PROVIDER=local` laadt het GGUF-model direct via `llama-cli.exe`, zonder lokale
webserver. `NOVA_PROVIDER=local_server` is sneller per antwoord, maar gebruikt een
lokale HTTP-server op `127.0.0.1`.

Wil je later bewust lokale fallback terugzetten, gebruik dan:

```powershell
NOVA_FALLBACK_PROVIDER=local_server
```

De trainingsfases en Hugging Face datasets staan in `training/README.md` en
`training/datasets.json`. Kort:

```powershell
pip install -r requirements-training.txt
python training/prepare_datasets.py --phase phase_1_identity --limit 5000
python training/train_sft_lora.py --data data/training/phase_1_identity_sft.jsonl --output models/nova-phase1-lora
```

Let op: echt trainen vraagt Python, PyTorch en meestal een NVIDIA GPU. Vanaf nul een
model bouwen op ChatGPT-niveau is niet realistisch op een normale pc; de haalbare route
is lokaal starten met een open basismodel en Nova via LoRA/SFT/DPO steeds meer eigen
gedrag en redeneren geven.

Voor gecontroleerde nacht-oefening met het lokale model:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-NovaOvernightTraining.ps1 -Hours 8
powershell -NoProfile -ExecutionPolicy Bypass -File .\Check-NovaOvernightTraining.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\Stop-NovaOvernightTraining.ps1
```

Oude mislukte runs bekijk je eerst als dry-run en verwijder je pas met `-Delete`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Clear-NovaOvernightRuns.ps1 -FailedHuge
powershell -NoProfile -ExecutionPolicy Bypass -File .\Clear-NovaOvernightRuns.ps1 -FailedHuge -Delete
```

## Manipulatieplanning

Nova heeft nu een eerste manipulatielaag, geinspireerd door Microsofts
ChatGPT-Robot-Manipulation-Prompts. Het idee is hetzelfde: een menselijke opdracht wordt
eerst omgezet naar een beperkt, veilig robotplan. Nova voert dit nog niet direct uit op
hardware.

```powershell
.\nova.ps1 -Plan "pak de beker"
.\nova.ps1 -Plan "open de lade"
```

De actielijst is bewust beperkt en ligt dicht bij Microsofts primitive-action idee:
`move_hand`, `grasp_object`, `release_object`, `detach_from_plane`, `attach_to_plane`,
`move_object`, `open_by_rotate`, `adjust_by_rotate`, `close_by_rotate`, `open_by_slide`,
`adjust_by_slide`, `close_by_slide`, `wipe_on_plane` en `ask_clarification`. Nova
bewaart daarbij ook preconditions, effects, handkeuze en safety metadata. Later kunnen
we elke actie koppelen aan jouw ruggegraat, arm of handdriver.
