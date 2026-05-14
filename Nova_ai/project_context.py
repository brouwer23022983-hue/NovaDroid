from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

from .config import Settings


MAX_CONTEXT_CHARS = 18_000
MAX_FILE_CHARS = 5_000
MAX_TREE_ITEMS = 500
MAX_OVERVIEW_FILES = 80
MAX_SYMBOLS_PER_FILE = 8


@dataclass(frozen=True)
class ProjectFileExcerpt:
    rel_path: str
    start_line: int
    line_count: int
    total_lines: int
    text: str

PROJECT_LANGUAGE_PATTERNS = (
    "lokale code",
    "code inzien",
    "eigen code",
    "je code",
    "jouw code",
    "broncode",
    "bestand",
    "bestanden",
    "file",
    "files",
    "script",
    "scripts",
    "projectmap",
    "projectstatus",
    "project status",
    "projectoverzicht",
    "project overzicht",
    "hele project",
    "heel project",
    "elk bestand",
    "elke bestand",
    "alle bestanden",
    "alles nakijken",
    "alles na",
    "al je code",
    "al jouw code",
    "alle code",
    "volledige code",
    "hele code",
    "codebase",
    "repo",
    "repository",
    "nova_ai",
    "brain.py",
    "readme",
    "core aanpassen",
    "core verbeteren",
    "upgrade",
    "upgrades",
    "upgraden",
    "mogelijke upgrades",
    "verbetering",
    "verbeteringen",
    "kan beter",
    "uit te voeren",
    "systeem inzien",
    "systeem in te zien",
    "systeem bekijken",
    "systeem verbeteren",
    "eigen systeem",
    "jouw systeem",
    "jou systeem",
)

PROJECT_LANGUAGE_TOKENS = {
    "code",
    "kode",
    "broncode",
    "bestand",
    "bestanden",
    "file",
    "files",
    "script",
    "scripts",
    "project",
    "projectmap",
    "projectstatus",
    "projectoverzicht",
    "status",
    "overzicht",
    "codebase",
    "repo",
    "repository",
    "core",
    "upgrade",
    "upgrades",
    "upgraden",
    "verbetering",
    "verbeteringen",
    "verbeter",
}

DEFAULT_FILES = (
    "Nova_ai/brain.py",
    "Nova_ai/project_context.py",
    "Nova_ai/system_core.py",
    "Nova_ai/providers.py",
    "Nova_ai/cli.py",
    "Nova_ai/config.py",
    "README.md",
)

VOICE_FILES = (
    "Nova_ai/voice_app.py",
    "Nova_ai/voice_core.py",
    "Nova_ai/speech_input_core.py",
)

ALLOWED_EXTENSIONS = {".py", ".ps1", ".md", ".txt", ".json", ".toml", ".yml", ".yaml"}
EXCLUDED_DIRS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "data",
    "models",
    "tools",
    "training",
    "voices",
}
EXCLUDED_NAMES = {
    ".env",
    ".env.example",
    "requirements-training.txt",
    "stdout",
}
EXCLUDED_FILE_PATTERNS = (
    re.compile(r"^(start|stop|check|pause|resume|clear)-nova.*training.*\.ps1$", re.IGNORECASE),
)


def should_include_project_context(text: str) -> bool:
    return project_language_signal(text) >= 0.50


def is_broad_project_request(text: str) -> bool:
    return broad_project_signal(text) >= 0.60


def project_language_signal(text: str) -> float:
    """Return how strongly the current language points at Nova's project/code.

    This is deliberately a continuous attention signal, not a command table.
    The brain can combine it with memory, recent focus and module state.
    """

    lowered = text.lower()
    if not lowered.strip():
        return 0.0

    score = 0.0
    if any(pattern in lowered for pattern in PROJECT_LANGUAGE_PATTERNS):
        score = max(score, 0.74)

    tokens = set(re.findall(r"[a-z0-9_]+", lowered))
    matches = tokens & PROJECT_LANGUAGE_TOKENS
    if matches:
        score = max(score, min(0.72, 0.42 + (0.10 * len(matches))))

    if re.search(r"\b(nova_ai|brain\.py|voice_app\.py|system_core\.py|\.ps1|\.py|\.md)\b", lowered):
        score = max(score, 0.82)
    if {"verbeter", "upgrade", "upgraden"} & tokens and {"doe", "probeer", "uitvoeren"} & tokens:
        score = max(score, 0.66)
    return min(1.0, score)


def broad_project_signal(text: str) -> float:
    """Return how strongly the input asks for project-wide context."""

    lowered = text.lower()
    if not lowered.strip():
        return 0.0
    broad_phrases = (
        "hele project",
        "heel project",
        "projectstatus",
        "project status",
        "projectoverzicht",
        "project overzicht",
        "elk bestand",
        "elke bestand",
        "alle bestanden",
        "alles nakijken",
        "alles na",
        "al je code",
        "al jouw code",
        "alle code",
        "volledige code",
        "hele code",
        "codebase",
    )
    if any(phrase in lowered for phrase in broad_phrases):
        return 0.86

    tokens = set(re.findall(r"[a-z0-9_]+", lowered))
    breadth = {"al", "alles", "alle", "elk", "elke", "heel", "hele", "volledig", "volledige"}
    domain = {"project", "code", "core", "bestanden", "files", "repo", "repository"}
    if tokens & breadth and tokens & domain:
        return 0.72
    if "project" in tokens and tokens & {"status", "overzicht", "structuur", "map"}:
        return 0.72
    return 0.0


def build_project_context(
    settings: Settings,
    user_text: str,
    *,
    force: bool = False,
    broad: bool = False,
    include_file_contents: bool = True,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    max_file_chars: int = MAX_FILE_CHARS,
    max_index_files: int | None = None,
) -> str:
    if not force and not should_include_project_context(user_text):
        return ""

    root = settings.system_root_path.resolve()
    if not root.exists() or not root.is_dir():
        return "Projectroot bestaat niet of is geen directory."

    candidates = _safe_project_files(root)
    broad_scan = broad or is_broad_project_request(user_text)
    selected = _select_files(root, candidates, user_text)
    tree = _project_tree(candidates)

    sections = [
        f"Projectroot: {root}",
        "Deze context is lokaal gelezen en veilig gefilterd. Secrets zoals .env, data, modellen en logs zijn niet meegestuurd.",
    ]

    if broad_scan:
        sections.append(_project_wide_index(root, list(candidates), candidates, max_files=max_index_files))
        if not include_file_contents:
            sections.append(
                "Compacte lokale projectstatus: alle veilige bestanden zijn meegeteld/geindexeerd; "
                "volledige inhoud wordt pas bij focus/deep-read meegestuurd."
            )

    if selected:
        sections.append(_inspection_summary(root, selected, candidates))
        if include_file_contents:
            sections.append("Geselecteerde bestandsinhoud:")
            for rel_path in selected:
                path = candidates.get(rel_path)
                if path is None:
                    continue
                sections.append(_file_section(root, path, max_chars=max_file_chars))
        else:
            sections.append(
                "Geselecteerde bestandsinhoud niet meegestuurd in deze compacte lokale projectstatus. "
                "Bestanden blijven zichtbaar en via SystemCore leesbaar."
            )
    else:
        sections.append("Geen specifieke bestandsinhoud geselecteerd.")

    sections.extend(
        [
            "Projectbestanden:",
            tree or "Geen veilige projectbestanden gevonden.",
        ]
    )

    context = "\n\n".join(sections).strip()
    if len(context) > max_context_chars:
        context = context[:max_context_chars].rstrip() + "\n[projectcontext afgekapt]"
    return context


def selected_project_files(
    settings: Settings,
    user_text: str,
    *,
    force: bool = False,
    broad: bool = False,
) -> list[str]:
    if not force and not should_include_project_context(user_text):
        return []

    root = settings.system_root_path.resolve()
    if not root.exists() or not root.is_dir():
        return []

    candidates = _safe_project_files(root)
    if broad or is_broad_project_request(user_text):
        return list(candidates)
    return _select_files(root, candidates, user_text)


def build_project_overview(settings: Settings, *, max_files: int = MAX_OVERVIEW_FILES) -> str:
    root = settings.system_root_path.resolve()
    if not root.exists() or not root.is_dir():
        return f"Projectroot: {root}\nStatus: projectroot bestaat niet of is geen directory."

    files = list_safe_project_files(settings)
    write_state = "aan" if settings.system_project_write or settings.system_full_access else "uit"
    full_state = "aan" if settings.system_full_access else "uit"
    shown = files[:max_files]
    hidden_count = max(0, len(files) - len(shown))

    lines = [
        f"Projectroot: {root}",
        "Compacte lokale projectstatus: overzicht van veilige bestanden en projectmodus.",
        f"Veilige projectbestanden zichtbaar: {len(files)}",
        f"Project-write: {write_state}",
        f"Full-access shell: {full_state}",
        "Regel: lezen/schrijven blijft binnen NOVA_SYSTEM_ROOT; secrets, .env, data, modellen, voices, tools en venv zijn verborgen.",
        "Bestanden:",
    ]
    lines.extend(f"- {path}" for path in shown)
    if hidden_count:
        lines.append(f"... {hidden_count} extra veilige bestanden niet in deze compacte lijst")
    return "\n".join(lines)


def list_safe_project_files(settings: Settings) -> list[str]:
    root = settings.system_root_path.resolve()
    if not root.exists() or not root.is_dir():
        return []
    return list(_safe_project_files(root).keys())


def read_safe_project_file(settings: Settings, rel_path: str, *, max_chars: int = MAX_FILE_CHARS) -> str:
    root = settings.system_root_path.resolve()
    if not root.exists() or not root.is_dir():
        return "Projectroot bestaat niet of is geen directory."

    normalized = rel_path.strip().replace("\\", "/").strip("/")
    candidates = _safe_project_files(root)
    path = candidates.get(normalized)
    if path is None:
        return "Bestand is niet gevonden of is niet veilig om in dit paneel te tonen."

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "Bestand lijkt geen UTF-8 tekstbestand."
    except OSError as exc:
        return f"Kon bestand niet lezen: {exc}"

    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n[bestand afgekapt]"
    return text


def read_requested_project_file_excerpt(
    settings: Settings,
    user_text: str,
    *,
    default_lines: int = 10,
    max_lines: int = 80,
) -> ProjectFileExcerpt | None:
    """Read exact file lines when Abel asks for a concrete file excerpt.

    This is intentionally deterministic. Exact code/file questions should not
    depend on the language model guessing from memory.
    """

    if not _looks_like_file_excerpt_request(user_text):
        return None

    root = settings.system_root_path.resolve()
    if not root.exists() or not root.is_dir():
        return None

    candidates = _safe_project_files(root)
    requested = _requested_project_file(candidates, user_text)
    if not requested:
        return None

    path = candidates.get(requested)
    if path is None:
        return None

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError):
        return None

    line_count = _requested_line_count(user_text, default=default_lines, max_lines=max_lines)
    start_line = 1
    excerpt_lines = lines[:line_count]
    return ProjectFileExcerpt(
        rel_path=requested,
        start_line=start_line,
        line_count=len(excerpt_lines),
        total_lines=len(lines),
        text="\n".join(excerpt_lines),
    )


def _looks_like_file_excerpt_request(text: str) -> bool:
    lowered = text.lower()
    if not _requested_file_mentions(text):
        return False
    if any(phrase in lowered for phrase in ("eerste", "begin", "bovenkant", "kop van", "first")) and any(
        word in lowered for word in ("regel", "regels", "line", "lines")
    ):
        return True
    return False


def _requested_file_mentions(text: str) -> list[str]:
    return [
        match.group(1).strip(".,;:!?\"'()[]{}").replace("\\", "/")
        for match in re.finditer(
            r"([A-Za-z0-9_.\-/\\]+\.(?:py|ps1|md|txt|json|toml|ya?ml))",
            text,
            re.IGNORECASE,
        )
    ]


def _requested_project_file(candidates: dict[str, Path], text: str) -> str | None:
    mentions = _requested_file_mentions(text)
    if not mentions:
        return None

    lowered_candidates = {rel_path.lower(): rel_path for rel_path in candidates}
    for mention in mentions:
        normalized = mention.strip("/").lower()
        direct = lowered_candidates.get(normalized)
        if direct:
            return direct

    basename = Path(mentions[0]).name.lower()
    matches = [rel_path for rel_path in candidates if Path(rel_path).name.lower() == basename]
    if len(matches) == 1:
        return matches[0]
    return None


def _requested_line_count(text: str, *, default: int, max_lines: int) -> int:
    lowered = text.lower()
    digit_match = re.search(r"\b(?:eerste|first)\s+(\d{1,3})\s+(?:regels?|lines?)\b", lowered)
    if digit_match:
        return max(1, min(max_lines, int(digit_match.group(1))))

    number_words = {
        "een": 1,
        "twee": 2,
        "drie": 3,
        "vier": 4,
        "vijf": 5,
        "zes": 6,
        "zeven": 7,
        "acht": 8,
        "negen": 9,
        "tien": 10,
        "elf": 11,
        "twaalf": 12,
        "twintig": 20,
    }
    word_match = re.search(r"\b(?:eerste|first)\s+([a-zé]+)\s+(?:regels?|lines?)\b", lowered)
    if word_match:
        value = number_words.get(word_match.group(1))
        if value is not None:
            return max(1, min(max_lines, value))
    return max(1, min(max_lines, default))


def _safe_project_files(root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            rel = path.relative_to(root)
        except ValueError:
            continue
        if _is_excluded(rel):
            continue
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        files[str(rel).replace("\\", "/")] = path
    return dict(sorted(files.items(), key=lambda item: item[0].lower()))


def _is_excluded(rel_path: Path) -> bool:
    parts = {part.lower() for part in rel_path.parts}
    if parts & EXCLUDED_DIRS:
        return True
    name = rel_path.name.lower()
    return (
        name in EXCLUDED_NAMES
        or name.startswith(".env")
        or any(pattern.match(rel_path.name) for pattern in EXCLUDED_FILE_PATTERNS)
    )


def _select_files(root: Path, candidates: dict[str, Path], user_text: str) -> list[str]:
    del root
    lowered = user_text.lower().replace("\\", "/")
    selected: list[str] = []

    for rel_path in candidates:
        rel_lower = rel_path.lower()
        name_lower = Path(rel_path).name.lower()
        if rel_lower in lowered or name_lower in lowered:
            selected.append(rel_path)

    if any(word in lowered for word in ("voice", "stem", "spraak", "microfoon", "talk")):
        for rel_path in VOICE_FILES:
            normalized = rel_path.replace("\\", "/")
            if normalized in candidates and normalized not in selected:
                selected.append(normalized)

    for rel_path in DEFAULT_FILES:
        normalized = rel_path.replace("\\", "/")
        if normalized in candidates and normalized not in selected:
            selected.append(normalized)

    return selected[:8]


def _inspection_summary(root: Path, selected: list[str], candidates: dict[str, Path]) -> str:
    lines = [
        "Actuele code-inspectie:",
        "Deze inspectie is lokaal gegenereerd voordat het antwoord wordt gemaakt.",
        "Gelezen bestanden:",
    ]
    for rel_path in selected:
        path = candidates.get(rel_path)
        if path is None:
            continue
        lines.append(f"- {_file_inspection_line(root, path)}")

    focus = _inspection_focus(selected)
    if focus:
        lines.extend(["Concrete focuspunten:", *[f"- {item}" for item in focus]])
    return "\n".join(lines)


def _project_wide_index(
    root: Path,
    files: list[str],
    candidates: dict[str, Path],
    *,
    max_files: int | None = None,
) -> str:
    shown = files if max_files is None else files[: max(0, max_files)]
    hidden_count = max(0, len(files) - len(shown))
    lines = [
        "Projectbrede index:",
        f"Alle {len(files)} veilige projectbestanden zijn geindexeerd voor deze inspectie.",
        "Voor diepe inhoud kiest Nova daarna een focus-set; elk veilig bestand blijft via SystemCore leesbaar/bewerkbaar.",
        "Bestandsindex:",
    ]
    for rel_path in shown:
        path = candidates.get(rel_path)
        if path is None:
            continue
        lines.append(f"- {_file_inspection_line(root, path)}")
    if hidden_count:
        lines.append(f"... {hidden_count} extra veilige projectbestanden niet in deze compacte lokale index")
    return "\n".join(lines)


def _file_inspection_line(root: Path, path: Path) -> str:
    rel = str(path.relative_to(root)).replace("\\", "/")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"{rel}: geen UTF-8 tekstbestand"
    except OSError as exc:
        return f"{rel}: kon niet lezen: {exc}"

    line_count = len(text.splitlines())
    size = path.stat().st_size
    if path.suffix.lower() == ".py":
        detail = _python_summary(text)
    else:
        detail = _text_summary(text)
    return f"{rel}: {line_count} regels, {size} bytes. {detail}"


def _python_summary(text: str) -> str:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return f"Python parse-fout op regel {exc.lineno}: {exc.msg}"

    classes: list[str] = []
    functions: list[str] = []
    imports = 0
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(node.name)
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(f"{node.name}.{child.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            imports += 1

    parts = []
    if classes:
        parts.append(f"classes={', '.join(classes[:MAX_SYMBOLS_PER_FILE])}")
    if functions:
        parts.append(f"functies={', '.join(functions[:MAX_SYMBOLS_PER_FILE])}")
    parts.append(f"imports={imports}")
    return "; ".join(parts)


def _text_summary(text: str) -> str:
    non_empty = [line.strip() for line in text.splitlines() if line.strip()]
    if not non_empty:
        return "leeg tekstbestand"
    first = non_empty[0]
    if len(first) > 90:
        first = first[:87].rstrip() + "..."
    return f"eerste inhoud='{first}'"


def _inspection_focus(selected: list[str]) -> list[str]:
    lowered = {item.lower() for item in selected}
    focus: list[str] = []
    if "nova_ai/voice_app.py" in lowered:
        focus.append("voice_app.py bevat de GUI, luisterloop, transcript, brainscanner en antwoord/spraak koppeling.")
    if "nova_ai/voice_core.py" in lowered:
        focus.append("voice_core.py bevat de TTS-route, Piper/Windows/Azure engines, rate/volume en speak calls.")
    if "nova_ai/speech_input_core.py" in lowered:
        focus.append("speech_input_core.py bevat microfoonselectie, Whisper input, thresholds en wake-word filtering.")
    if "nova_ai/system_core.py" in lowered:
        focus.append("system_core.py bevat de veilige lees/schrijf/test/rollback route voor projectbestanden.")
    if "nova_ai/brain.py" in lowered:
        focus.append("brain.py bouwt Nova's chat-turn: memory, modules, sensorium, projectcontext, model en antwoord.")
    return focus


def _project_tree(candidates: dict[str, Path]) -> str:
    lines = list(candidates.keys())[:MAX_TREE_ITEMS]
    if len(candidates) > MAX_TREE_ITEMS:
        lines.append(f"... {len(candidates) - MAX_TREE_ITEMS} extra bestanden verborgen")
    return "\n".join(f"- {line}" for line in lines)


def _file_section(root: Path, path: Path, *, max_chars: int = MAX_FILE_CHARS) -> str:
    rel = str(path.relative_to(root)).replace("\\", "/")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"--- {rel} ---\n[geen UTF-8 tekstbestand]"
    except OSError as exc:
        return f"--- {rel} ---\n[kon bestand niet lezen: {exc}]"

    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n[bestand afgekapt]"
    return f"--- {rel} ---\n{text}"
