from __future__ import annotations

import json
import logging
import re
import socket
import subprocess
from typing import Any, Protocol
from urllib import error, request

from .config import Settings
from .text_safety import clean_local_answer_text


LOGGER = logging.getLogger(__name__)


class AIProvider(Protocol):
    def generate(
        self,
        *,
        instructions: str,
        user_input: str,
        settings: Settings,
    ) -> str:
        ...


class MockProvider:
    def generate(
        self,
        *,
        instructions: str,
        user_input: str,
        settings: Settings,
    ) -> str:
        return (
            f"{settings.bot_name} draait in offline/mock-modus. "
            "Voor echte antwoorden is een LLM-provider nodig: zet NOVA_PROVIDER=local_server "
            "en start .\\Start-NovaLocalServer.ps1."
        )


class NativeNovaProvider:
    """Disabled legacy non-LLM response composer.

    Nova's spoken/chat response path should run through a model provider
    such as local_server, local llama.cpp, or OpenAI. Keeping this class lets
    old configs fail clearly instead of silently using scripted chat lines.
    """

    def generate(
        self,
        *,
        instructions: str,
        user_input: str,
        settings: Settings,
    ) -> str:
        del instructions, user_input, settings
        raise RuntimeError(
            "NativeNovaProvider is uitgeschakeld: configureer NOVA_PROVIDER=local_server, local of openai."
        )


class OpenAIProvider:
    def __init__(self) -> None:
        self.client: Any | None = None

    def _client(self) -> Any:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "De OpenAI package ontbreekt. Run: pip install -r requirements.txt"
            ) from exc

        if self.client is None:
            self.client = OpenAI()
        return self.client

    def generate(
        self,
        *,
        instructions: str,
        user_input: str,
        settings: Settings,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": settings.openai_model,
            "instructions": instructions,
            "input": user_input,
            "max_output_tokens": _openai_max_output_tokens(settings),
        }

        if settings.openai_model.startswith(("gpt-5", "o")):
            kwargs["reasoning"] = {"effort": settings.reasoning_effort}

        response = self._client().responses.create(**kwargs)
        text = _extract_output_text(response)
        if not text:
            return "Model gaf een leeg antwoord terug."
        return text


class FallbackProvider:
    def __init__(self, *, primary: AIProvider, fallback: AIProvider) -> None:
        self.primary = primary
        self.fallback = fallback

    def generate(
        self,
        *,
        instructions: str,
        user_input: str,
        settings: Settings,
    ) -> str:
        try:
            return self.primary.generate(
                instructions=instructions,
                user_input=user_input,
                settings=settings,
            )
        except Exception as exc:
            LOGGER.warning("Primary AI provider failed; using fallback.", exc_info=True)
            fallback_answer = self.fallback.generate(
                instructions=instructions,
                user_input=user_input,
                settings=settings,
            )
            return fallback_answer


class LocalLlamaCppProvider:
    """Runs a local GGUF model through llama.cpp without any cloud API."""

    def generate(
        self,
        *,
        instructions: str,
        user_input: str,
        settings: Settings,
    ) -> str:
        if not settings.local_model_exe.exists():
            raise RuntimeError(
                f"llama.cpp ontbreekt: {settings.local_model_exe}. "
                "Run .\\install_local_llm.ps1 of zet NOVA_LOCAL_MODEL_EXE."
            )
        if not settings.local_model_path.exists():
            raise RuntimeError(
                f"Lokaal model ontbreekt: {settings.local_model_path}. "
                "Run .\\install_local_llm.ps1 of zet NOVA_LOCAL_MODEL_PATH."
            )

        local_user_input = " ".join(user_input.split())
        command = [
            str(settings.local_model_exe),
            "-m",
            str(settings.local_model_path),
            "-sys",
            instructions,
            "-p",
            local_user_input,
            "-n",
            str(settings.max_output_tokens),
            "--ctx-size",
            str(settings.local_context_tokens),
            "--temp",
            str(settings.local_temperature),
            "--batch-size",
            str(settings.local_batch_size),
            "--ubatch-size",
            str(settings.local_ubatch_size),
            "--log-disable",
            "--no-display-prompt",
            "--simple-io",
            "--single-turn",
        ]
        if settings.local_threads > 0:
            command.extend(["-t", str(settings.local_threads)])
        if settings.local_threads_batch > 0:
            command.extend(["--threads-batch", str(settings.local_threads_batch)])
        if settings.local_gpu_layers > 0:
            command.extend(["--gpu-layers", str(settings.local_gpu_layers)])

        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=settings.local_timeout_seconds,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0:
            error = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"Lokaal model faalde: {error}")

        return _clean_local_output(completed.stdout)


class LocalLlamaServerProvider:
    """Uses a persistent local llama-server so the model is not reloaded per turn."""

    def generate(
        self,
        *,
        instructions: str,
        user_input: str,
        settings: Settings,
    ) -> str:
        last_detail = ""
        for attempt in range(2):
            compact_input = _fit_local_server_user_input(
                instructions,
                user_input,
                settings,
                attempt=attempt,
            )
            payload = {
                "prompt": _local_prompt(instructions, compact_input, settings),
                "n_predict": settings.max_output_tokens,
                "temperature": settings.local_temperature,
                "stop": _local_stop_tokens(settings),
            }
            try:
                raw = _post_local_completion(payload, settings)
            except error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_detail = detail
                if attempt == 0 and _should_retry_local_bad_request(exc, detail):
                    continue
                if _should_retry_local_bad_request(exc, detail):
                    return _local_context_error_answer(detail)
                raise RuntimeError(f"llama-server gaf een fout: {_clean_error_detail(detail)}") from exc
            except (TimeoutError, socket.timeout) as exc:
                raise RuntimeError(
                    f"Lokale llama-server timeout na {settings.local_timeout_seconds}s. "
                    "Deze LLM-puls is afgebroken zodat chat/voice voorrang houdt."
                ) from exc
            except OSError as exc:
                raise RuntimeError(
                    "Lokale llama-server draait niet. Start hem met "
                    ".\\Start-NovaLocalServer.ps1 of zet NOVA_PROVIDER=mock."
                ) from exc

            detail = _local_server_response_error_detail(raw)
            if detail:
                last_detail = detail
                if attempt == 0 and _should_retry_local_error_detail(detail):
                    continue
                return _local_context_error_answer(detail)

            return _clean_local_output(str(raw.get("content", "")))

        return _local_context_error_answer(last_detail)


def build_provider(settings: Settings) -> AIProvider:
    if settings.provider in {"openai", "chatgpt"}:
        primary = OpenAIProvider()
        if settings.fallback_provider:
            return FallbackProvider(
                primary=primary,
                fallback=_build_single_provider(settings.fallback_provider),
            )
        return primary
    return _build_single_provider(settings.provider)


def _build_single_provider(provider_name: str) -> AIProvider:
    if provider_name in {"native", "nova", "nova_native"}:
        return NativeNovaProvider()
    if provider_name in {"local_server", "llama-server", "server"}:
        return LocalLlamaServerProvider()
    if provider_name in {"local", "llama", "llama.cpp"}:
        return LocalLlamaCppProvider()
    if provider_name == "mock":
        return MockProvider()
    raise ValueError(
        f"Onbekende provider '{provider_name}'. Gebruik 'native', 'mock', 'local_server', 'local' of 'openai'."
    )


def _extract_output_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text).strip()

    parts: list[str] = []
    output = getattr(response, "output", None) or []
    for item in output:
        content = getattr(item, "content", None)
        if content is None and isinstance(item, dict):
            content = item.get("content")
        for chunk in content or []:
            chunk_type = getattr(chunk, "type", None)
            text = getattr(chunk, "text", None)
            if isinstance(chunk, dict):
                chunk_type = chunk.get("type")
                text = chunk.get("text")
            if chunk_type == "output_text" and text:
                parts.append(str(text))

    return "\n".join(parts).strip()


def _openai_max_output_tokens(settings: Settings) -> int:
    requested = max(1, settings.max_output_tokens)
    if settings.openai_model.startswith(("gpt-5", "o")):
        return max(256, requested)
    return requested


def _extract_section(text: str, start_marker: str, end_marker: str) -> str:
    if start_marker not in text:
        return ""
    tail = text.split(start_marker, 1)[1]
    if end_marker in tail:
        tail = tail.split(end_marker, 1)[0]
    return tail.strip()


def _zephyr_prompt(instructions: str, user_input: str) -> str:
    return (
        "<|system|>\n"
        f"{instructions}</s>\n"
        "<|user|>\n"
        f"{user_input}</s>\n"
        "<|assistant|>\n"
    )


def _chatml_prompt(instructions: str, user_input: str) -> str:
    return (
        "<|im_start|>system\n"
        f"{instructions}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_input}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _local_prompt(instructions: str, user_input: str, settings: Settings) -> str:
    prompt_format = settings.local_prompt_format
    model_name = settings.local_model_path.name.lower()
    if prompt_format == "chatml" or (prompt_format == "auto" and "qwen" in model_name):
        return _chatml_prompt(instructions, user_input)
    return _zephyr_prompt(instructions, user_input)


def _post_local_completion(payload: dict[str, object], settings: Settings) -> dict[str, object]:
    data = json.dumps(payload).encode("utf-8")
    http_request = request.Request(
        f"{settings.local_server_url.rstrip('/')}/completion",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(http_request, timeout=settings.local_timeout_seconds) as response:
        raw = json.loads(response.read().decode("utf-8"))
    if isinstance(raw, dict):
        return raw
    return {}


def _fit_local_server_user_input(
    instructions: str,
    user_input: str,
    settings: Settings,
    *,
    attempt: int,
) -> str:
    budget = _local_server_prompt_char_budget(settings, attempt=attempt)
    empty_prompt_size = len(_local_prompt(instructions, "", settings))
    input_limit = max(900, budget - empty_prompt_size)
    if len(user_input) <= input_limit:
        return user_input
    return _compact_local_context(user_input, input_limit)


def _local_server_prompt_char_budget(settings: Settings, *, attempt: int) -> int:
    context_tokens = max(512, int(settings.local_context_tokens or 1024))
    reserved_tokens = max(384, int(settings.max_output_tokens or 128) + 512)
    usable_tokens = max(256, context_tokens - reserved_tokens)
    chars_per_token = 1.75 if attempt <= 0 else 1.20
    floor = 4_000 if context_tokens >= 4096 else 1_800
    ceiling = 14_000 if attempt <= 0 else 9_000
    return max(floor, min(ceiling, int(usable_tokens * chars_per_token)))


def _compact_local_context(text: str, limit: int) -> str:
    clean_limit = max(900, int(limit))
    if len(text) <= clean_limit:
        return text
    marker = "\nNieuwe boodschap van de gebruiker:"
    index = text.rfind(marker)
    if index <= 0:
        return text[: clean_limit - 48].rstrip() + "\n[lokale context compact gemaakt]"

    tail = text[index:].strip()
    if len(tail) > clean_limit - 180:
        return (
            "[lokale context hard compact gemaakt voor llama-server]\n\n"
            + tail[-(clean_limit - 70) :].lstrip()
        )
    head_limit = max(0, clean_limit - len(tail) - 90)
    head = text[:head_limit].rstrip()
    return (
        head
        + "\n[lokale context compact gemaakt voor llama-server]\n\n"
        + tail
    ).strip()


def _should_retry_local_bad_request(exc: error.HTTPError, detail: str) -> bool:
    if getattr(exc, "code", 0) != 400:
        return False
    return _should_retry_local_error_detail(detail)


def _should_retry_local_error_detail(detail: str) -> bool:
    lowered = detail.lower()
    return (
        not lowered.strip()
        or "bad request" in lowered
        or "context" in lowered
        or "exceeds" in lowered
        or "tokens" in lowered
        or "invalid" in lowered
    )


def _local_server_response_error_detail(raw: dict[str, object]) -> str:
    if "content" in raw and str(raw.get("content", "")).strip():
        return ""
    for key in ("detail", "error", "message"):
        value = raw.get(key)
        if not value:
            continue
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False)
        except TypeError:
            return str(value)
    return ""


def _local_context_error_answer(detail: str) -> str:
    lowered = detail.lower()
    if "context" in lowered or "token" in lowered or "exceeds" in lowered:
        return (
            "Mijn lokale context werd te groot voor het huidige GGUF-contextvenster. "
            "Ik heb de context al compact gemaakt, maar llama-server weigerde de request nog steeds. "
            "Maak de vraag korter of verhoog NOVA_LOCAL_CONTEXT_TOKENS."
        )
    return (
        "Llama-server weigerde de lokale request. Ik geef geen ruwe Bad Request terug; "
        "check de lokale serverlog of herstart de Nova local server."
    )


def _clean_error_detail(detail: str) -> str:
    cleaned = " ".join(detail.strip().split())
    if not cleaned:
        return "lege foutdetails"
    return cleaned[:600]


def _local_stop_tokens(settings: Settings) -> list[str]:
    tokens = ["</s>", "<|user|>", "<|system|>", "<|im_end|>"]
    if settings.local_prompt_format == "chatml":
        tokens.append("<|im_start|>")
    return tokens


def _clean_local_output(text: str) -> str:
    cleaned = text.strip()
    if "exceeds the available context size" in cleaned:
        return (
            "Mijn lokale context is te klein voor deze opdracht. "
            "Zet NOVA_LOCAL_CONTEXT_TOKENS hoger of maak de vraag korter."
        )

    if "<|assistant|>" in cleaned:
        cleaned = cleaned.rsplit("<|assistant|>", 1)[-1].strip()
    cleaned = re.sub(r"<think\b[^>]*>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"</?think\b[^>]*>", "", cleaned, flags=re.IGNORECASE)

    kept_lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = _strip_block_art(raw_line.rstrip())
        marker = line.strip()
        if not marker:
            continue
        if marker.startswith("[ Prompt:"):
            continue
        if marker in {"Exiting...", "Loading model..."}:
            continue
        if marker.startswith("load_backend:"):
            continue
        if marker.startswith(("build      :", "model      :", "modalities :")):
            continue
        if marker in {"available commands:", "using custom system prompt"}:
            continue
        if marker.startswith(("/exit", "/regen", "/clear", "/read", "/glob")):
            continue
        if any(char in marker for char in "▄█▀▌▐▁▂▃▅▆▇"):
            continue
        if any(char in marker for char in "▄█▀"):
            continue
        if "\u00d4\u00fb" in marker:
            continue
        if marker.startswith(">"):
            continue
        kept_lines.append(line)
    cleaned = "\n".join(kept_lines).strip()

    for stop in ("</s>", "<|user|>", "<|system|>", "<|im_end|>", "<|im_start|>"):
        if stop in cleaned:
            cleaned = cleaned.split(stop, 1)[0].strip()
    return clean_local_answer_text(cleaned) or "Lokaal model gaf geen bruikbaar antwoord terug."


def _strip_block_art(text: str) -> str:
    block_chars = "▀▁▂▃▄▅▆▇█▌▐▖▗▘▙▚▛▜▝▞▟"
    has_block_art = any(char in text for char in block_chars)
    has_mojibake_block_art = "в–" in text
    if not has_block_art and not has_mojibake_block_art:
        return text
    cleaned = "".join(" " if char in block_chars else char for char in text)
    if has_mojibake_block_art:
        cleaned = re.sub(r"в–.", " ", cleaned)
    return " ".join(cleaned.split())
