from __future__ import annotations

import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from Nova_ai.config import Settings
from Nova_ai.providers import (
    FallbackProvider,
    LocalLlamaCppProvider,
    LocalLlamaServerProvider,
    NativeNovaProvider,
    OpenAIProvider,
    _clean_local_output,
    _openai_max_output_tokens,
    build_provider,
)


class FailingProvider:
    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        raise RuntimeError("kapot")


class StaticProvider:
    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        return "lokaal antwoord"


class ProviderTests(unittest.TestCase):
    def test_fallback_logs_and_mentions_error_type(self) -> None:
        provider = FallbackProvider(primary=FailingProvider(), fallback=StaticProvider())

        with self.assertLogs("Nova_ai.providers", level="WARNING"):
            answer = provider.generate(
                instructions="praat Nederlands",
                user_input="hoi",
                settings=Settings(),
            )

        self.assertEqual(answer, "lokaal antwoord")

    def test_openai_reasoning_models_get_safe_token_floor(self) -> None:
        settings = Settings(openai_model="gpt-5.2", max_output_tokens=128)

        self.assertEqual(_openai_max_output_tokens(settings), 256)

    def test_openai_non_reasoning_models_keep_requested_tokens(self) -> None:
        settings = Settings(openai_model="gpt-4.1-mini", max_output_tokens=128)

        self.assertEqual(_openai_max_output_tokens(settings), 128)

    def test_openai_provider_uses_safe_token_floor(self) -> None:
        provider = OpenAIProvider()
        client = FakeOpenAIClient()
        provider.client = client

        answer = provider.generate(
            instructions="antwoord kort",
            user_input="hoi",
            settings=Settings(openai_model="gpt-5.2", max_output_tokens=128),
        )

        self.assertEqual(answer, "ok")
        self.assertEqual(client.kwargs["max_output_tokens"], 256)

    def test_clean_local_output_strips_llama_cli_banner(self) -> None:
        raw = "▄▄ ▄▄ ██ ██\n▀▀    ▀▀ Ja, ik draai\ndirect lokaal zonder server."

        cleaned = _clean_local_output(raw)

        self.assertEqual(cleaned, "Ja, ik draai\ndirect lokaal zonder server.")

    def test_clean_local_output_strips_mojibake_banner(self) -> None:
        raw = "в–„в–„ в–„в–„\nв–€в–€ в–€в–€ Ja, ik draai\nzonder server."

        cleaned = _clean_local_output(raw)

        self.assertEqual(cleaned, "Ja, ik draai\nzonder server.")

    def test_clean_local_output_rejects_foreign_model_tail(self) -> None:
        raw = "Dat klinkt goed, morgen kun je dan\u4e00\u4e0b\u51e0\u53e5\u8bdd."

        cleaned = _clean_local_output(raw)

        self.assertEqual(
            cleaned,
            "Lokale modeloutput was onbruikbaar; antwoord geblokkeerd door tekstfilter.",
        )

    def test_clean_local_output_rejects_mojibake_model_tail(self) -> None:
        raw = "Dat klinkt goed, morgen kun je dan\u00e4\u00b8\u20ac\u00e4\u00b8\u2039\u00e5\u2021\u00a0."

        cleaned = _clean_local_output(raw)

        self.assertEqual(
            cleaned,
            "Lokale modeloutput was onbruikbaar; antwoord geblokkeerd door tekstfilter.",
        )

    def test_clean_local_output_strips_qwen_think_block(self) -> None:
        raw = "<think>\ninterne redeneerstap\n</think>\n\nonline."

        cleaned = _clean_local_output(raw)

        self.assertEqual(cleaned, "online.")

    def test_local_llama_cpp_provider_passes_gpu_layers(self) -> None:
        provider = LocalLlamaCppProvider()
        settings = Settings(
            local_model_exe=Path(__file__),
            local_model_path=Path(__file__),
            local_gpu_layers=20,
        )

        with patch("Nova_ai.providers.subprocess.run") as run:
            run.return_value = SimpleNamespace(returncode=0, stdout="ok", stderr="")

            provider.generate(
                instructions="antwoord kort",
                user_input="hoi",
                settings=settings,
            )

        command = run.call_args.args[0]
        self.assertIn("--gpu-layers", command)
        self.assertIn("20", command)

    def test_local_llama_server_retries_bad_request_with_compact_context(self) -> None:
        provider = LocalLlamaServerProvider()
        settings = Settings(
            provider="local_server",
            local_context_tokens=8192,
            max_output_tokens=128,
            local_server_url="http://127.0.0.1:8091",
        )
        bad_request = HTTPError(
            url="http://127.0.0.1:8091/completion",
            code=400,
            msg="Bad Request",
            hdrs=None,
            fp=BytesIO(b'{"detail":"Bad Request"}'),
        )
        long_context = "Projectcontext:\n" + ("bestand regel\n" * 4000) + "\nNieuwe boodschap van de gebruiker:\nhoi"

        with patch("Nova_ai.providers.request.urlopen") as urlopen:
            urlopen.side_effect = [bad_request, FakeHTTPResponse({"content": "ok"})]

            answer = provider.generate(
                instructions="antwoord kort",
                user_input=long_context,
                settings=settings,
            )

        self.assertEqual(answer, "ok")
        first_request = urlopen.call_args_list[0].args[0]
        second_request = urlopen.call_args_list[1].args[0]
        self.assertGreater(len(first_request.data), len(second_request.data))
        self.assertIn(b"lokale context", second_request.data)

    def test_local_llama_server_does_not_return_raw_detail_bad_request(self) -> None:
        provider = LocalLlamaServerProvider()
        settings = Settings(provider="local_server", local_context_tokens=8192, max_output_tokens=128)

        with patch("Nova_ai.providers.request.urlopen") as urlopen:
            urlopen.side_effect = [
                FakeHTTPResponse({"detail": "Bad Request"}),
                FakeHTTPResponse({"detail": "Bad Request"}),
            ]

            answer = provider.generate(
                instructions="antwoord kort",
                user_input="hoi",
                settings=settings,
            )

        self.assertNotIn('{"detail":"Bad Request"}', answer)
        self.assertIn("Llama-server weigerde", answer)

    def test_local_llama_server_timeout_is_not_reported_as_server_missing(self) -> None:
        provider = LocalLlamaServerProvider()
        settings = Settings(provider="local_server", local_timeout_seconds=3)

        with patch("Nova_ai.providers.request.urlopen", side_effect=TimeoutError()):
            with self.assertRaisesRegex(RuntimeError, "timeout na 3s"):
                provider.generate(
                    instructions="antwoord kort",
                    user_input="hoi",
                    settings=settings,
                )

    def test_build_provider_accepts_native_runtime_as_disabled_legacy_provider(self) -> None:
        provider = build_provider(Settings(provider="native"))

        self.assertIsInstance(provider, NativeNovaProvider)

    def test_native_provider_no_longer_composes_scripted_chat(self) -> None:
        provider = NativeNovaProvider()

        with self.assertRaises(RuntimeError):
            provider.generate(
                instructions="",
                user_input="hoi",
                settings=Settings(provider="native"),
            )


class FakeResponse:
    output_text = "ok"


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def read(self) -> bytes:
        import json

        return json.dumps(self.payload).encode("utf-8")


class FakeResponses:
    def __init__(self) -> None:
        self.kwargs = {}

    def create(self, **kwargs: object) -> FakeResponse:
        self.kwargs = kwargs
        return FakeResponse()


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.responses = FakeResponses()

    @property
    def kwargs(self) -> dict[str, object]:
        return self.responses.kwargs


if __name__ == "__main__":
    unittest.main()
