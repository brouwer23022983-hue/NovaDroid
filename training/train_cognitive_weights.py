from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Nova_ai.cognitive_core import CognitiveTrainingExample, build_cognitive_core
from Nova_ai.config import Settings


DEFAULT_DATASETS = (
    {
        "name": "alpaca_cleaned_dutch",
        "repo": "BramVanroy/alpaca-cleaned-dutch",
        "config": "default",
        "split": "train_sft",
        "tags": ["instruction", "dutch", "reasoning"],
        "license": "cc-by-nc-4.0",
    },
    {
        "name": "dolly_15k_dutch",
        "repo": "BramVanroy/dolly-15k-dutch",
        "config": "default",
        "split": "train_sft",
        "tags": ["instruction", "dutch", "reasoning"],
        "license": "cc-by-nc-sa-3.0",
    },
    {
        "name": "aacudad_86k_dutch_conversational",
        "repo": "aacudad/86k_DUTCH_conversational",
        "config": "default",
        "split": "train",
        "tags": ["conversation", "dutch"],
        "license": "apache-2.0",
    },
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Nova's local cognitive routing weights.")
    parser.add_argument("--datasets", type=Path, default=ROOT / "training" / "datasets.json")
    parser.add_argument("--hf-samples", type=int, default=8)
    parser.add_argument("--max-datasets", type=int, default=3)
    parser.add_argument("--max-local", type=int, default=400)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    settings = Settings.from_env()
    core = build_cognitive_core(settings)

    local_examples = list(_local_teacher_examples(settings, limit=max(0, args.max_local)))
    hf_examples: list[CognitiveTrainingExample] = []
    if not args.offline and args.hf_samples > 0:
        hf_examples = _fetch_hf_examples(
            _dataset_specs(args.datasets),
            per_dataset=max(1, args.hf_samples),
            max_datasets=max(1, args.max_datasets),
        )

    examples = local_examples + hf_examples
    report = core.train_from_examples(examples)
    _write_report(settings, report, local_count=len(local_examples), hf_count=len(hf_examples))

    print(report.summary_text())
    print(f"local_examples={len(local_examples)}, hf_examples={len(hf_examples)}")
    return 0


def _local_teacher_examples(settings: Settings, *, limit: int) -> Iterable[CognitiveTrainingExample]:
    if limit <= 0:
        return
    count = 0
    for path, source in (
        (settings.teacher_queue_path, "teacher_queue"),
        (settings.teacher_lessons_path, "teacher_lessons"),
    ):
        for payload in _read_jsonl_tail(path, limit=limit):
            if source == "teacher_queue":
                prompt = str(payload.get("user_text", ""))
                answer = str(payload.get("nova_answer", ""))
                tags = tuple(str(item) for item in payload.get("tags", ()) if item)
            else:
                prompt = " ".join(
                    str(payload.get(key, ""))
                    for key in ("lesson", "speech_tip", "memory_hint")
                    if payload.get(key)
                )
                answer = str(payload.get("raw_response", ""))
                tags = ("teacher_lesson", "conversation", "dutch")
            if prompt.strip() or answer.strip():
                count += 1
                yield CognitiveTrainingExample(prompt=prompt, answer=answer, source=source, tags=tags)
            if count >= limit:
                return


def _dataset_specs(path: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
        for item in raw.get("datasets", []) if isinstance(raw, dict) else []:
            if not isinstance(item, dict):
                continue
            if item.get("enabled") is False or item.get("requires_auth"):
                continue
            tags = set(str(tag).lower() for tag in item.get("tags", ()))
            phase = str(item.get("phase", ""))
            if "dutch" not in tags or phase == "phase_5_optional_pretraining":
                continue
            if not tags & {"instruction", "conversation", "qa", "reasoning", "reading-comprehension"}:
                continue
            if item.get("repo") and item.get("split"):
                specs.append(item)
    for fallback in DEFAULT_DATASETS:
        if not any(spec.get("repo") == fallback["repo"] for spec in specs):
            specs.append(dict(fallback))
    return specs


def _fetch_hf_examples(
    specs: list[dict[str, Any]],
    *,
    per_dataset: int,
    max_datasets: int,
) -> list[CognitiveTrainingExample]:
    examples: list[CognitiveTrainingExample] = []
    fetched_datasets = 0
    out_path = ROOT / "data" / "training" / "cognitive_hf_samples.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out:
        for spec in specs:
            if fetched_datasets >= max_datasets:
                break
            repo = str(spec.get("repo", ""))
            split = str(spec.get("split", "train"))
            config = str(spec.get("config") or "default")
            tags = tuple(str(tag) for tag in spec.get("tags", ()))
            if not repo:
                continue
            rows = _hf_rows(repo=repo, config=config, split=split, length=per_dataset)
            dataset_examples = []
            for row in rows:
                example = _example_from_hf_row(row, repo=repo, tags=tags)
                if example:
                    dataset_examples.append(example)
                    out.write(
                        json.dumps(
                            {
                                "source": example.source,
                                "tags": list(example.tags),
                                "prompt": example.prompt,
                                "answer": example.answer,
                                "license": spec.get("license", ""),
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
            if dataset_examples:
                fetched_datasets += 1
                examples.extend(dataset_examples)
                print(f"hf> {repo}: {len(dataset_examples)} samples")
            else:
                print(f"hf> {repo}: geen bruikbare samples")
    return examples


def _hf_rows(*, repo: str, config: str, split: str, length: int) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode(
        {
            "dataset": repo,
            "config": config,
            "split": split,
            "offset": 0,
            "length": length,
        },
        safe="/",
    )
    url = f"https://datasets-server.huggingface.co/rows?{query}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError) as exc:
        print(f"hf> {repo}: fetch fout {exc.__class__.__name__}: {exc}")
        return []
    rows = payload.get("rows", [])
    if not isinstance(rows, list):
        return []
    return [item.get("row", {}) for item in rows if isinstance(item, dict) and isinstance(item.get("row"), dict)]


def _example_from_hf_row(
    row: dict[str, Any],
    *,
    repo: str,
    tags: tuple[str, ...],
) -> CognitiveTrainingExample | None:
    prompt = ""
    answer = ""
    for key in ("messages", "conversations"):
        messages = row.get(key)
        if isinstance(messages, list):
            prompt, answer = _messages_to_pair(messages)
            if prompt or answer:
                break
    if not prompt:
        instruction = str(row.get("instruction") or row.get("prompt") or row.get("question") or row.get("content") or "")
        extra_input = str(row.get("input") or "")
        output = str(row.get("output") or row.get("answer") or row.get("response") or "")
        prompt = (instruction + ("\n" + extra_input if extra_input else "")).strip()
        answer = output.strip()
    if not prompt and not answer:
        return None
    return CognitiveTrainingExample(prompt=prompt, answer=answer, source=f"huggingface:{repo}", tags=tags)


def _messages_to_pair(messages: list[Any]) -> tuple[str, str]:
    prompt = ""
    answer = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).lower()
        content = str(message.get("content", ""))
        if role in {"user", "human"} and not prompt:
            prompt = content
        elif role in {"assistant", "gpt"} and not answer:
            answer = content
        if prompt and answer:
            break
    return prompt.strip(), answer.strip()


def _read_jsonl_tail(path: Path, *, limit: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    payloads: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            payloads.append(payload)
    return payloads


def _write_report(
    settings: Settings,
    report: object,
    *,
    local_count: int,
    hf_count: int,
) -> None:
    path = ROOT / "data" / "training" / "cognitive_training_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": getattr(report, "summary_text")(),
        "local_examples": local_count,
        "hf_examples": hf_count,
        "weights_path": str(settings.cognitive_weights_path),
        "training_log_path": str(settings.cognitive_training_log_path),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
