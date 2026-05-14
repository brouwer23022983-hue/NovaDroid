from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "training" / "datasets.json"
OUTPUT_DIR = ROOT / "data" / "training"


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Nova training JSONL files.")
    parser.add_argument("--phase", required=True, help="Phase name, e.g. phase_1_identity.")
    parser.add_argument("--limit", type=int, default=5000, help="Max rows per dataset.")
    parser.add_argument("--manifest", default=str(MANIFEST))
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = [
        item
        for item in manifest["datasets"]
        if item["phase"] == args.phase and item.get("enabled", True)
    ]
    if not entries:
        raise SystemExit(f"No datasets configured for phase {args.phase!r}.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_path = OUTPUT_DIR / f"{args.phase}_sft.jsonl"
    dpo_path = OUTPUT_DIR / f"{args.phase}_dpo.jsonl"
    written_sft = 0
    written_dpo = 0

    with sft_path.open("w", encoding="utf-8") as sft_out, dpo_path.open(
        "w", encoding="utf-8"
    ) as dpo_out:
        for entry in entries:
            rows = list(load_rows(entry, args.limit))
            for row in rows:
                if entry["kind"] == "dpo":
                    converted = to_dpo(row, entry["name"])
                    if converted:
                        dpo_out.write(json.dumps(converted, ensure_ascii=False) + "\n")
                        written_dpo += 1
                else:
                    converted = to_sft(row, entry["name"])
                    if converted:
                        sft_out.write(json.dumps(converted, ensure_ascii=False) + "\n")
                        written_sft += 1

    if written_sft == 0:
        sft_path.unlink(missing_ok=True)
    if written_dpo == 0:
        dpo_path.unlink(missing_ok=True)

    print(f"prepared sft rows: {written_sft}")
    print(f"prepared dpo rows: {written_dpo}")
    return 0


def load_rows(entry: dict[str, Any], limit: int) -> Iterable[dict[str, Any]]:
    if "local_file" in entry:
        path = ROOT / entry["local_file"]
        with path.open("r", encoding="utf-8") as handle:
            for line in islice(handle, limit):
                if line.strip():
                    yield json.loads(line)
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Python package 'datasets' ontbreekt. Run: pip install -r requirements-training.txt"
        ) from exc

    kwargs: dict[str, Any] = {}
    if entry.get("config"):
        kwargs["name"] = entry["config"]
    if entry.get("streaming"):
        kwargs["streaming"] = True
    dataset = load_dataset(entry["repo"], split=entry.get("split", "train"), **kwargs)
    iterator = iter(dataset) if entry.get("streaming") else iter(dataset.select(range(min(limit, len(dataset)))))
    yield from islice(iterator, limit)


def to_sft(row: dict[str, Any], source: str) -> dict[str, Any] | None:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return {"messages": normalize_messages(messages), "source": source}

    conversations = row.get("conversations")
    if isinstance(conversations, list) and conversations:
        return {"messages": normalize_messages(conversations), "source": source}

    if {"instruction", "output"}.issubset(row):
        user = row["instruction"]
        if row.get("input"):
            user = f"{user}\n\n{row['input']}"
        return assistant_pair(user, row["output"], source)

    if {"input", "output"}.issubset(row):
        return assistant_pair(row["input"], row["output"], source)

    if {"inputs", "targets"}.issubset(row):
        return assistant_pair(row["inputs"], row["targets"], source)

    if {"question", "answer"}.issubset(row):
        prompt = f"Los dit stap voor stap op. Antwoord uiteindelijk kort en duidelijk.\n\n{row['question']}"
        return assistant_pair(prompt, row["answer"], source)

    if {"prompt", "completion"}.issubset(row):
        return assistant_pair(row["prompt"], row["completion"], source)

    if {"prompt", "response"}.issubset(row):
        return assistant_pair(row["prompt"], row["response"], source)

    if "text" in row and isinstance(row["text"], str):
        return {
            "messages": [
                {"role": "user", "content": "Lees en vat dit kort samen."},
                {"role": "assistant", "content": row["text"][:4000]},
            ],
            "source": source,
        }

    return None


def to_dpo(row: dict[str, Any], source: str) -> dict[str, Any] | None:
    if {"prompt", "chosen", "rejected"}.issubset(row):
        return {
            "prompt": stringify_prompt(row["prompt"]),
            "chosen": stringify_prompt(row["chosen"]),
            "rejected": stringify_prompt(row["rejected"]),
            "source": source,
        }
    return None


def assistant_pair(user: Any, assistant: Any, source: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": stringify_prompt(user)},
            {"role": "assistant", "content": stringify_prompt(assistant)},
        ],
        "source": source,
    }


def normalize_messages(messages: list[Any]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", message.get("from", "user"))).lower()
        if "content" in message:
            content = stringify_prompt(message.get("content", ""))
        else:
            content = stringify_prompt(message.get("value", ""))
        if role in {"human", "user"}:
            role = "user"
        elif role in {"gpt", "assistant", "bot"}:
            role = "assistant"
        elif role != "system":
            role = "user"
        if content:
            normalized.append({"role": role, "content": content})
    return normalized


def stringify_prompt(value: Any) -> str:
    if isinstance(value, str):
        return repair_text(value).strip()
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                role = item.get("role", "user")
                content = item.get("content", "")
                parts.append(f"{role}: {content}")
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return repair_text(str(value)).strip()


def repair_text(text: str) -> str:
    """Repair common UTF-8-as-Latin-1 mojibake from scraped Dutch datasets."""
    if not any(marker in text for marker in ("Ã", "â", "Â")):
        return text
    try:
        repaired = text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return text
    if repaired.count("�") > text.count("�"):
        return text
    return repaired


if __name__ == "__main__":
    raise SystemExit(main())
