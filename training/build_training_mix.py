from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT / "data" / "training"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a shuffled Nova SFT training mix.")
    parser.add_argument("--output", default=str(TRAINING_DIR / "nova_dutch_language_reasoning_sft.jsonl"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for raw_path in args.inputs:
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = json.dumps(row.get("messages", row), ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)

    random.Random(args.seed).shuffle(rows)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"mixed rows: {len(rows)}")
    print(f"output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
