"""
01_prepare_data.py
==================
train.jsonl / eval.jsonl (Alpaca-style) -> Gemma chat template HF dataset.

Gemma chat template:
    <start_of_turn>user
    {instruction}\n\n{input}<end_of_turn>
    <start_of_turn>model
    {output}<end_of_turn>

사용법:
    python scripts/01_prepare_data.py \\
        --train data/train.jsonl --eval data/eval.jsonl \\
        --out data/prepared
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i} JSON decode error: {e}") from e
    return rows


def to_gemma_chat(row: dict) -> str:
    """Alpaca row -> Gemma chat-formatted single string."""
    instruction = row["instruction"].strip()
    inp = row.get("input", "").strip()
    output = row["output"].strip()
    user_msg = f"{instruction}\n\n{inp}" if inp else instruction
    return (
        f"<start_of_turn>user\n{user_msg}<end_of_turn>\n"
        f"<start_of_turn>model\n{output}<end_of_turn>"
    )


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def prepare(train_path: Path, eval_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, src in (("train", train_path), ("eval", eval_path)):
        rows = load_jsonl(src)
        formatted = [{"text": to_gemma_chat(r)} for r in rows]
        dst = out_dir / f"{name}.jsonl"
        write_jsonl(formatted, dst)
        print(f"[prepare] {src.name} -> {dst} ({len(formatted)} rows)")
    print("[prepare] done.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--eval", type=Path, default=Path("data/eval.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/prepared"))
    args = ap.parse_args()
    prepare(args.train, args.eval, args.out)


if __name__ == "__main__":
    main()
