"""
06_inference.py
===============
llama-cpp-python 으로 GGUF 모델을 단일 추론.

사용법:
    python scripts/06_inference.py \\
        --model models/gguf/gemma-edge-Q4_K_M.gguf \\
        --prompt "고객 김영희님의 휴대폰 010-1234-5678로 OTP를 발송했습니다." \\
        --task pii

    python scripts/06_inference.py \\
        --model models/gguf/gemma-edge-Q4_K_M.gguf \\
        --prompt "RE100 가입 절차를 알려주세요." \\
        --task energy
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


TASK_INSTRUCTIONS = {
    "pii": "다음 텍스트에서 개인정보(PII)를 탐지하고 유형을 분류하세요.",
    "energy": "에너지·탄소 도메인 질문에 답하세요.",
    "policy": "정책 질문에 답하세요.",
}


def build_prompt(task: str, user_text: str) -> str:
    instruction = TASK_INSTRUCTIONS.get(task, "사용자의 요청에 답하세요.")
    if task in ("pii",):
        user = f"{instruction}\n\n{user_text}"
    else:
        user = f"{instruction}\n\n{user_text}" if user_text else instruction
    return (
        f"<start_of_turn>user\n{user}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--task", default="pii", choices=list(TASK_INSTRUCTIONS.keys()))
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--n-threads", type=int, default=4)
    args = ap.parse_args()

    if not args.model.exists():
        print(f"[error] model not found: {args.model}", file=sys.stderr)
        sys.exit(1)

    from llama_cpp import Llama

    llm = Llama(
        model_path=str(args.model),
        n_ctx=args.n_ctx,
        n_threads=args.n_threads,
        verbose=False,
    )

    prompt = build_prompt(args.task, args.prompt)
    t0 = time.time()
    out = llm(
        prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=0.9,
        stop=["<end_of_turn>", "<start_of_turn>"],
    )
    dt = time.time() - t0
    text = out["choices"][0]["text"].strip()
    tokens = out["usage"]["completion_tokens"]
    tps = tokens / dt if dt > 0 else 0.0
    print(text)
    print(
        f"\n[infer] tokens={tokens} time={dt:.2f}s ~ {tps:.1f} tok/s",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
