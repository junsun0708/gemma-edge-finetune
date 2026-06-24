"""
05_benchmark.py
===============
튜닝 전 (base GGUF 또는 HF) vs 튜닝 후 (merged/quantized) 정량 비교.

- eval.jsonl 25행에 대해 모델별 응답 생성
- 평가 지표:
    1) PII 도메인: 키워드 매칭 기반 정확도 (탐지된 PII 명칭이 정답에 포함되는지)
    2) 에너지·탄소 도메인: 키워드 적중률 (정답 키워드 중 응답에 등장 비율)
    3) 전체: 평균 점수 + 응답 토큰 수
- 출력: docs/BENCHMARKS.md 의 표 형식

llama-cpp-python 으로 GGUF 추론.

사용법:
    python scripts/05_benchmark.py \\
        --base-gguf models/gguf/gemma-base-Q4_K_M.gguf \\
        --tuned-gguf models/gguf/gemma-edge-Q4_K_M.gguf \\
        --eval data/eval.jsonl --out docs/BENCHMARKS.md

base-gguf 가 없으면 (옵션) tuned-only 모드.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gemma_prompt(instruction: str, inp: str) -> str:
    user = f"{instruction}\n\n{inp}" if inp else instruction
    return (
        f"<start_of_turn>user\n{user}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )


# 정답에서 의미 키워드 추출 (한글 명사·영문·숫자 토큰).
KEYWORD_PAT = re.compile(r"[A-Za-z][A-Za-z0-9\-_/]{1,}|[가-힣]{2,}|\d{3,}")
STOPWORDS = {
    "탐지된", "분류", "권장", "조치", "직접식별자", "준식별자", "민감정보",
    "다음", "텍스트", "개인정보", "에너지", "탄소", "도메인", "질문", "답하세요",
    "있습니다", "있으며", "포함", "단독", "권고", "필요", "필수",
    "없음", "기준", "사용", "활용", "처리", "관리", "운영", "있는", "있다",
}


def extract_keywords(text: str) -> set[str]:
    found = set()
    for m in KEYWORD_PAT.findall(text):
        if m in STOPWORDS:
            continue
        if len(m) < 2:
            continue
        found.add(m.lower())
    return found


def score(reference: str, prediction: str) -> float:
    ref_kw = extract_keywords(reference)
    if not ref_kw:
        return 0.0
    pred_kw = extract_keywords(prediction)
    hit = len(ref_kw & pred_kw)
    return hit / len(ref_kw)


def infer_gguf(model_path: Path, prompt: str, max_tokens: int = 256) -> tuple[str, float]:
    from llama_cpp import Llama  # local import to keep py_compile light

    llm = infer_gguf._cache.get(str(model_path))  # type: ignore[attr-defined]
    if llm is None:
        llm = Llama(
            model_path=str(model_path),
            n_ctx=2048,
            n_threads=4,
            verbose=False,
        )
        infer_gguf._cache[str(model_path)] = llm  # type: ignore[attr-defined]

    t0 = time.time()
    out = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=0.2,
        top_p=0.9,
        stop=["<end_of_turn>", "<start_of_turn>"],
    )
    dt = time.time() - t0
    text = out["choices"][0]["text"].strip()
    return text, dt


infer_gguf._cache = {}  # type: ignore[attr-defined]


def benchmark(model_path: Path, eval_rows: list[dict]) -> dict:
    scores: list[float] = []
    latencies: list[float] = []
    for row in eval_rows:
        prompt = gemma_prompt(row["instruction"], row.get("input", ""))
        pred, dt = infer_gguf(model_path, prompt)
        s = score(row["output"], pred)
        scores.append(s)
        latencies.append(dt)
    return {
        "model": model_path.name,
        "n": len(eval_rows),
        "score_mean": sum(scores) / len(scores) if scores else 0.0,
        "latency_mean_s": sum(latencies) / len(latencies) if latencies else 0.0,
    }


def render_markdown(results: list[dict]) -> str:
    lines = [
        "# Benchmarks",
        "",
        "키워드 매칭 점수(0~1) = 정답 키워드 중 응답에 등장한 비율.",
        "",
        "| 모델 | 샘플수 | 평균 점수 | 평균 응답 지연 (s) |",
        "|---|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {r['n']} | {r['score_mean']:.3f} | {r['latency_mean_s']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-gguf", type=Path, default=None,
                    help="튜닝 전 GGUF (예: HF 에서 받은 gemma-3-1b-it Q4_K_M)")
    ap.add_argument("--tuned-gguf", type=Path, required=True,
                    help="튜닝 후 GGUF (scripts/04_to_gguf.py 출력)")
    ap.add_argument("--eval", type=Path, default=Path("data/eval.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("docs/BENCHMARKS.md"))
    args = ap.parse_args()

    eval_rows = load_jsonl(args.eval)
    results: list[dict] = []
    if args.base_gguf:
        print(f"[bench] base = {args.base_gguf}")
        results.append(benchmark(args.base_gguf, eval_rows))
    print(f"[bench] tuned = {args.tuned_gguf}")
    results.append(benchmark(args.tuned_gguf, eval_rows))

    md = render_markdown(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(md)
    print(f"[bench] saved -> {args.out}")


if __name__ == "__main__":
    main()
