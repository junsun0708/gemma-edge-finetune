"""
03_merge_export.py
==================
LoRA adapter + base model 을 병합해 단일 safetensors 모델로 export.
이후 llama.cpp 의 convert_hf_to_gguf.py 입력이 됨.

사용법:
    HF_TOKEN=hf_xxx python scripts/03_merge_export.py \\
        --base google/gemma-3-1b-it \\
        --adapter models/gemma-edge-lora/final \\
        --out models/gemma-edge-merged
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="google/gemma-3-1b-it")
    ap.add_argument("--adapter", type=Path, default=Path("models/gemma-edge-lora/final"))
    ap.add_argument("--out", type=Path, default=Path("models/gemma-edge-merged"))
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    print(f"[merge] base={args.base} adapter={args.adapter}")
    tokenizer = AutoTokenizer.from_pretrained(args.base, token=hf_token)
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        device_map="cpu",  # merge 는 CPU 에서도 가능 (1B 기준 8GB RAM 이내)
        token=hf_token,
    )
    merged = PeftModel.from_pretrained(base, str(args.adapter))
    merged = merged.merge_and_unload()

    args.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.out), safe_serialization=True)
    tokenizer.save_pretrained(str(args.out))
    print(f"[merge] saved -> {args.out}")


if __name__ == "__main__":
    main()
