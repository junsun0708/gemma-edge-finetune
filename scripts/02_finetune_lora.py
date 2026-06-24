"""
02_finetune_lora.py
===================
Gemma 3 1B (또는 Gemma 2 2B) 를 QLoRA 로 파인튜닝.

- 4bit 양자화 로드 (bitsandbytes nf4)
- LoRA r=16, alpha=32, dropout=0.05
- Target: q_proj, k_proj, v_proj, o_proj
- Colab T4 (16GB) 1시간 내외 수렴 (Gemma 3 1B, 110 rows, 3 epoch)

사용법:
    HF_TOKEN=hf_xxx python scripts/02_finetune_lora.py \\
        --base google/gemma-3-1b-it \\
        --data data/prepared \\
        --out models/gemma-edge-lora

전제: data/prepared/train.jsonl, eval.jsonl 가 `text` 필드를 가짐.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="google/gemma-3-1b-it",
                    help="HuggingFace base model id. Gemma 2 사용 시 google/gemma-2-2b-it")
    ap.add_argument("--data", type=Path, default=Path("data/prepared"))
    ap.add_argument("--out", type=Path, default=Path("models/gemma-edge-lora"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Heavy deps inside main() so `python -m py_compile` syntax check 가 가능.
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token is None:
        print("[warn] HF_TOKEN 미설정. Gemma 는 라이선스 동의 후 토큰 필요.")

    # ---- Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.base, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- 4bit Quantization ----
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=bnb,
        device_map="auto",
        token=hf_token,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # ---- LoRA ----
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ---- Dataset ----
    data_files = {
        "train": str(args.data / "train.jsonl"),
        "eval": str(args.data / "eval.jsonl"),
    }
    ds = load_dataset("json", data_files=data_files)

    def tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_seq_len,
            padding=False,
        )

    ds_tok = ds.map(tokenize, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    # ---- Training ----
    args.out.mkdir(parents=True, exist_ok=True)
    train_args = TrainingArguments(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["eval"],
        data_collator=collator,
    )
    trainer.train()

    final_dir = args.out / "final"
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[finetune] LoRA adapter saved -> {final_dir}")


if __name__ == "__main__":
    main()
