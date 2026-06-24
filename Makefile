# Gemma Edge Finetune - 파이프라인 단축 명령
#
# 사용 예:
#   make install-infer      # 로컬 추론 의존성
#   make install-train      # 학습 의존성 (GPU 환경)
#   make prepare            # data/train.jsonl -> data/prepared/*
#   make train              # QLoRA 학습 (HF_TOKEN 필요)
#   make merge              # LoRA 병합
#   make gguf               # GGUF + 양자화 (LLAMA_CPP 필요)
#   make bench              # tuned vs base 비교
#   make run PROMPT="..."   # 단일 추론

PY ?= python
BASE_MODEL ?= google/gemma-3-1b-it
NAME ?= gemma-edge
LLAMA_CPP ?= $(HOME)/llama.cpp

.PHONY: install-infer install-train prepare train merge gguf bench run clean help

help:
	@grep -E '^[a-zA-Z_-]+:.*##' Makefile | sed 's/:.*##/	-/'

install-infer: ## CPU 추론 의존성 설치
	$(PY) -m pip install -r requirements.txt

install-train: ## 학습 의존성 설치 (GPU)
	$(PY) -m pip install -r requirements-train.txt

prepare: ## Alpaca jsonl -> Gemma chat 포맷
	$(PY) scripts/01_prepare_data.py \
		--train data/train.jsonl --eval data/eval.jsonl --out data/prepared

train: ## QLoRA 파인튜닝 (HF_TOKEN 필요)
	$(PY) scripts/02_finetune_lora.py \
		--base $(BASE_MODEL) --data data/prepared --out models/$(NAME)-lora

merge: ## LoRA + base 병합
	$(PY) scripts/03_merge_export.py \
		--base $(BASE_MODEL) \
		--adapter models/$(NAME)-lora/final \
		--out models/$(NAME)-merged

gguf: ## llama.cpp GGUF + Q4_K_M/Q5_K_M/Q8_0 양자화 (LLAMA_CPP 필요)
	LLAMA_CPP=$(LLAMA_CPP) $(PY) scripts/04_to_gguf.py \
		--src models/$(NAME)-merged --out models/gguf --name $(NAME)

bench: ## tuned vs base GGUF 비교 (BASE_GGUF 옵션)
	$(PY) scripts/05_benchmark.py \
		$(if $(BASE_GGUF),--base-gguf $(BASE_GGUF),) \
		--tuned-gguf models/gguf/$(NAME)-Q4_K_M.gguf \
		--eval data/eval.jsonl --out docs/BENCHMARKS.md

run: ## 단일 추론. PROMPT="..." TASK=pii|energy|policy
	$(PY) scripts/06_inference.py \
		--model models/gguf/$(NAME)-Q4_K_M.gguf \
		--prompt "$(PROMPT)" --task $(or $(TASK),pii)

clean: ## 학습 산출물 제거
	rm -rf models/$(NAME)-lora models/$(NAME)-merged models/gguf data/prepared
