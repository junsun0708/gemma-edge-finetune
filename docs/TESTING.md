# TESTING - 단계별 검증

본 문서는 처음부터 끝까지 (데이터 준비 -> 학습 -> 양자화 -> 추론) **실제 동작 가능**한 절차를 검증 가능하게 정리합니다. Mock 없음.

## 0. 사전 요구사항

| 항목 | 내용 |
|---|---|
| HuggingFace 계정 | https://huggingface.co/google/gemma-3-1b-it 페이지에서 `Agree and access` 클릭 (Gemma Terms 동의) |
| HF 토큰 | https://huggingface.co/settings/tokens 에서 `read` 권한 토큰 발급 |
| GPU 환경 | Colab T4 (무료) 또는 16GB+ VRAM 로컬 GPU (CUDA 11.8+) |
| llama.cpp | `git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && cmake -B build && cmake --build build -j` |

## 1. 데이터 검증 (로컬, GPU 불필요)

```bash
cd /home/jyh/a-projects/gemma-edge-finetune

# 데이터 행 수 확인
wc -l data/train.jsonl data/eval.jsonl

# JSONL 유효성 (한 줄씩 파싱)
python -c "import json; [json.loads(l) for l in open('data/train.jsonl')]; print('train OK')"
python -c "import json; [json.loads(l) for l in open('data/eval.jsonl')]; print('eval OK')"

# Gemma chat 포맷 변환
python scripts/01_prepare_data.py
head -n 1 data/prepared/train.jsonl
```

**기대값**: `train OK`, `eval OK`, `train.jsonl` 첫 줄에 `<start_of_turn>user` 포함.

## 2. 학습 (Colab T4 권장)

### A안: Colab (무료, 권장)

`notebooks/finetune_colab.ipynb` 를 Colab 에서 열고 T4 런타임 선택 후 셀 순서대로 실행. 30~50분 소요.

### B안: 로컬 GPU

```bash
pip install -r requirements-train.txt
export HF_TOKEN=hf_xxxxxxxxx
make prepare
make train BASE_MODEL=google/gemma-3-1b-it
```

**기대값**:
- `models/gemma-edge-lora/final/adapter_model.safetensors` 생성
- 학습 loss 가 1.5 -> 0.5 이하로 감소
- eval loss 가 train loss 대비 0.3 이내 (overfitting 모니터)

## 3. 병합

```bash
make merge
ls -lh models/gemma-edge-merged
```

**기대값**: `model.safetensors` (또는 분할 파일) + `config.json` + `tokenizer.json` 존재. Gemma 3 1B 기준 약 2GB.

## 4. GGUF 양자화

```bash
# 1) llama.cpp 빌드 확인
ls $LLAMA_CPP/build/bin/llama-quantize

# 2) GGUF 변환 + 양자화
make gguf LLAMA_CPP=$HOME/llama.cpp

# 3) 크기 비교
ls -lh models/gguf/
```

**기대값** (Gemma 3 1B 기준):

| 파일 | 크기 |
|---|---|
| `gemma-edge-Q8_0.gguf` | ~1.1-1.3 GB |
| `gemma-edge-Q5_K_M.gguf` | ~800-900 MB |
| `gemma-edge-Q4_K_M.gguf` | ~650-750 MB |

## 5. 로컬 추론 (CPU)

```bash
pip install -r requirements.txt   # llama-cpp-python

# PII 탐지 테스트
make run PROMPT="고객 김영희님의 휴대폰 010-1234-5678로 OTP를 발송했습니다." TASK=pii

# 에너지·탄소 테스트
make run PROMPT="RE100 가입 절차를 알려주세요." TASK=energy
```

**기대 응답 (PII)**:
```
탐지된 PII: [성명: 김영희, 휴대전화번호: 010-1234-5678]
분류: 직접식별자 2건
권장 조치: 휴대전화번호 마스킹(010-****-5678) ...
```

**기대 응답 (에너지)**: RE100 정의 + K-RE100 이행수단 5가지 (녹색프리미엄/REC/PPA/자가발전/지분투자) 언급.

## 6. 정량 벤치마크 (튜닝 전 vs 후)

```bash
# 사전: 튜닝 전 base 모델의 GGUF 도 준비 (HF unsloth/gemma-3-1b-it-GGUF 등 활용)
# 예: wget https://huggingface.co/.../gemma-3-1b-it-Q4_K_M.gguf -O models/gguf/gemma-base-Q4_K_M.gguf

make bench BASE_GGUF=models/gguf/gemma-base-Q4_K_M.gguf
cat docs/BENCHMARKS.md
```

**기대값**: 튜닝 후 모델의 평균 키워드 매칭 점수가 base 대비 **0.15 이상** 향상.

## 7. Ollama 등록 (옵션)

```bash
# Modelfile 작성
cat > Modelfile <<'EOF'
FROM ./models/gguf/gemma-edge-Q4_K_M.gguf
TEMPLATE """<start_of_turn>user
{{ .Prompt }}<end_of_turn>
<start_of_turn>model
"""
PARAMETER stop "<end_of_turn>"
PARAMETER stop "<start_of_turn>"
PARAMETER temperature 0.2
EOF

ollama create gemma-edge -f Modelfile
ollama run gemma-edge "RE100 이 무엇인가요?"
```

## 8. 모바일 배포 (옵션, docs/MOBILE.md 참조)

Android 의 경우 MediaPipe LLM Inference API 로 `.task` 변환 후 적재 (별도 변환 필요). docs/MOBILE.md 의 예시 코드 참조.

## 트러블슈팅

| 증상 | 원인 | 해결 |
|---|---|---|
| `OSError: gated repo` | Gemma 라이선스 미동의 | HF 페이지에서 'Agree' 클릭 후 토큰 재발급 |
| CUDA OOM | T4 16GB 초과 | batch_size 1, max_seq_len 768 로 축소 |
| 양자화 실패 | llama.cpp 빌드 불완전 | `cmake --build build -j --target llama-quantize` 단독 실행 |
| llama-cpp-python ImportError | macOS Metal 미빌드 | `CMAKE_ARGS='-DGGML_METAL=on' pip install --upgrade --force-reinstall llama-cpp-python --no-cache-dir` |
| 응답이 base 모델과 차이 없음 | LoRA 미적용 (병합 실패) | `models/gemma-edge-merged` 의 model.safetensors 해시가 base 와 다른지 확인 |
