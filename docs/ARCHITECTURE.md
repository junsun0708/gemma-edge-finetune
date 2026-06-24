# Architecture

## 파이프라인

```mermaid
flowchart LR
    A["data/train.jsonl\n(110 rows: PII 60 + 에너지 50)"] --> B[01_prepare_data.py]
    B --> C["data/prepared\n(Gemma chat format)"]
    C --> D[02_finetune_lora.py]
    E["google/gemma-3-1b-it\n(HF Hub, 라이선스 동의)"] --> D
    D --> F["models/gemma-edge-lora\n(LoRA r=16 adapter ~30MB)"]
    F --> G[03_merge_export.py]
    E --> G
    G --> H["models/gemma-edge-merged\n(safetensors bf16 ~2GB)"]
    H --> I[04_to_gguf.py]
    J["llama.cpp\n(convert + quantize)"] --> I
    I --> K1["gemma-edge-Q4_K_M.gguf\n~700MB"]
    I --> K2["gemma-edge-Q5_K_M.gguf\n~850MB"]
    I --> K3["gemma-edge-Q8_0.gguf\n~1.2GB"]
    K1 --> L1[06_inference.py\nllama-cpp-python]
    K1 --> L2[Ollama\nlocal mac/linux]
    K1 --> L3[MediaPipe LLM\nAndroid on-device]
    K1 --> M[05_benchmark.py\ntuned vs base 비교]
```

## 컴포넌트 선택 근거

### 모델: Gemma 3 1B IT

| 항목 | 결정 |
|---|---|
| **모델** | `google/gemma-3-1b-it` |
| **사이즈** | 1.0B params (4bit 양자화 시 ~700MB) |
| **이유 1** | 2025년 3월 출시 Gemma 3 시리즈 중 최소 모델, 32k context, 128 languages 지원으로 한국어 우수 |
| **이유 2** | Colab T4 (16GB) 에서 QLoRA 4bit 학습 시 batch 2 + grad accum 4 안정 동작 |
| **이유 3** | Q4_K_M 양자화 후 모바일 RAM (Android 2GB heap) 에 적재 가능 |
| **대안 폐기** | Gemma 2 2B 는 양자화 후도 1.5GB 로 모바일 부담. Gemma 3 4B 는 T4 학습 시 OOM 위험 |

### 파인튜닝: QLoRA

| 항목 | 값 | 근거 |
|---|---|---|
| Quantization | 4bit nf4 + double quant | bitsandbytes 표준, T4 VRAM 절약 |
| LoRA r | 16 | 도메인 적응 충분, 어댑터 ~30MB |
| LoRA alpha | 32 | r 의 2배 (관례) |
| target_modules | q,k,v,o_proj | attention 만 적응 (FFN 제외)로 학습 시간/메모리 최소 |
| Epochs | 3 | 110 rows 기준 overfitting 직전 |
| LR | 2e-4 | LoRA 표준 |
| Batch effective | 8 (2 x 4) | T4 안정 |

### 양자화: llama.cpp

| 타입 | 크기 (Gemma 3 1B 기준 추정) | 권장 용도 |
|---|---|---|
| F16 | 2.0 GB | 학습 직후 baseline |
| Q8_0 | 1.2 GB | 정확도 최우선 데스크탑 |
| Q5_K_M | 850 MB | 균형 (권장) |
| **Q4_K_M** | **700 MB** | **모바일·엣지 권장** |
| Q3_K_M | 550 MB | 모바일 RAM 1GB 환경 |

`Q4_K_M` 이 PPL 손실 1% 이내로 알려진 sweet spot.

### 추론 런타임

| 환경 | 런타임 | 비고 |
|---|---|---|
| macOS / Linux desktop | **Ollama** 또는 `llama-cpp-python` | Metal/CPU 최적화 |
| Windows | `llama-cpp-python` | OpenBLAS |
| Android | **MediaPipe LLM Inference** | XNNPACK + GPU delegate |
| iOS | MediaPipe / MLC LLM | Core ML 백엔드 |

## 데이터 도메인

- **금융 PII (60행)**: RRN/카드/계좌/주소/이메일/IP 탐지 + FPE/마스킹/가명화 권장조치 예시.
- **에너지·탄소 (50행)**: Scope 1/2/3, RE100, PPA, REC, ESS, CBAM, SBTi 등 용어 Q&A.

두 도메인을 하나의 모델에 학습해 **다목적 도메인 어시스턴트** 가능성을 보여주는 예제입니다.
