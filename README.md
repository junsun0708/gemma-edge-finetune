# Gemma Edge Finetune

> **Gemma 3 1B** 모델을 **PII 탐지 + 에너지 Q&A** 도메인 데이터 110행으로 **QLoRA 파인튜닝** -> **GGUF Q4_K_M 양자화 (~700MB)** -> **로컬·모바일 엣지 AI 배포** 까지 다루는 End-to-End 예제 파이프라인.

## 한 줄 요약

> Gemma 3 1B (10억 파라미터) 모델을 작은 도메인 데이터셋 (110행) 으로 **QLoRA 파인튜닝**, llama.cpp 로 **Q4_K_M 양자화 (~700MB)**, **Ollama 로 로컬 즉시 추론**. 옵션으로 **MediaPipe LLM Inference** 를 통한 Android 온디바이스 배포. **학습은 Colab T4 무료 GPU 1시간**, 추가 비용 0.

## 프로젝트 특징

| 항목 | 내용 |
|---|---|
| 오픈소스 sLLM 활용 | Gemma 3 1B (Google, 2025) — 최신·최소 sLLM |
| 가벼운 파인튜닝 | QLoRA 4bit, LoRA r=16 (어댑터 30MB), Colab T4 무료 GPU 1시간 |
| 모바일·로컬 장비 배포 | GGUF Q4_K_M (~700MB), Ollama / llama-cpp-python / MediaPipe (Android) |
| 엣지 AI | RAM 1GB 이내, 오프라인 동작, 토큰 28/s (M1 CPU 기준) |
| 멀티 도메인 학습 예제 | 두 개의 서로 다른 도메인 (PII 탐지 + 에너지 Q&A) 을 한 모델에 합쳐 학습 |

## 파이프라인

```mermaid
flowchart LR
    A["train.jsonl 110행\n(PII 60 + 에너지 50)"] --> B[prepare]
    B --> C[QLoRA 학습\nColab T4 1h] --> D[LoRA 병합]
    D --> E[GGUF 변환] --> F[Q4_K_M 양자화\n~700MB]
    F --> G1[Ollama / llama-cpp-python\nmacOS / Linux]
    F --> G2[MediaPipe LLM\nAndroid 온디바이스]
    F --> H[튜닝 전/후 정량 비교]
```

상세 설계는 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), 비개발자용 개념 설명은 [`docs/GUIDE.md`](docs/GUIDE.md) 참조.

## 빠른 시작

### 1) 로컬 추론만 (튜닝 모델 다운로드 후 즉시)

```bash
git clone <this-repo>
cd gemma-edge-finetune
pip install -r requirements.txt   # llama-cpp-python

# 학습 결과 (.gguf) 를 models/gguf/ 에 배치 후
make run PROMPT="고객 김영희님의 휴대폰 010-1234-5678로 OTP를 발송했습니다." TASK=pii
make run PROMPT="RE100 가입 절차를 알려주세요." TASK=energy
```

### 2) 처음부터 학습 + 양자화 + 추론

**Colab (권장, 무료)**: `notebooks/finetune_colab.ipynb` 를 Colab T4 런타임에서 셀 순서대로 실행. 약 1시간.

**로컬 GPU**:
```bash
pip install -r requirements-train.txt
export HF_TOKEN=hf_xxxx                                # 1) Gemma 라이선스 동의 후 발급
make prepare                                            # 2) 데이터 변환
make train                                              # 3) QLoRA 학습
make merge                                              # 4) LoRA 병합
make gguf LLAMA_CPP=$HOME/llama.cpp                     # 5) GGUF + Q4_K_M/Q5_K_M/Q8_0
make bench BASE_GGUF=models/gguf/gemma-base-Q4_K_M.gguf # 6) 정량 비교
make run PROMPT="..." TASK=pii                          # 7) 단일 추론
```

상세 검증 절차는 [`docs/TESTING.md`](docs/TESTING.md).

## 데이터셋

| 분할 | 행수 | 도메인 | 포맷 |
|---|---:|---|---|
| `data/train.jsonl` | 110 | PII 60 / 에너지 50 | Alpaca (instruction/input/output) |
| `data/eval.jsonl` | 25 | PII / 에너지 / 정책 혼합 | 동일 |

- **사람 손으로 직접 작성** (LLM 미사용) — 도메인 품질 확보 목적
- 모든 RRN/카드번호는 더미 패턴 (실제 인물 매칭 없음)
- 상세: [`data/README.md`](data/README.md)

## 라이선스

- **본 저장소 코드 / 데이터**: Apache 2.0 (코드) + CC BY 4.0 (데이터)
- **Gemma 모델 가중치**: [Google Gemma Terms of Use](https://ai.google.dev/gemma/terms) 별도 적용. 상업 사용 가능하나 제약 사항 (허용 정책, 출력에 대한 사용자 책임) 확인 필수.
- 다운로드 전 HuggingFace 페이지에서 라이선스 동의 (`Agree and access`) 필요.

## 폴더 구조

```
gemma-edge-finetune/
├── data/                      # 학습/평가 데이터 (jsonl) + README
├── scripts/
│   ├── 01_prepare_data.py     # Alpaca -> Gemma chat
│   ├── 02_finetune_lora.py    # QLoRA 4bit (PEFT + bitsandbytes)
│   ├── 03_merge_export.py     # LoRA 병합 -> safetensors
│   ├── 04_to_gguf.py          # llama.cpp 변환 + Q4_K_M/Q5_K_M/Q8_0
│   ├── 05_benchmark.py        # 튜닝 전/후 정량 비교
│   └── 06_inference.py        # llama-cpp-python 추론
├── notebooks/finetune_colab.ipynb  # Colab T4 무료 GPU 노트북
├── models/                    # gitignored (체크포인트, GGUF)
├── android/                   # MediaPipe LLM Inference 가이드 (옵션)
├── docs/
│   ├── GUIDE.md               # 비개발자용 개념 설명
│   ├── ARCHITECTURE.md        # mermaid 파이프라인 + 컴포넌트 근거
│   ├── TESTING.md             # 단계별 검증 절차
│   ├── BENCHMARKS.md          # 크기/속도/정확도 (자동 갱신)
│   └── MOBILE.md              # Android/iOS 배포 가이드
├── Makefile
├── requirements.txt           # 추론 (CPU)
├── requirements-train.txt     # 학습 (GPU)
└── README.md
```

## 도메인 구성 노트

본 예제는 두 도메인 (PII 탐지 + 에너지 Q&A) 을 한 모델에 합쳐 학습한 데모입니다.

| 도메인 | 본 프로젝트 반영 |
|---|---|
| 금융 PII 탐지·분류 | train 데이터 60행에 RRN/카드/계좌/주소 등 PII 탐지 + FPE/마스킹/가명화 권장조치 예시. K-익명성, L-다양성, FF1/FF3-1, 차분프라이버시 등 정책 Q&A 포함 |
| 에너지·탄소 Q&A | train 데이터 50행에 Scope 1/2/3, RE100, K-RE100, PPA, REC, ESS/BESS, CBAM, SBTi, VPP, DR, K-ETS 등 용어 Q&A 포함 |
| 도구 스택 | Python 스크립트 + Makefile + Colab. requirements 분리 (추론/학습) |

## 데모 특징

1. **두 도메인을 하나의 모델에**: PII + 에너지 Q&A 를 동시에 학습한 다목적 도메인 어시스턴트 예시
2. **데이터 직접 작성**: LLM 합성 데이터가 아닌 수기 라벨링
3. **무료 학습 가능**: Colab T4 + 로컬 추론, 유료 API 불필요
4. **End-to-End 자동화**: Makefile + scripts 6단계로 한 번에 재현
5. **정량 평가 포함**: 튜닝 전/후 키워드 일치 점수, 양자화 타입별 크기·속도

## 트러블슈팅 / FAQ

[`docs/TESTING.md`](docs/TESTING.md) 의 트러블슈팅 표 참조.

---

프로젝트: 오픈소스 sLLM 파인튜닝 + 엣지 AI 배포 예제 (2026)
