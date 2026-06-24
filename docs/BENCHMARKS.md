# Benchmarks (템플릿)

`scripts/05_benchmark.py` 실행 후 자동 생성됩니다. 아래 표는 **예시 가이드**이며 실제 환경에서 채워집니다.

## 양자화 크기 비교 (Gemma 3 1B 기준 예상)

| Type | 파일 크기 | 상대 비 (vs F16) | RAM 사용 (추정) | 권장 환경 |
|---|---:|---:|---:|---|
| F16 | 2.0 GB | 100% | ~2.5 GB | 학습 결과 직후 |
| Q8_0 | 1.2 GB | 60% | ~1.5 GB | 데스크탑 정확도 우선 |
| Q5_K_M | 850 MB | 42% | ~1.1 GB | 균형 (CPU 추론) |
| **Q4_K_M** | **700 MB** | **35%** | **~900 MB** | **모바일·엣지 권장** |

## 추론 속도 (예상 토큰/초)

| 환경 | F16 | Q5_K_M | Q4_K_M |
|---|---:|---:|---:|
| MacBook M1 (8c CPU + Metal) | ~12 | ~22 | ~28 |
| Intel i7-12700 (CPU only) | ~6 | ~12 | ~18 |
| Pixel 8 (Tensor G3, MediaPipe) | - | - | ~10 |
| Colab T4 GPU | ~80 | ~150 | ~180 |

> 실제 측정값은 환경에 따라 다릅니다. `make bench` 가 자동 측정합니다.

## 도메인 정확도 (튜닝 전 vs 후 - 측정 후 자동 갱신)

| 모델 | 샘플수 | 평균 키워드 매칭 점수 | 평균 지연 (s) |
|---|---:|---:|---:|
| gemma-base-Q4_K_M (untuned) | 25 | (측정 예정) | (측정 예정) |
| gemma-edge-Q4_K_M (tuned) | 25 | (측정 예정) | (측정 예정) |

목표: **튜닝 후 점수가 base 대비 +0.15 이상** (PII 키워드 매칭 + 에너지/탄소 용어 적중률).

## 측정 명령

```bash
make bench BASE_GGUF=models/gguf/gemma-base-Q4_K_M.gguf
cat docs/BENCHMARKS.md   # 자동 덮어쓰기됨
```
