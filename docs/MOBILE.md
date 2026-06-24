# Mobile / Edge Deployment

## 옵션 비교

| 런타임 | 플랫폼 | 입력 포맷 | 비고 |
|---|---|---|---|
| **MediaPipe LLM Inference** | Android / iOS / Web | `.task` (TFLite 변환) | Google 공식, Gemma 3 1B 지원 |
| MLC LLM | Android / iOS | MLC 컴파일 weight | TVM 백엔드, OpenCL/Metal |
| llama.cpp Android | Android (NDK) | GGUF | CPU only, JNI 래퍼 필요 |
| Ollama | Termux 등 | GGUF | 실험적 |

본 프로젝트는 **MediaPipe LLM Inference** 를 권장합니다 (가장 안정 + Gemma 공식 경로).

## 1. Gemma 3 1B -> MediaPipe `.task` 변환

MediaPipe 는 `.task` 포맷을 요구합니다. 변환 두 가지 경로:

### 경로 A: HuggingFace 공식 변환본 활용 (베이스 모델)
- https://huggingface.co/litert-community/Gemma3-1B-IT 에서 `.task` 다운로드.
- 파인튜닝 적용을 위해서는 LoRA 어댑터를 적용한 새 `.task` 가 필요 (경로 B).

### 경로 B: 직접 변환 (튜닝 모델 적용)

```bash
pip install ai-edge-torch ai-edge-litert mediapipe-model-maker

# 변환 스크립트 (개념)
python -c "
from ai_edge_torch.generative.examples.gemma3 import gemma3_1b
from ai_edge_torch.generative.utilities import converter

model = gemma3_1b.build_model('models/gemma-edge-merged')
converter.convert_to_tflite(
    model,
    output_path='models/gemma-edge.task',
    prefill_seq_len=1024,
    quantize='dynamic_int8',
)
"
```

> 실제 API 는 ai-edge-torch 버전에 따라 변동. 공식 가이드: https://ai.google.dev/edge/mediapipe/solutions/genai/llm_inference

## 2. Android 앱 (Kotlin) 예시

`android/app/src/main/java/com/example/gemmaedge/MainActivity.kt`:

```kotlin
package com.example.gemmaedge

import android.os.Bundle
import androidx.activity.ComponentActivity
import com.google.mediapipe.tasks.genai.llminference.LlmInference

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val options = LlmInference.LlmInferenceOptions.builder()
            .setModelPath("/data/local/tmp/gemma-edge.task")
            .setMaxTokens(512)
            .setTopK(40)
            .setTemperature(0.2f)
            .build()

        val llm = LlmInference.createFromOptions(this, options)

        val prompt = """<start_of_turn>user
            |고객 김영희님의 휴대폰 010-1234-5678로 OTP를 발송했습니다.
            |<end_of_turn>
            |<start_of_turn>model
            |""".trimMargin()

        val result = llm.generateResponse(prompt)
        // result -> "탐지된 PII: [성명: 김영희, 휴대전화번호: ...]"
    }
}
```

`app/build.gradle`:

```groovy
dependencies {
    implementation 'com.google.mediapipe:tasks-genai:0.10.14'
}
```

`.task` 파일을 ADB 로 푸시:

```bash
adb push models/gemma-edge.task /data/local/tmp/
```

## 3. 디바이스 요구사항

| 항목 | 최소 | 권장 |
|---|---|---|
| RAM | 3 GB | 6 GB |
| 저장공간 | 1 GB | 2 GB |
| Android | 12 (API 31) | 14+ |
| 칩셋 | Snapdragon 7 Gen 1 / Tensor G2 | Snapdragon 8 Gen 2 / Tensor G3 |

## 4. 검증

```kotlin
// 응답 시간 측정
val t0 = System.currentTimeMillis()
val result = llm.generateResponse(prompt)
val dt = System.currentTimeMillis() - t0
Log.d("GemmaEdge", "tokens=${result.length / 4} time=${dt}ms")
```

기대값: Pixel 8 기준 첫 토큰 1~2초, 후속 10 tok/s 내외 (Q4 양자화 시).

## 5. 트러블슈팅

| 증상 | 원인 | 해결 |
|---|---|---|
| `OutOfMemoryError` | RAM 부족 | maxTokens 줄이기, Q4 더 작은 양자화 |
| 첫 토큰 매우 느림 | 모델 로딩 | 앱 시작 시 미리 createFromOptions 호출 |
| 응답 깨짐 | 토크나이저 미스매치 | `.task` 변환 시 동일 tokenizer 사용 확인 |
