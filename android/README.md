# Android (MediaPipe LLM Inference) 안내

본 폴더는 **옵션** 입니다. 실제 Android Studio 프로젝트 스캐폴딩은 포함하지 않고, `docs/MOBILE.md` 에 적힌 가이드의 진입점만 둡니다.

## 빠른 시작

1. `docs/MOBILE.md` 의 "1. .task 변환" 절차로 `models/gemma-edge.task` 생성
2. Android Studio 에서 Empty Activity 프로젝트 생성 (Kotlin)
3. `app/build.gradle` 의존성에 `com.google.mediapipe:tasks-genai:0.10.14` 추가
4. `docs/MOBILE.md` 의 Kotlin 스니펫을 `MainActivity.kt` 에 복사
5. `.task` 파일을 `adb push` 또는 앱 assets 에 포함

## 디바이스 권장 사양

- RAM 6GB+, Android 12+, Snapdragon 8 Gen 2 / Tensor G3 이상
- Q4_K_M 양자화 후 RAM 사용 약 900MB

## 라이선스 주의

- Gemma 모델은 [Gemma Terms of Use](https://ai.google.dev/gemma/terms) 적용. 상업 사용 가능하나 제한 사항(허용 정책, 출력 책임 등) 확인 필수.
