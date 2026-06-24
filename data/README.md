# 데이터셋 설명

## 구성

| 파일 | 행수 | 용도 |
|---|---|---|
| `train.jsonl` | 110 | LoRA 학습용 |
| `eval.jsonl` | 25 | 정량 평가용 (튜닝 전/후 비교) |

## 도메인 혼합 비율 (train.jsonl 기준)

| 도메인 | 행수 | 비율 | 내용 |
|---|---|---|---|
| 금융 PII 탐지·분류 | 약 50 | 45% | RRN/카드/계좌/주소/이메일/IP 등 PII 탐지 + 마스킹/가명화 권장조치 |
| 비식별화 정책 Q&A | 약 10 | 9% | K-익명성, FPE, GDPR, 가명정보 등 정책 Q&A |
| 에너지·탄소 Q&A | 약 50 | 46% | Scope 1/2/3, RE100, PPA, REC, ESS, CBAM, SBTi 등 용어 Q&A |

## 포맷

Alpaca 변형 (한국어):

```json
{
  "instruction": "다음 텍스트에서 개인정보(PII)를 탐지하고 유형을 분류하세요.",
  "input": "홍길동(주민번호 901231-1234567)은 서울 강남구에 거주합니다.",
  "output": "탐지된 PII: [성명: 홍길동, RRN: 901231-1234567, ...]"
}
```

`scripts/01_prepare_data.py` 가 Gemma chat template (`<start_of_turn>user ... <start_of_turn>model ...`) 으로 변환합니다.

## 생성 방법

- **사람 손으로 직접 작성** (LLM 미사용).
- 모든 RRN/카드번호/계좌번호는 **테스트용 가상 값** (Luhn 통과 안 함). 실제 개인정보 포함 0건.
- 주민번호 예시도 패턴만 보여주는 더미 (901231-1234567 등). 실제 인물과 무관.

## 라이선스

- 데이터셋: CC BY 4.0 (2026)
- 모델 (Gemma): Google Gemma Terms of Use 별도 적용
