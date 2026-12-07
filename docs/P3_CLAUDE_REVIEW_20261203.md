# P3 독립 검증 기록 (Claude, 2026-12-03)

> 작성: Claude(coordinator). 실행 기록은 Antigravity의 [P3_EXECUTION_LOG_20261202.md](P3_EXECUTION_LOG_20261202.md), 계획과 사전 등록 규칙은 [P3_COMPLETION_RUNBOOK_20261202.md](P3_COMPLETION_RUNBOOK_20261202.md)에 있다. 이 문서는 Claude가 별도 코드로 다시 계산한 결과와 판단만 담는다. 리뷰 원문·ID·CSV 행은 넣지 않았다(집계·경로·SHA만).

## 1. 한눈에

| 항목 | 상태 | 핵심 수치 |
|---|---|---|
| A2 (`A2_plus_p3c`) C3 재계산 | 기록과 일치 | DEV primary nested 3,024 / 4,000 |
| A2 제출 (사용자 승인, 승인 C) | 완료 | ref 59283889, Public **0.78275** (P3-A 0.76664 대비 +0.01611) |
| P3-B (DeBERTa-v3-large) C1 재계산 | 기록과 일치, 누출 없음 | 단독 hits@10 3,025, 단순 융합 +148 |
| S3 관문과 R3 | 사전 규칙 적용 결과 K = 150 | test 2,978,700쌍 전부 채점 |
| S3-6 Kaggle fp16 probe | 통과 확인 | r 0.99998 / 0.99996, 최대 메모리 7.6 GiB, 19.7쌍/s × 2 |
| S4 Session 1 승인 B | **사용자 결정 대기** | 권고: 승인하되 Session 2는 실측 뒤 크기 결정 |

## 2. A2 C3 (S7-5) 재계산

스크립트: `/private/tmp/claude-501/-Users-handongmin-Desktop-KU-26-2R---CLASS-BIG-DATA-final-project/5ec8eb18-c3bd-4b98-8f0a-5b57f68eabd7/scratchpad/check_a2_c3.py`

| 항목 | Antigravity 기록 | Claude 재계산 |
|---|---|---|
| 회수 점수 SHA | `e399d3ed…` (DEV), `a00da266…` (test) | 같음. 전부 finite, GPU 2개 결과 병합과 일치 |
| P3-A 단독 150 → 200후보 | 2,786 → 2,787 | 같음 (후보 정렬 확인) |
| 200후보 안 DEV 정답 | 3,833 | 같음. 추가 50칸과 기존 150칸 중복 행 0 |
| R1 1단 pre-CSLS | 2,977 vs 2,925, +52, 121승/69패 | 같음. 짝 bootstrap 95% 구간 [+26, +79]건 |
| R1 2단 DEV-only nested | 3,009 | 같음 |
| R4 primary nested | 3,024, fold별 598/612/603/619/592 | 같음 |
| 추가 50칸 정답의 top-10 진입 | +59 | 같음 |
| test CSV `runs/eval_a2_plus_p3c_20261203/2024320196_final.csv` | SHA `05e58d24…` | 19,858행·11열·행마다 서로 다른 10개·카탈로그 ID·질의 순서가 P3-A CSV와 같음. 저장된 top-10과 19,858행 일치 |
| P3-A CSV 대비 | top-1 일치 84.79%, 평균 겹침 8.0256 | 같음 |
| 허브 통계 | 서로 다른 top-1 17,629, 최대 top-10 등장 39 | 같음 |

- **누출 점검:** P3-C bi-encoder는 train 질의만으로 학습한다(`operations/biencoder_p3c.py:210`). 추가 후보 50개도 라벨 없이 뽑았다.
- **확인하지 못한 것:** R4 짝 비교 신뢰구간(+0.5–1.9%p)은 다시 계산하지 못했다. P3-A 기준선 실행이 질의별 primary nested 결과를 저장하지 않았기 때문이다.
- **주의:** 두 변형 중 하나를 DEV로 고른 단계는 사전 등록 절차이지만, DEV 점수가 약간 낙관적일 수 있다.

### 제출 (S6, 사용자 승인 12-03)

- ref **59283889**, 2026-12-03 03:34:54 UTC (12:34 KST)
- 제출 전 SHA `05e58d245bd9f35e769790df28a99aed9fcf26f87b6d2795ca16500e2f1cebe7`, 헤더 포함 19,859줄
- Public **0.78275**. R5 기준(0.76664 − 0.005)보다 높아 통과. private은 미공개
- 최종 후보는 계획대로 P3-B 뒤 R7로 정한다. R7 비교 기준은 `A2_plus_p3c` (3,024)

## 3. P3-B C1 재계산

스크립트: `/private/tmp/claude-501/-Users-handongmin-Desktop-KU-26-2R---CLASS-BIG-DATA-final-project/5ec8eb18-c3bd-4b98-8f0a-5b57f68eabd7/scratchpad/check_p3b_c1.py`

- **무결성:** DEV 점수 `d5a9d599…`, 가중치 `13dd9b45…`가 기록과 같다. shard 5개를 이어 붙이면 `scores.npy`와 같다.
- **누출 없음:**
  - 학습 질의 16,000개는 DEV 4,000개·test 19,858개와 겹치지 않는다.
  - 학습 정답 상품과 DEV 정답 상품도 겹치지 않는다.
  - DEV 점수의 질의·후보 순서는 M3 캐시와 4,000행 모두 같다.
- **단독 성능 (기록과 같음):**

  | 모델 | hits@10 | hits@1 | hits@5 | MRR@10 |
  |---|---:|---:|---:|---:|
  | P3-B DeBERTa-v3-large | 3,025 | 1,755 | 2,686 | 0.538 |
  | P3-A RoBERTa-large | 2,786 | | | |
  | M3 스택 | 2,853 | | | |

- **방법이 다른 독립 검산:** 단순 z점수 가중합으로 다시 맞췄다. 가중치는 fold 하나를 빼고 골랐다.

  | 조합 | DEV hits@10 |
  |---|---:|
  | M3 + P3-A | 2,932 |
  | M3 + P3-A + P3-B | 3,080 |

  - 차이 **+148**, 214승/66패, 95% 구간 [+115, +181]건이다. 5개 fold 모두 올랐다.
  - 고른 P3-B 가중치가 격자 상한(2.0)에 붙었다. P3-B가 가장 강한 신호라는 뜻이다.
  - LightGBM 스택의 +195와 방향이 같다.
- P3-B와 P3-A 점수의 질의별 상관 평균은 0.82다.

## 4. R3 결과와 test 채점 (S3-6, S4)

- R3 사전 규칙: K = 40/60/80/100의 마스킹 손실이 4–16건으로 기준(≤ 2)을 넘는다. 따라서 **K = 150**이다.
- **S3-6 probe 확인** (`runs/kaggle_p3b_probe_20261203_retrieved/`):

  | 항목 | GPU 0 | GPU 1 |
  |---|---|---|
  | 장비·정밀도 | Tesla T4, fp16 | Tesla T4, fp16 |
  | NaN/inf | 없음 | 없음 |
  | r | 0.99998 | 0.99996 |
  | 최대 오차 | 0.148 | 0.102 |
  | 최대 메모리 | 7.6 GiB | 7.6 GiB |
  | 속도 | 19.7쌍/s | 19.7쌍/s |

- **12시간 한도 대비:** 세션 설정은 11.5h(41,400초)이고, 0.5h 전에 스스로 멈추며 끝난 shard를 저장한다(`operations/launch_p3b_test_topk.py:170`, `operations/kaggle_p3a_test_session.py:262`).
- **21h 추정의 불확실성:**
  - 속도는 GPU당 512쌍, 2분 실행에서 잰 값이다.
  - T4 한 장이 L4의 0.68배로 나왔다. P3-A(RoBERTa)는 0.55배였다.
  - 20% 느리면 세션 하나가 약 8.75h다. 그러면 Session 1+2(17.5h)가 이번 주 남은 할당(약 17h, 추정)을 넘는다.
- **권고:** Session 1을 끝까지 돌려 test 실측 속도를 얻는다. 그 뒤 남은 할당에 맞춰 Session 2의 열 수를 정한다.

## 5. D5 (남은 AWS 약 17.65h) 판단 메모

| 후보 | AWS | Kaggle | 판단 |
|---|---|---|---|
| RoBERTa-large 20k | 학습 3.9h (test 9.1h까지 AWS에서 해도 13h) | 0 | 여유 있음 |
| DeBERTa-v3-large 20k | 학습 약 15.6h (여유 약 2h) | test 약 21h (12-05 리셋 뒤 남는 약 23h 안, 여유 약 2h) | 숫자상 가능하지만 양쪽 여유가 얇다 |

- DeBERTa 20k의 남은 조건:
  - 20k용 입력·config·사전 등록이 아직 없다.
  - DEV로 검증할 수 없다. 16k와 20k CE 점수의 분포 점검 절차를 먼저 등록해야 한다.
  - Session 1의 실측 속도를 보고 정한다.
- S4 속도가 느리게 나오면, test 일부를 남는 AWS로 나눠 채점하는 방안도 다시 고려한다. D4 Kaggle 확정은 그대로이고, 바꿀 때는 사용자 결정이 필요하다.

## 6. 남은 결정

1. **승인 B:** S4 Session 1 (열 0–50, 약 7h, 무료 Kaggle). Session 2는 실측 뒤 크기를 정한다.
2. **D5:** Session 1 실측 뒤 RoBERTa 20k / DeBERTa 20k / 미진행 중 선택한다.
3. **R7:** P3-B test 점수가 나오면 P3-B 단독판과 P3-B + A2 결합판을 `A2_plus_p3c` (3,024)와 비교한다.
