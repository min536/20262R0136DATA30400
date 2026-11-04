# 04. 실험 계획

공통: 고정 분할(train 16,000 / val 4,000, seed 42), 최종 평가는 전체 50,000 상품을 검색하는 경로를 기준으로 하고, 후보를 줄여 재정렬할 때는 후보 생성 성능·크기도 함께 기록한다. 선택 지표 Recall@10. 기존 4,000건은 반복 사용한 선택 DEV이며 독립 확인셋으로 부르지 않는다.
결과 숫자는 `experiments/results_log.md`에 기록한다.

## A. 필수 3방법 (보고서 표에 Kaggle 점수 필수)

| ID | 방법 | 상태 | 실행 |
|---|---|---|---|
| A1 | BM25 (메타데이터 4필드, 리뷰 5개 연결) | 원래 기준선 18.20%, 추가 DEV 최선 19.825%, Kaggle 미제출 | `scripts/run_bm25.sh`, `scripts/verify_cpu_trials.py` |
| A2 | Dense retrieval: 고정 BERT, balanced5·128토큰, mean / CLS pooling | 코드 준비 | `scripts/run_aws_queue.sh` (core) |
| A2' | Dense + projection head (lr 1e-3, 3e-4, 대조 학습) | 코드 준비 | 같은 큐 |
| A3 | LTR fine-tuning: BERT 마지막 2층 해제, in-batch + 하드 네거티브 1, 대조 손실 | 코드 준비 | 같은 큐 (bert_top2) |

선택 실험 (`--include-optional`): concat_head 128, balanced5 256, bert_top4.

현재 모델은 고정 revision의 원본 12층 `google-bert/bert-base-uncased`다. `bert_top2/top4`는 마지막 2/4개 기존 층을 학습한다는 뜻이다. 새 깊은 head·추가 층·다른 깊은 backbone은 아직 구현·선택되지 않았다. projection은 동결 특징 위 학습 비교이며, 실제 encoder fine-tuning인 A3와 별도로 보고한다.

원래 BM25 top100의 DEV 정답 포함률은 **47.275%**다. 그 100개만 재정렬하면 그 후보 생성의 한계를 넘을 수 없다. 전체 catalog dense 또는 BM25+dense 후보 합집합은 별도 실험이며 이 상한을 그대로 적용하지 않는다. 준비된 hard-negative/융합 입력은 원래 BM25 설정에서 생성했으므로 추가 최선 설정과 자동으로 같아지지 않는다.

## B. 개선 후보 (A의 결과를 보고 우선순위 결정)

| ID | 아이디어 | 기대 효과 | 비고 |
|---|---|---|---|
| B1 | BM25 + dense RRF 융합 (가중치 0.25/0.5/0.75) | 어휘 일치와 의미 일치 보완 | `export_predictions --bm25-weight` 이미 지원 |
| B2 | 더 많은 층 fine-tuning / 더 긴 학습 / 깊은 head·구조 | 도메인 적응·표현력 비교 | CSV 채점상 모델 실행 상한을 가정하지 않음. 실제 비용 측정, PRO 6000은 미확인 자원 |
| B3 | BM25·dense 상위 후보로 하드 네거티브 마이닝 | 비슷한 상품 구분력 | |
| B4 | 상위 50~100 후보 cross-encoder 재정렬 | Recall@10 직접 개선 | 학습 비용 큼 |
| B5 | category_path 보조 분류 → 카테고리 점수 결합 | 다른 카테고리 오답 제거 | taxonomy 500 경로 활용 |
| B6 | 리뷰 5개 개별 인코딩 후 점수 집계 (max/mean) | 긴 리뷰 잘림 완화 | |
| B7 | BM25 파라미터·필드 가중치 (title 가중) | 저비용 개선 | 검증 분할에서만 튜닝 |
| B8 | 테스트 리뷰 활용 self-training / pseudo-label | 원문에서 허용 | 검증 누수 주의 |

## 기록 원칙

- 각 실험: 설정 파일, 코드 지문, 시드, 실행 시간, 로컬 Recall@1/5/10·MRR@10, Kaggle 점수(제출 시)
- DEV에서 고른 융합 가중치를 독립 확인처럼 쓰지 않는다.
- 실패한 시도도 보고서 ablation 재료이므로 남긴다.
- 깊이만 늘린 효과를 주장하려면 같은 분할·입력·노출 수/optimizer step을 맞춘 비교와 비용을 함께 남긴다. 인톤의 깊은 모델 관측을 이 과제의 개선 증거로 쓰지 않는다.
- 8,192 padded-token/최대 128행은 초기 배치 설정이다. 실제 GPU 처리량을 재서 조정한다. OOM으로 microbatch가 줄면 대조 손실의 in-batch negative 범위가 바뀔 수 있으므로 유효 배치 크기만 같다고 동등한 실험으로 보지 않는다.
