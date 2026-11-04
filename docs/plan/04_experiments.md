# 04. 실험 계획

공통: 고정 분할(train 16,000 / val 4,000, seed 42), 후보는 항상 전체 50,000 상품, 선택 지표 Recall@10.
결과 숫자는 `experiments/results_log.md`에 기록한다.

## A. 필수 3방법 (보고서 표에 Kaggle 점수 필수)

| ID | 방법 | 상태 | 실행 |
|---|---|---|---|
| A1 | BM25 (메타데이터 4필드, 리뷰 5개 연결) | 로컬 완료, Kaggle 미제출 | `scripts/run_bm25.sh` |
| A2 | Dense retrieval: 고정 BERT, balanced5·128토큰, mean / CLS pooling | 코드 준비 | `scripts/run_aws_queue.sh` (core) |
| A2' | Dense + projection head (lr 1e-3, 3e-4, 대조 학습) | 코드 준비 | 같은 큐 |
| A3 | LTR fine-tuning: BERT 마지막 2층 해제, in-batch + 하드 네거티브 1, 대조 손실 | 코드 준비 | 같은 큐 (bert_top2) |

선택 실험 (`--include-optional`): concat_head 128, balanced5 256, bert_top4.

## B. 개선 후보 (A의 결과를 보고 우선순위 결정)

| ID | 아이디어 | 기대 효과 | 비고 |
|---|---|---|---|
| B1 | BM25 + dense RRF 융합 (가중치 0.25/0.5/0.75) | 어휘 일치와 의미 일치 보완 | `export_predictions --bm25-weight` 이미 지원 |
| B2 | 더 많은 층 fine-tuning / 더 긴 학습 | 도메인 적응 | 비용 측정 후 |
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
