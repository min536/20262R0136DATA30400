# 04. 실험 계획

공통: 고정 분할(train 16,000 / val 4,000, seed 42), 최종 평가는 전체 50,000 상품을 검색하는 경로를 기준으로 하고, 후보를 줄여 재정렬할 때는 후보 생성 성능·크기도 함께 기록한다. 선택 지표 Recall@10. 기존 4,000건은 반복 사용한 선택 DEV이며 독립 확인셋으로 부르지 않는다.
결과 숫자는 `experiments/results_log.md`에 기록한다.

## A. 필수 3방법 (보고서 표에 Kaggle 점수 필수)

| ID | 방법 | 상태 | 실행 |
|---|---|---|---|
| A1 | BM25 (메타데이터 4필드, 리뷰 5개 연결) | 원래 기준선 18.20%, 추가 DEV 최선 19.825%, Kaggle 미제출 | `scripts/run_bm25.sh`, `scripts/verify_cpu_trials.py` |
| S5-lex | **S1 top-200 + LambdaMART 어휘 재정렬 (CPU, 2026-11-05)** | DEV R@10 55.65% (+4.25%p), Kaggle 미제출 | `scripts/run_stage5_rerank.sh --plan configs/stage5_lexical_rerank.json` (`.venv-rerank`, `requirements-rerank.txt`) |
| S5-v2 | **S1 top-200 + LambdaMART, 어휘 + 카테고리 분류 + TF-IDF/LSA 신호 (CPU, 2026-11-05)** | DEV R@10 **59.575%** (S5-lex 대비 +3.925%p), Kaggle 미제출 | `scripts/run_stage5_signals.sh --plan configs/stage5_rerank_v2.json` (`.venv-rerank`) |
| S1 | **BM25F + binary 질의 (Stage 1 확정, B7 완료)** | DEV R@10 51.40%, R@200 87.725%, Kaggle 미제출 | `scripts/run_stage1_lexical.sh --plan configs/stage1_lexical_v3.json` |
| S5-dense | **S5-v2 점수 + bert_top2 cosine z점수 결합 (CPU, 2026-11-05)** | DEV R@10 **62.125%** (DEV 5-fold 교차적합, S5-v2 대비 +2.55%p), Stage 6 후보 순서의 기준, Kaggle 미제출 | `scripts/run_stage5_fusion.sh --plan configs/stage5_dense_fusion.json` (`.venv-rerank`) |
| S6-CE | S5-dense 상위 50 + AWS cross-encoder(1 epoch, 128+128토큰) + 8특징 LambdaMART (2026-11-06) | DEV R@10 66.625%, **Kaggle 0.67851** | `reviewmatch.ce_fusion`, `configs/stage6_ce_fusion.json` |
| S6-K C4 | 상위 100 + Kaggle cross-encoder(2 epoch, 256+256토큰) + 같은 8특징 (2026-11-06) | DEV R@10 69.225%, **Kaggle 0.71155** | `configs/stage6_kaggle_ce_q256_test.json` |
| **S6-K U50** | **C4 + bi-encoder 추가 후보 50개 (2026-11-07, 현재 제출 후보)** | DEV R@10 **70.600%**, **Kaggle 0.72273** | `configs/stage6_kaggle_ce_union.json`, 저장 점수부터의 재현은 `scripts/replay_u50.sh` |
| A2 | Dense retrieval: 고정 BERT, balanced5·128토큰, mean / CLS pooling | **AWS 완료**: DEV R@10 mean 1.95%, CLS 0.175%. test CSV 로컬 생성 | `scripts/run_aws_queue.sh` (core) |
| A2' | Dense + projection head (lr 1e-3, 3e-4, 대조 학습) | **AWS 완료**: 20.175% / 19.05% | 같은 큐 |
| A3 | LTR fine-tuning: BERT 마지막 2층 해제, in-batch + 하드 네거티브 1, 대조 손실 | **AWS 완료**: 27.575%, BM25F 융합 54.925% | 같은 큐 (bert_top2) |

선택 실험 (`--include-optional`): concat_head 128, balanced5 256, bert_top4.

현재 모델은 고정 revision의 원본 12층 `google-bert/bert-base-uncased`다. `bert_top2/top4`는 마지막 2/4개 기존 층을 학습한다는 뜻이다. 새 깊은 head·추가 층·다른 깊은 backbone은 아직 구현·선택되지 않았다. projection은 동결 특징 위 학습 비교이며, 실제 encoder fine-tuning인 A3와 별도로 보고한다.

원래 BM25 top100의 DEV 정답 포함률은 **47.275%**다. 그 100개만 재정렬하면 그 후보 생성의 한계를 넘을 수 없다. 전체 catalog dense 또는 BM25+dense 후보 합집합은 별도 실험이며 이 상한을 그대로 적용하지 않는다. 준비된 hard-negative/융합 입력은 원래 BM25 설정에서 생성했으므로 추가 최선 설정과 자동으로 같아지지 않는다.

## B. 개선 후보 (연구 흐름 단계별)

각 후보는 [연구 흐름](03_roadmap.md)의 해당 단계 질문에 답하기 위한 실험이다. 실제 순서는 앞 단계 결과의 분기를 따른다. 비고의 상태는 2026-11-10 기준이며, 미시험 후보의 실행 순서와 근거는 [다음 방향](../NEXT_DIRECTIONS_20261110.md)에 있다.

| ID | 단계 | 아이디어 | 기대 효과 | 비고 |
|---|---|---|---|---|
| B7 | 1 | BM25 파라미터·필드 가중치 (title 가중) | 저비용 개선, 어휘 한계 확정 | 검증 분할에서만 튜닝, CPU |
| D1 | 3 | 각 검색기·BM25∪dense 합집합의 R@10/50/100/200, 오류 구간 | 후보 병목과 순위 병목 구분 | 진단 측정. 재정렬 상한으로 함께 보고 |
| B2 | 4 | 12층 전체 fine-tuning / 더 긴 학습 / 깊은 head·구조 | 도메인 적응·표현력 비교 | **미시험**: bi-encoder는 마지막 2층·1,000 update 그대로. cross-encoder는 전체 층을 학습함. 다음 방향 후보 1(CE backbone)·2(bi-encoder) |
| B3 | 4 | 현재 검색기 상위 오답으로 hard negative 반복 채굴 | 비슷한 상품 구분력 | **cross-encoder에만 시험, 미채택 (11-08)**: BM25F 상위 10 오답 비중 10%→50%, U50 대비 −1.65%p. bi-encoder에는 미시험 |
| B6 | 4 | 리뷰 5개 개별 인코딩 후 점수 집계 (max/mean), 상품 256토큰 | 긴 리뷰·상품 잘림 완화 | **일부 완료**: cross-encoder 256+256토큰 채택(128 대비 +1.575%p). 리뷰 2번째 창 점수 추가는 +0.35%p로 미채택. 리뷰 개별 인코딩과 bi-encoder 256토큰은 미시험 |
| B9 | 4 | 카탈로그+train·test 리뷰 MLM 계속 사전학습 후 fine-tuning | 리뷰·상품 어휘에 표현 적응 | **미시험**: 다음 방향 후보 4. 제공 데이터만 사용. 원논문 근거는 `data-paper-adapt`로 확인 |
| B4 | 5 | 상위 50~100 후보 cross-encoder 재정렬 | Recall@10 직접 개선 | **완료, 채택**: AWS 1 epoch·상위 50으로 66.625%(S6), Kaggle 2 epoch·256토큰·상위 100으로 69.225%(C4). [AWS 준비](../AWS_CROSS_ENCODER_20261105.md), [Kaggle 기록](../KAGGLE_CROSS_ENCODER_20261106.md) |
| B1 | 5 | BM25 + dense RRF 융합 (가중치 0.25/0.5/0.75) | 어휘 일치와 의미 일치 보완 | **완료**: AWS BM25F+LTR 54.925%. 재정렬 점수와의 결합은 S5-dense(RRF 61.3%, z점수 62.125%) |
| B5 | 5 | category_path 보조 분류 → 카테고리 점수 결합 | 다른 카테고리 오답 제거 | **S5-v2에서 완료**: 리뷰·상품 TF-IDF 선형 분류기 OOF, 재정렬 +1.675%p 단독 기여 |
| B10 | 5 | 수업 희소·dense static 표현(TF-IDF cosine, LSA, LSA projection) 특징 | 정확 일치 밖 의미 근거 | **S5-v2에서 완료**: +2.6%p 단독 기여. 전체 카탈로그 검색 R@10 23.9 / 17.15 / 22.6% |
| B11 | 3·5 | S1 top-200 ∪ projection top-k 후보 합집합 | 재정렬 상한 87.7% → 93.0% | **S5-v3에서 시험, 보류**: R@100 +2.6%p, R@10 변화 없음(+0.025%p). BERT 후보 합집합은 11-07에 cross-encoder 채점과 함께 시험해 **U50으로 채택**(+1.375%p). 100개와 이웃 25개 추가는 미채택 |
| B8 | 6 | 테스트 리뷰 활용 self-training / pseudo-label | 원문에서 허용 | **미시험**: 다음 방향 후보 5. DEV를 무라벨로 취급한 사전 시험, 오염률 기록 |
| B12 | 5 | 최종 LambdaMART에 특징 추가 (다른 CE 점수, 출처별 CE 간격, 필드 근거, 문자 n-gram, 이웃 점수 등) | 순위 실패 감소 | **11-07–08에 시험, 모두 미채택**: C4·U50 대비 −0.4 ~ +0.425%p, 하한이 모두 0 이하. 11-10의 두 seed 평균 CE 교체도 C4 대비 +0.225%p [−0.35, 0.8]로 미채택 |

## C. 보류 후보

| ID | 아이디어 | 상태 |
|---|---|---|
| X1 | test 후보에서 train 정답 상품 20,000개 제외 (50,000 → 30,000) | **미사용 유지, 11-17 답변 확인.** 선택은 학생에게 맡겼지만 train 상품도 test 정답 가능. 비중첩 가정을 쓰지 않고 전체 카탈로그 유지. 겹침을 알아내려는 LB 비교 제출 없음. [정책 점검](07_policy_compliance.md) |

## 기록 원칙

- 각 실험: 설정 파일, 코드 지문, 시드, 실행 시간, 로컬 Recall@1/5/10·MRR@10, Kaggle 점수(제출 시)
- DEV에서 고른 융합 가중치를 독립 확인처럼 쓰지 않는다.
- Kaggle public LB는 최종 후보 2~3개의 확인에만 쓰고 튜닝 대상으로 쓰지 않는다. 필수 3방법의 LB 점수는 별도로 기록한다.
- 최종 제출용 train+DEV 20,000건 재학습은 DEV에서 고정한 설정을 그대로 쓰는 별도 설정으로 기록한다. 이 재학습의 DEV 점수는 존재하지 않는다.
- 모델을 추가하면 모델카드·학습 데이터에서 Amazon 상품 데이터 fine-tuning 여부를 확인하고 기록한다. 공개 풀이(Kaggle·GitHub)는 방법만 참고하고 가중치는 쓰지 않는다(`data-source-adapt`).
- 실패한 시도도 보고서 ablation 재료이므로 남긴다.
- 깊이만 늘린 효과를 주장하려면 같은 분할·입력·노출 수/optimizer step을 맞춘 비교와 비용을 함께 남긴다. 인톤의 깊은 모델 관측을 이 과제의 개선 증거로 쓰지 않는다.
- 8,192 padded-token/최대 128행은 초기 배치 설정이다. 실제 GPU 처리량을 재서 조정한다. OOM으로 microbatch가 줄면 대조 손실의 in-batch negative 범위가 바뀔 수 있으므로 유효 배치 크기만 같다고 동등한 실험으로 보지 않는다.
