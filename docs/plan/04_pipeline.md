# 04. 최종 후보의 파이프라인과 재현 상태

> 2026-12-11 Claude가 코드와 실행 폴더의 기록을 읽고 썼다. 사용자 검토 전이다.
>
> 작성 근거: `operations/known_review/c52_no_prior_9col_csv.py`, `operations/build_base23_inner5_csv.py`, `operations/eval_p4_ranker_precheck.py`, `operations/build_p3_final_submission.py`, `configs/`의 모델 설정, `runs/final_no_prior_9col_20261208_RLz2v5/`와 `runs/sub_base23_inner5_20261206/`의 요약 파일, [PROTOCOL.md](../PROTOCOL.md). 금지 주제어가 걸린 줄은 가리고 읽었다. `experiments/results_log.md`와 `submissions/README.md`는 읽지 않았다.

대상은 [02](02_state.md) 1번 표의 최종 후보(`287ba879`)다. 11-08까지의 단계(BM25, BM25F, 첫 LambdaMART, U50)는 [PROTOCOL.md](../PROTOCOL.md)와 루트 `README.md`에 영어로 적혀 있어 여기서는 요약만 한다.

## 0. 12-18에 제출한 최고 점수 파일(`1aef91f4`, Public 0.87994)

> 2026-12-18 Claude가 추가했다. 아래 1절부터는 12-08의 9열 후보(`287ba879`, 미제출) 기준으로 쓴 내용이고, 후보 200개와 랭커 특징의 설명은 지금도 맞다. 제출 파일은 1.3절(아는 리뷰 9열)과 1.4절(CSLS 고정 설정) 대신 아래 마지막 단계를 쓴다.

```
카탈로그 50,000개
  → 후보 200개                      (1.1절과 같음)
  → 랭커 C(23특징) + 랭커 E(26특징)  등가중 평균
  → 이웃 리뷰 근거를 더한 조건부 로짓
  → CSLS(k=20, 0.2) + 경쟁 감점(beta 1.5, 2.5)
  → 학습 리뷰가 있는 후보끼리 자리 고정 재정렬
  → 상위 10개
```

| 단계 | 내용 | 코드 |
|---|---|---|
| 랭커 C | 1.2절의 23특징에서 DeBERTa 첫 창 점수를 추가 50개 후보에도 채운 것. inner5, seed 42 | `operations/build_ranker_c_p3bx50.py` |
| 랭커 E | 23특징에 ELECTRA-large cross-encoder 세 열(상위 50개 채점)을 더한 12-06의 26특징 랭커 | `operations/eval_p4a_electra_r4.py` |
| 이웃 리뷰 근거 | 후보마다 문구(제목+특징)가 닮은 다른 학습 상품 3·8·24개의 리뷰를 질의 리뷰와 비교한다. 글 TF-IDF 유사도, 작성 시각 통계 세 가지, 별점 차, 글×시각. 후보 자신과 같은 해시 묶음의 상품은 이웃에서 뺀다. DEV는 train16을, test는 train_gold 20,000개를 이웃 풀로 쓴다 | `operations/ceiling/neighbors.py`, `time_bank.py` |
| 조건부 로짓 | 랭커 평균 점수와 이웃 특징 18개. L2 0.1. DEV 정답으로 학습하고 DEV 평가는 폴드별로 한다 | `operations/ceiling/families.py` |
| 후처리 | CSLS의 참조는 이웃 근거를 더하기 전 점수. 경쟁 감점은 다른 질의가 같은 상품을 높게 볼수록 낮춘다. 정답을 쓰지 않는다 | `operations/ceiling/scoring.py`, `final_grid.py` |
| 자리 고정 | 학습 리뷰가 있는 후보가 차지한 자리의 집합은 그대로 두고, 그 후보끼리만 자기 리뷰 근거(글 0.1, 날짜 0.75, 별점 0.1)로 다시 줄을 세운다 | `operations/ceiling/slot_data.py`, `slots.py` |

**재현:** `bash scripts/reproduce_final.sh runs/<새 폴더>`. 랭커 C를 보관된 모델 점수에서 다시 학습하고(약 3분) 마지막 단계를 계산해(약 7분) CSV를 쓴다. DEV 적중(기준 3,240, 최종 3,333)과 CSV의 SHA-256을 기록값과 대조하고 다르면 멈춘다. 필요한 보관 파일 목록과 크기는 루트 `README.md`의 "Best submission and how to rebuild it" 절에 있다. 12-18에 `operations/ceiling/reproduce_final.py`만으로(보관된 랭커 점수에서) 다시 만들어 제출 파일과 같은 SHA-256을 확인했다(`runs/reproduce_final_20261218_Rz8dQm`). 랭커 C의 재학습부터 두 단계를 이어 돌린 실행도 같은 SHA-256이 나왔고, 다시 학습한 랭커 C의 점수는 보관본과 배열 단위로 같았다(`runs/reproduce_final_full_20261218_Vb3nHt`, 14:39부터 14:51).

**설정을 고른 과정과 한계**는 [14](14_ceiling_20261218.md)에 있다. 같은 DEV에서 2,972개 설정을 순증 구간 상단으로 골랐다.

## 1. 구성

질의 하나(리뷰 5개)는 아래 순서로 처리된다.

```
카탈로그 50,000개
  → 후보 200개   (어휘 검색 + 랭커 + BERT bi-encoder → 150개, RoBERTa bi-encoder → +50개)
  → 23특징 LambdaMART 점수 (base23)
  → 아는 리뷰 9열 조건부 로짓
  → CSLS 허브 벌점
  → 상위 10개
```

### 1.1 후보 200개

| 순서 | 하는 일 | 설정·코드 | 보관 위치 |
|---|---|---|---|
| 분할 | train_gold 20,000개를 상품 단위로 train16(16,000) / DEV(4,000)로 나눈다. seed 42 | `reviewmatch.cli` | `runs/bm25_baseline_20261028/split.json` |
| Stage 1 | BM25F로 질의마다 상위 200개 | `configs/stage1_lexical_v3.json` | `runs/stage1_lexical_v3_20261104/` |
| Stage 5 | LambdaMART(어휘 20특징 + 카테고리·TF-IDF·LSA 신호)와 BERT-base bi-encoder 코사인을 z점수로 합친다(가중치 0.5). 상위 100개를 남긴다 | `configs/stage5_rerank_v2.json`, `configs/stage5_dense_fusion.json` | `runs/stage5_rerank_v2_20261105/`, `runs/stage5_dense_fusion_20261105/` |
| U50 | 위 100개에 BERT-base bi-encoder 전체 카탈로그 순위에서 겹치지 않는 50개를 더한다. 150개 | `configs/stage6_kaggle_ce_union.json` | `runs/stage6_kaggle_ce_union_20261107/` |
| 추가 50 | RoBERTa-base bi-encoder(12층 전부 학습) 전체 카탈로그 순위에서 겹치지 않는 50개를 더한다. 200개 | `configs/aws_biencoder_p3c.json` | `runs/p3c_extra_diag_20261202/`의 `dev_extra50_rows.npy`, `test_extra50_rows.npy` |

DEV와 test는 같은 함수(`build_p3_final_submission.build_base8_200`)로 후보를 만든다. 정답은 후보 규칙에 쓰이지 않는다. 카탈로그 50,000개가 모두 후보 대상이다.

### 1.2 base23 랭커

후보 200개마다 특징 23개를 만들고 LightGBM LambdaMART로 점수를 낸다.

| 특징 | 개수 | 모델 | 점수를 매긴 범위 |
|---|---:|---|---|
| U50 스택: cross-encoder 점수·순위·1위와의 차, 첫 랭커 점수·순위, bi-encoder 코사인·순위, Stage 5 순위 | 8 | BERT-base cross-encoder(256+256 토큰, 2 epoch)와 Stage 5 산출물 | 150개. 추가 50개의 cross-encoder 열은 비어 있다 |
| BERT-large cross-encoder (seed 7) | 3 | `google-bert/bert-large-uncased` | 150개 |
| RoBERTa-large cross-encoder (P3-A) | 3 | `FacebookAI/roberta-large` | 200개 |
| DeBERTa-v3-large cross-encoder (P3-B) | 3 | `microsoft/deberta-v3-large` | 150개 중 상위 100개. DEV도 같은 규칙으로 가린다 |
| RoBERTa-base bi-encoder 코사인 (P3-C) | 3 | `FacebookAI/roberta-base` | 200개 |
| DeBERTa-v3-large, 리뷰 2번째 창 | 3 | 위 DeBERTa 모델. 첫 256토큰에 들어가지 못한 리뷰 부분을 읽는다 | 상위 30개 |

- 묶음마다 점수, 질의 안 순위, 1위와의 차 세 열이다. 점수가 없는 칸은 NaN으로 둔다.
- cross-encoder는 모두 train16 질의로 학습했다. 오답은 Stage 1 BM25F 상위 100개에서 정답을 뺀 것에서 뽑는다. 손실은 질의별 softmax 교차 엔트로피다(정답 1개 + 오답 7개, P3 계열 기준).
- cross-encoder와 bi-encoder는 train16을 학습에 썼기 때문에 그 질의에 대한 표본 밖 점수가 없다. 그래서 랭커는 DEV 4,000개를 5폴드로 나눠 4폴드로 학습하고 나머지 1폴드에 적용한다. 폴드는 `runs/u50_eval_validation_20261110/baseline/u50_dev.npz`의 `fold_of`다.
- inner5: 바깥 폴드마다 학습 쪽을 다시 5등분해 조기 종료용으로 번갈아 빼고 5개 모델을 평균한다. test 점수는 25개 모델의 평균이다.
- 산출물: `runs/eval_p4_ranker_precheck_20261205/base23_inner5_seed42.npz` (SHA-256 `39f7311d…`). 만드는 코드는 `operations/eval_p4_ranker_precheck.py`다.
- DEV 적중: CSLS 전 3,179. CSLS 후 3,216(폴드별로 CSLS 설정을 고른 nested 값). 이 랭커에 CSLS만 붙인 CSV가 [02](02_state.md)의 대체 후보(ref 59428530)다.

### 1.3 아는 리뷰 9열

train_gold에 리뷰가 있는 상품("아는 상품")이 후보에 있으면, 질의 리뷰와 그 상품의 리뷰를 직접 비교한 증거를 더한다. 코드는 `operations/known_review/c52_no_prior_9col_csv.py`다.

| 열 | 내용 |
|---|---|
| base | base23 점수(표준편차로 나눈 값) |
| known | 후보가 아는 상품인지 |
| z_text | 질의 리뷰와 상품 리뷰의 TF-IDF 내적 |
| z_time | 리뷰 작성 연도 중앙값의 차 |
| z_rating | 평균 별점의 차 |
| top1_text, top1_time | 아는 후보 중 해당 증거가 1위인지 |
| z_text × z_time | 두 증거의 곱 |
| z_nearest_time | 질의 리뷰마다 가장 가까운 상품 리뷰까지의 시간 거리, 그 중앙값 |

- 증거 열은 질의의 아는 후보 안에서 z표준화한다. 아는 후보가 아니면 0이다.
- 리뷰 TF-IDF는 1–2gram, sublinear, min_df 2, max_df 0.5, 영어 불용어다. 어휘와 IDF는 train_gold 20,000개 리뷰로만 학습한다. test 리뷰는 변환만 한다.
- 가중치는 조건부 로짓(L-BFGS-B, base를 뺀 열에 L2)으로 학습한다. 학습 자료는 정답이 후보 안에 있는 DEV 질의다.
- **DEV 모의 조건(S1):** DEV 질의의 리뷰 5개를 3개(질의 쪽)와 2개(아는 쪽)로 나눈다. DEV 정답 상품의 절반(균등난수 < 0.50)에만 아는 쪽 2개를 붙인다. train16 상품은 리뷰 2개씩을 아는 쪽에 둔다. 난수는 `default_rng(42)`다.
- **test:** 아는 문서는 train_gold 20,000개 상품의 리뷰 5개, 질의는 test 리뷰 5개다. test 전용 추가 보정은 0이다.
- DEV 적중(모의, 5폴드 nested): CSLS 전 3,352, 후 3,378.
- 전체 DEV로 학습한 가중치: base 2.041, known −1.136, z_text 0.219, z_time 0.452, z_rating 0.176, top1_text 0.041, top1_time 0.050, z_text×z_time 0.032, z_nearest_time 0.884.

### 1.4 CSLS

같은 상품이 여러 질의에서 높은 점수를 받으면 그 상품의 점수를 낮춘다. 구현은 `operations/hubness_rerank_probe.py`의 `Bank`다.

- 최종 후보의 설정은 k=10, 0.35, median으로 고정이다. test에서는 test 질의 19,858개의 점수 행렬로 계산한다. 정답은 쓰지 않는다.
- base23 제출(ref 59428530)은 31개 격자(k 1·3·10, 강도 5단계, 채움 2종, 미적용)에서 DEV 전체로 고른 k=10, 0.5, median을 썼다.
- CSLS에 대한 개별 승인 답변은 없다. 배포 PDF 2쪽·5쪽을 근거로 한 프로젝트 판단이다(`operations/known_review/README.md`).

## 2. 평가 규칙 (11-08 이후에 더해진 것)

11-08까지의 규칙은 [PROTOCOL.md](../PROTOCOL.md)에 있다. 그 뒤에 더해진 것만 적는다.

- 비교는 모두 같은 DEV 4,000개, 같은 5폴드에서 질의 단위 적중으로 한다. DEV는 여러 번 쓴 선택용 자료다.
- CSLS를 쓰는 비교는 CSLS 전과 후를 따로 본다. 12-08부터의 채택 관문은 [02](02_state.md) 2번 표에 있다.
- 12-07 이후 수치에 붙는 "모의"는 1.3의 S1 조건이다. 12-07 이전 DEV 수치와 직접 비교할 수 없다.
- CSLS의 nested 평가는 두 가지로 냈다. 은행을 DEV 폴드 + test 점수로 만든 값(primary)과 DEV만으로 만든 값이다. base23은 primary nested 3,216, DEV만 nested 3,200이다.

## 3. 재현 상태

### 3.1 보관된 산출물에서 CPU로 다시 만들기

GPU 없이 프로젝트 루트에서 실행한다. 환경은 `.venv-rerank`(NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.9.1, LightGBM 4.6.0)다.

```sh
# 대체 후보: base23 + CSLS
.venv-rerank/bin/python operations/build_base23_inner5_csv.py --output runs/<새 폴더>

# 최종 후보: base23 + 아는 리뷰 9열 + CSLS
mkdir runs/<새 폴더>
.venv-rerank/bin/python operations/known_review/c52_no_prior_9col_csv.py --out runs/<새 폴더>
```

두 스크립트는 제출하지 않는다. 실행 중 입력 SHA-256, DEV 적중 수, CSV 형식을 고정값과 대조하고 다르면 멈춘다.

- 12-08 기록: 최종 후보 CSV의 SHA-256은 `287ba87989f842ed49431d2fdd8ff65b9abe4290ca1132413d44dc66bdb1a47e`다.
- 12-11 재실행: 최종 후보 명령을 새 폴더 `runs/replay_final_check_20261211_l9342l/`에 돌렸다. 61초가 걸렸고, 나온 CSV는 12-08 파일과 바이트 단위로 같다(`cmp` 일치, SHA-256 `287ba879…`). DEV 점검값도 같다(base23 3,179 / 3,217, 9열 nested 3,352 / 3,378). 대체 후보 명령은 이번에 돌리지 않았다. 12-06 기록의 소요 시간은 38.5초다.

읽는 입력은 아래와 같다. 모두 `runs/`나 `dist/` 아래라서 Git에 없다.

| 입력 | 크기 |
|---|---:|
| `../project_release`의 배포 파일 4개 | |
| `runs/bm25_baseline_20261028/split.json` | 296K |
| `runs/eval_p4_ranker_precheck_20261205/base23_inner5_seed42.npz` | 158M |
| `runs/u50_eval_validation_20261110/baseline/u50_dev.npz` | 25M |
| `runs/p3c_extra_diag_20261202/dev_extra50_rows.npy`, `test_extra50_rows.npy` | 4.6M |
| `runs/known_review_h4_dev_20261207_Q5VVW4/p50.npz` (질의별 대조용) | 20K |
| U50 후보용: `runs/stage6_kaggle_ce_union_20261107/`, `runs/stage5_dense_fusion_20261105/` | 각 2.2M |
| U50 후보용: `runs/kaggle_ce_s2_20261106_retrieved/`, `runs/kaggle_ce_s4_20261107_retrieved/` (BERT-base cross-encoder 점수) | 각 19M |
| U50 후보용: `prepared/ce_20261106_d100/`, `prepared/ce_20261107_bert_extra100/` | 각 15M |
| U50 후보용: `runs/stage5_rerank_v2s_20261105/`, `runs/stage5_rerank_v2_20261105/`, `prepared/stage2_s1_20261105/catalog_ids.json` | |
| U50 후보용: `runs/aws_core_20261105_retrieved/…/results/bert_top2/` (bi-encoder 임베딩. 폴더 전체는 3.5G이고 체크포인트가 섞여 있다) | 확인 필요 |

U50 후보용 경로는 `configs/stage6_kaggle_ce_union.json`과 `configs/stage5_dense_fusion.json`의 `inputs`에서 옮겼다. 그 실행들이 다시 읽는 하위 입력(Stage 1 후보 등)이 더 있는지는 끝까지 따라가지 않았다. `scripts/replay_u50.sh`가 쓰는 비공개 U50 묶음과 같은 범위인지도 확인하지 않았다. 새 폴더에 풀어 실제로 돌려 보는 점검이 남아 있다.

### 3.2 base23 점수 파일부터 다시 만들기

`operations/eval_p4_ranker_precheck.py`가 특징 23개를 모아 랭커를 학습한다. CPU로 돌지만 아래 점수 파일이 필요하다.

| 특징 | DEV 점수 | test 점수 |
|---|---|---|
| BERT-large seed 7 | `runs/ce_large_ensemble_s7_20261125/add_large_s7.npz` | `runs/kaggle_large_seed7_test_20261125_retrieved/scores/` |
| RoBERTa-large | `build_p3_final_submission.P3A_DEV`, `runs/kaggle_p3a_extra50_20261202_retrieved/` | `runs/kaggle_p3a_roberta_test_20261202_retrieved/`, `runs/kaggle_p3a_extra50_20261202_retrieved/` |
| DeBERTa-v3-large | `runs/aws_p3b_deberta_20261202_retrieved/…/dev/scores.npy` | `runs/p3b_test_k100_20261204/`, `runs/p3b_test_topk_order_20261202/` |
| RoBERTa-base bi-encoder | `runs/p3c_extra_diag_20261202/`의 `catalog_mean.npy`, `dev_mean.npy` | 같은 폴더의 `test_mean.npy` |
| DeBERTa 2번째 창 | `runs/kaggle_p4_dev_gates_20261204_retrieved/`, `dist/kaggle_p4_dev_gates_20261204/dataset/` | `runs/p4_w2_test_merged_20261204/`, `dist/kaggle_p4_w2_test_cols0_15_20261204/dataset/` |
| DeBERTa 상위 100개를 고르는 순서 | `runs/hubness_rerank_20261129/scores.npz` | 같은 파일 |

이 단계는 이번에 다시 돌리지 않았다.

### 3.3 모델 학습부터 다시 하기

GPU가 필요하다. 학습된 가중치는 로컬에 있다.

| 모델 | 학습 장비 | 가중치 위치 | 크기 |
|---|---|---|---:|
| BERT-base bi-encoder (`bert_top2`) | 수업 AWS L4 | `runs/aws_core_20261105_retrieved/…/bert_top2/checkpoint/` | 524M |
| BERT-base cross-encoder (256토큰, 2 epoch) | Kaggle T4 | `runs/reviewwise_ce_dev_20261208_bqpF5i/source_checkpoint/…/ce_e2_q256/checkpoint/` | 1.2G |
| BERT-large cross-encoder seed 7 | Kaggle | `runs/ce_large_seed7_closeout_20261125/checkpoint_backup/…/ce_lg_q256_seed7/checkpoint/` | 3.7G |
| RoBERTa-large cross-encoder | 수업 AWS L4 | `runs/aws_p3a_roberta_20261201_retrieved/…/p3a_roberta_large_q256/checkpoint/weights_only.pt` | 678M |
| DeBERTa-v3-large cross-encoder | 수업 AWS L4 | `runs/aws_p3b_deberta_20261202_retrieved/…/p3b_deberta_v3_large_q256/checkpoint/weights_only.pt` | 830M |
| RoBERTa-base bi-encoder | 수업 AWS L4 | `runs/aws_p3c_biencoder_20261202_retrieved/…/checkpoint/weights_only.pt` | 237M |

- BERT-base cross-encoder의 원래 보관 위치는 확인하지 않았다. 표의 경로는 12-08 실험이 복사해 둔 사본이다.
- 학습 실행 스크립트는 `scripts/run_aws_p3_ce.sh`, `scripts/run_aws_p3c_biencoder.sh`, `scripts/run_aws_cross_encoder.sh`, `scripts/run_aws_queue.sh`와 `operations/`의 Kaggle 세션 스크립트다. 처음부터 끝까지 이어서 도는 하나의 `.sh`는 없다.
- GPU 실행의 결정성은 보장되지 않는다. DeBERTa 설정은 `deterministic: false`다. 다시 학습하면 점수 파일의 바이트가 같지 않을 수 있다.

### 3.4 과제 요구사항에 비춰 비어 있는 것

[01](01_requirements.md)의 GitHub 조항 기준이다. 결정은 사용자가 한다.

- 3.1의 입력과 3.3의 가중치를 조교가 받을 경로가 없다. 가중치와 점수 파일은 리뷰로 학습하거나 계산한 것이다. 공개 범위는 [07](07_policy_compliance.md)의 전송 경계를 따른다.
- 3.1 → 3.2 → 3.3을 한 번에 도는 `.sh`가 없다. 루트 `README.md`의 재현 안내는 U50까지다.
- `operations/`의 스크립트는 입력 경로를 `runs/…` 상대 경로로 고정해 둔다. 새로 clone한 폴더에서는 산출물을 같은 경로에 풀어야 한다.
