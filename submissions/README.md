# Kaggle 제출 기록

CSV 파일 자체는 `.gitignore`(`*.csv`)로 커밋되지 않는다. 여기에는 기록만 남긴다.
파일명 규칙: `학번_final.csv`. Kaggle 팀 이름은 `User_IDs.xlsx`의 User ID.

| 제출 일시 (KST) | 방법 ID | 원본 CSV 경로 | SHA-256 | Public R@10 | 상태 | 비고 |
|---|---|---|---|---:|---|---|
| 2026-11-07 13:52:57 (Kaggle 04:52:57 UTC) | **S6-K U50 union stack (현재 제출 최고)** | `runs/stage6_kaggle_ce_union_20261107/test_predictions.csv` → `submissions/kaggle_20261107/6_s6k_u50/2024320196_final.csv` | `93c5b55db06262f7753716bbff4fa001b1c7b70f688c5d1cdd87895f5f4b1aad` | **0.72273** | Complete (CLI 확인, ref 58079698) | 사용자 요청으로 assistant가 CLI 제출(제출 직전 SHA 재확인). DEV R@10 70.6%(q256 C4 69.225% 대비 +1.375%p [0.75, 2.0]). 이전 0.71155 대비 +0.01118 |
| 2026-11-07 07:44:40 (Kaggle 22:44:40 UTC) | S6-K q256 stack (이전 제출) | `runs/stage6_kaggle_ce_q256_20261107/test_predictions.csv` → `submissions/kaggle_20261107/5_s6k_q256/2024320196_final.csv` | `5bfe421849499298ec500eed9b1e24b5b8b007da622e16e140272a563b0efdf2` | **0.71155** | Complete (CLI 확인, ref 58070955) | 사용자 요청으로 assistant가 CLI 제출. DEV R@10 69.225%. 이전 0.67851 대비 +0.03304 |
| 2026-11-06 약 15:30 (리더보드 '7m' 기준) | S6-CE stack (이전 후보) | `runs/stage6_ce_fusion_20261106/test_predictions.csv` → `submissions/kaggle_20261106/4_final_s6_ce/2024320196_final.csv` | `397b2de3b8a72e35969844fb41fc94f374eeabaacf184e48d8b74fcfe210f9cd` | **0.67851** | 사용자 보고(리더보드) | 팀 `korea-dt-85`, public 3위, 제출 1회. DEV R@10 66.625%보다 +1.2%p. 제출 파일이 4번 폴더라는 점은 제출 횟수 1회에서 추정 |
| | A1 BM25 | `runs/bm25_baseline_20261028/test_predictions.csv` | `5fc9e99a370c05da784c60302e2e2b3e5b5d4d3f77f65be8d790777c4ca6a95c` | | 미제출 | 원래 k1=1.2/b=0.75, 공식 학번 파일명으로 복사 전 |
| | S1 BM25F (Stage 1 확정) | `runs/stage1_lexical_v3_20261104/test_predictions.csv` | `fa4ae798b6513f5c7de80077f8be27f3c54ee39871bf2c3c76d3321e0e092ffd` | | 미제출 | DEV R@10 51.40%. 보고서 BM25 필수 행 후보. 학번 파일명으로 복사 전 |
| | S5-lex BM25F + LambdaMART | `runs/stage5_lexical_rerank_20261105/test_predictions.csv` | `397f0dc80f30460ca92f2217c8806984b597aada8cab8b374da7afaab87dbe94` | | 미제출 | DEV R@10 55.65%. S5-v2 이전 최고. 학번 파일명으로 복사 전 |
| | S5-v2 BM25F + LambdaMART + 카테고리·TF-IDF/LSA 신호 | `runs/stage5_rerank_v2_20261105/test_predictions.csv` | `e98289b5a3b3027ef014186e2d6c6b9334d17bd08c32534d844c4c5b3d800111` | | 미제출 | DEV R@10 59.575%. S5-dense 이전 최고. 학번 파일명으로 복사 전 |
| | S5-v3 U2 (보류) | `runs/stage5_rerank_v3_20261105/test_predictions.csv` | `e4568b745966f385e3568bc3182610491a750d42ee51644caf051f410b4aea6f` | | 미제출 | DEV R@10 59.475%. v2를 넘지 못해 제출 후보 아님. 기록용 |
| | S5-dense S5-v2 + BERT(bert_top2) z점수 결합 | `runs/stage5_dense_fusion_20261105/test_predictions.csv` | `e6902839d559f84576ca4797ba017eabdf7a853b93c58fcb926ccfaadf0f809f` | | 미제출 | DEV R@10 62.125%(5-fold 교차적합). Stage 6 이전 기준. 형식 검사 19,858행 통과 |
| | A2 Dense 고정 BERT mean | `runs/aws_core_20261105_exports/balanced128_mean.csv` | `c65457718e6d006a59488f2d744942348b851a61f46f514197e65876788aa5db` | | 미제출 | DEV R@10 1.95%. AWS 임베딩에서 로컬 `export_predictions`로 생성, 형식 검사 통과 |
| | A2' Dense + projection LR .001 | `runs/aws_core_20261105_exports/projection_lr001.csv` | `cd5296de488ad80e6799a46dd480aa686f40c2cd97656a060678d2945c50b810` | | 미제출 | DEV R@10 20.175% |
| | A3 LTR bert_top2 단독 | `runs/aws_core_20261105_exports/bert_top2.csv` | `3c7c27c503f47e93666a56cf1b216afe5312477d1070133b0a19f804731a5f11` | | 미제출 | DEV R@10 27.575% |
| | A3 + BM25F RRF (BM25F 가중치 .75) | `runs/aws_core_20261105_exports/bert_top2_bm25f0.75.csv` | `ea3d99be262e706fd259c503f5f3d5fcd1e88d0fc4cb16b5f02575142aa20349` | | 미제출 | DEV R@10 54.925% |

상태는 직접 Kaggle에서 확인한 `Complete` 여부만 적는다. 로컬 CSV 생성/검증과 실제 접수는 구분한다. 11월 2일 DEV 최고 19.825% 설정의 최종 test CSV가 준비됐다는 뜻도 아니다.

학번은 최종 제출 때 확인하고, 이전 과제에서 쓴 User ID를 final 프로젝트 배정으로 자동 재사용하지 않는다. Kaggle receipt/제출 시각/파일 SHA/관측된 점수를 함께 기록한다. Public 점수와 최종 private 채점을 구분한다.

11월 7일 로컬 검수에서 U50 및 q256 제출 사본의 19,858행과 원본 SHA를 다시 확인했다. 보고서 비교용 A1 BM25, A2 frozen dense, A3 fine-tuned LTR은 각각 공식 파일명으로 분리 보관했다. [검수 기록](../docs/CLAUDE_REVIEW_20261107.md)

11월 16일 점검: `submissions/kaggle_*/` 아래 CSV 6개가 모두 형식 검사(헤더, test 질의 19,858개의 순서, 행마다 서로 다른 카탈로그 ID 10개)를 통과했고, 각 파일의 SHA-256이 `runs/` 아래 원본과 일치했다. 제출은 하지 않았다. 필수 비교 폴더의 내용은 `1_bm25` = A1 BM25, `2_ltr_v2` = S5-v2(BM25F + LambdaMART), `3_dense_s5` = S5-dense(S5-v2 + BERT 결합)이다. 위 문단이 말하는 A2 frozen dense, A3 fine-tuned 사본은 이 폴더에 없다. 필수 세 방법으로 어느 파일을 낼지는 제출 전에 사용자가 정한다.
