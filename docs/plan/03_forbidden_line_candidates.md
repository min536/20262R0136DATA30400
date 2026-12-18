# 금지 주제어가 걸린 줄 위치 (2026-12-11, 줄 번호만)

> Claude가 주제어 검색으로 **줄 번호만** 뽑았다. 줄 내용은 출력하거나 읽지 않았다.
>
> - **이 목록은 후보다.** 금지 내용인지는 사용자가 줄을 직접 보고 판단한다.
> - **한계:** 주제어 없이 숫자만 적힌 줄은 잡히지 않는다. 걸린 줄의 앞뒤 문단도 확인이 필요하다.
> - 금지 규칙을 설명만 하는 줄(문서 맨 위 안내문, `CLAUDE.md`, `AGENTS.md`)도 함께 잡힌다.
> - 대상은 Git이 추적하거나 추적 후보로 보는 `.md .json .py .sh .txt` 파일이다. `runs/`는 따로 셌다.

## 1. "AI 사용 금지" 안내문이 붙은 문서

사용자가 직접 표시한 문서라서 가장 믿을 수 있는 신호다.

- `experiments/results_log.md`
- `submissions/README.md`

## 2. 명확한 주제어

주제어: `FP-9`, `FP-11`, `FP-12`, `탐침`, `S 가산점`, `가산점 실험`

| 파일 | 줄 수 | 줄 번호 |
|---|---:|---|
| `AGENTS.md` | 1 | 13 |
| `CLAUDE.md` | 1 | 13 |

## 3. 넓은 후보

주제어: `probe`(대소문자 무시), `12-01`, `1201`, `가산`, `S-bonus`. `probe`가 들어간 스크립트 이름과 `20261201` 날짜가 든 파일 이름 때문에 무관한 줄이 많이 섞인다. 2번에 이미 나온 줄은 뺐다.

| 파일 | 줄 수 | 줄 번호 |
|---|---:|---|
| `AGENTS.md` | 1 | 12 |
| `CLAUDE.md` | 1 | 12 |
| `configs/aws_biencoder_p3c.json` | 1 | 34 |
| `configs/aws_ce_p3a_roberta_large.json` | 1 | 53 |
| `configs/aws_ce_p3b_deberta_4k.json` | 6 | 4, 22, 61, 64–65, 68 |
| `configs/aws_ce_p3b_deberta_v3_large.json` | 1 | 56 |
| `configs/aws_ce_p3b_smoke_resume.json` | 1 | 56 |
| `experiments/evidence/bert_large_seed7_20261125.json` | 6 | 461, 734, 874–875, 898–899 |
| `experiments/evidence/stage5_rerank_v2_20261105.json` | 1 | 935 |
| `experiments/evidence/u50_score_upgrade_20261108.json` | 1 | 222 |
| `experiments/results_log.md` | 10 | 22, 80–82, 85, 472, 474, 477, 479, 481 |
| `experiments/u50_new_evidence.json` | 2 | 11, 14 |
| `operations/build_base23_inner5_csv.py` | 1 | 26 |
| `operations/build_p3_final_submission.py` | 2 | 32, 44 |
| `operations/build_p3a_submission.py` | 2 | 22, 34 |
| `operations/build_p3b_test_topk.py` | 5 | 26, 56, 77, 99–100 |
| `operations/eval_api_enrichment_gate.py` | 1 | 65 |
| `operations/eval_p3_gate.py` | 3 | 13–14, 30 |
| `operations/eval_p3b_2k_h2.py` | 1 | 55 |
| `operations/eval_p4_dev_gate.py` | 1 | 45 |
| `operations/eval_p4_electra_dev_gate.py` | 1 | 44 |
| `operations/eval_p4_ranker_precheck.py` | 1 | 42 |
| `operations/eval_p4_w2_r4_controls.py` | 1 | 36 |
| `operations/eval_p4a_electra_r4.py` | 9 | 4, 71, 83, 104, 108, 110, 112, 141, 276 |
| `operations/hubness_rerank_probe.py` | 4 | 1, 3, 15–16 |
| `operations/kaggle_large_test_session.py` | 9 | 101–106, 111, 114, 215 |
| `operations/kaggle_p3a_extra50_session.py` | 15 | 3, 5, 100, 105–108, 111, 114–115, 123–126, 180 |
| `operations/kaggle_p3a_test_session.py` | 39 | 4, 100–107, 109–115, 119–123, 125, 134, 137–139, 142–143, 146–149, 157–158, 160, 162–164, 202 |
| `operations/kaggle_p4_dev_gate_session.py` | 29 | 4, 109–111, 113–118, 123–128, 136, 139, 142–143, 146–147, 149–150, 155–156, 158, 160, 191 |
| `operations/kaggle_p4_w2_test_session.py` | 31 | 8, 111–112, 118–126, 131–136, 144, 147, 150–151, 154–155, 157–158, 163–164, 166, 168, 218 |
| `operations/kaggle_p4a_electra_test_session.py` | 35 | 9–10, 14, 143–149, 154–159, 167, 170, 173–174, 178–179, 184–188, 198–199, 210, 213, 254, 270, 310–311 |
| `operations/known_review/README.md` | 1 | 21 |
| `operations/known_review/c40_overlap_diag.py` | 1 | 38 |
| `operations/known_review/c49_known_logit.py` | 1 | 32 |
| `operations/known_review/c50_checks_and_candidates.py` | 1 | 18 |
| `operations/known_review/c52_no_prior_9col_csv.py` | 2 | 6, 40 |
| `operations/known_review/time_gap.py` | 1 | 64 |
| `operations/large_seed7_test.py` | 2 | 67, 117 |
| `operations/launch_kaggle_p3a_test.py` | 9 | 7–9, 45, 66–68, 79, 87 |
| `operations/launch_kaggle_p4_dev_gate.py` | 8 | 3, 40–41, 144–148 |
| `operations/launch_p3b_test_topk.py` | 30 | 1, 3, 5–6, 45–46, 53, 56, 87–88, 104–105, 119–121, 128, 138–139, 144, 159, 166, 169, 190–195, 229, 237 |
| `operations/noapi_aug_probe.py` | 10 | 10, 24–29, 46, 151, 341 |
| `operations/p3c_extra_recall_diag.py` | 4 | 26–29 |
| `operations/prepare_p4_w2_test_method_b.py` | 44 | 45, 162–164, 198, 200, 209, 213–214, 221, 228–229, 231–234, 237–238, 241–242, 248, 254–256, 333–334, 361, 363–365, 481–485, 529, 533, 536–537, 539, 546–549 |
| `operations/prepare_p4a_electra_kaggle_test.py` | 9 | 8, 116–118, 127, 170–173 |
| `operations/retro_dev_only.py` | 2 | 19, 21 |
| `operations/stack_ceiling_probe.py` | 10 | 5, 18–20, 38, 99, 248, 253, 271, 414 |
| `operations/train_test_overlap_probe.py` | 19 | 6, 10–12, 19, 71–73, 75–76, 143, 147–150, 166, 179, 234, 253 |
| `operations/u50_new_evidence.py` | 4 | 150, 154–155, 168 |
| `scripts/launch_aws_p3b_4k_remote.sh` | 2 | 9, 86 |
| `scripts/prepare_p3b_2k_inputs.py` | 3 | 27, 92–93 |
| `scripts/prepare_p3b_4k_inputs.py` | 31 | 8, 10, 40, 49–50, 131, 133–137, 139, 141, 144–149, 151, 173–174, 184, 189, 192, 194–195, 200, 212–213, 226 |
| `scripts/run_aws_p3_ce.sh` | 3 | 6, 8, 10 |
| `scripts/run_aws_p3c_biencoder.sh` | 2 | 5, 27 |
| `tests/test_p3b_4k_continue.py` | 3 | 1, 75–76 |

## 4. runs/ 아래 (명확한 주제어가 걸린 파일만, 줄 수)

`runs/`는 gitignore 대상이라 GitHub에는 올라가지 않는다.

| 파일 | 명확한 주제어 줄 수 | 넓은 후보 줄 수 |
|---|---:|---:|
| `runs/final_no_prior_9col_20261208_RLz2v5/RESULTS.md` | 1 | 1 |
| `runs/final_no_prior_9col_20261208_RLz2v5/protocol.md` | 2 | 3 |
| `runs/known_pull_dev_20261208_f5l4pl/protocol.md` | 1 | 1 |

## 5. 산출물 경로 후보 (2026-12-12, 이름과 날짜만)

> Claude가 폴더·파일의 **이름, 수정 날짜, 어느 스크립트가 그 경로를 가리키는지**만 보고 뽑았다. 폴더 안 파일의 내용과 결과 수치는 열지 않았다. 스크립트는 본문을 읽지 않고 문자열 개수만 셌다(test 관련 낱말, 제출 CSV 관련 낱말, Kaggle 제출 명령, 리더보드 관련 낱말).
>
> - **이 목록은 후보다.** 금지 실험의 산출물인지는 사용자가 정한다. "판정" 칸은 비어 있다.
> - 판정이 적히기 전에는 5.1의 경로가 금지 대상인지 알 수 없다. 출처가 불명확한 자료는 `CLAUDE.md` 작업 전 점검 3번에 따라 보류 대상이다.
> - **한계:** 이름이나 날짜에 신호가 없는 파생 폴더(예: 5.3의 스크립트 출력을 입력으로 받은 실행)는 잡히지 않는다. ZIP 안은 보지 않았다. `runs/` 203개 폴더 가운데 이름에 `1201`, `probe`, `prior`가 들어가거나 수정 날짜가 12-01인 것만 대상이다.

### 5.1 12-01에 만든 실험 폴더와 그 스크립트

최종 후보(`287ba879`)의 스크립트가 직접 읽지 않는 경로다.

| 경로 | 신호 | 내용을 열지 않고 본 사실 | 판정 |
|---|---|---|---|
| `runs/stack_ceiling_20261201/` | 이름, 수정 날짜 12-01 | 항목 3개(`cache/`, `fit.json`, `summary.json`). `operations/known_review/c40_overlap_diag.py`와 `c49_known_logit.py`가 이 경로를 가리킨다. 최종 후보 스크립트 `c52_no_prior_9col_csv.py`는 머리말에 이 폴더를 입력으로 쓰지 않는다고 적었다 | |
| `operations/stack_ceiling_probe.py` | 이름 | Git 추적. 위 폴더를 가리킨다. test 낱말 26, 제출 CSV 낱말 2, 제출 명령 0, 리더보드 낱말 0 | |
| `runs/noapi_aug_probe_20261201/` | 이름, 수정 날짜 12-01 | 항목 9개. `operations/noapi_aug_probe.py`만 가리킨다 | |
| `operations/noapi_aug_probe.py` | 이름 | Git 추적. test 낱말 10, 제출 CSV 낱말 1, 제출 명령 0, 리더보드 낱말 0 | |
| `runs/eval_p3_gate_baseline_check_20261201/` | 이름, 수정 날짜 12-01 | 항목 1개. 가리키는 스크립트가 없다 | |
| `submissions/candidates_20261201/` | 이름 | 비어 있다(수정 날짜 12-07) | |

### 5.2 이름에 12-01이 들어가고 최종 후보의 특징을 만든 단계가 가리키는 경로

판정이 "금지"로 나오면 최종 후보에 영향이 있는 경로다.

**2026-12-18 사용자 판정:** 아래 다섯 줄은 정상 학습 결과다. 12-01의 GPU 트랙 학습(RoBERTa-large, DeBERTa-v3-large, RoBERTa-base bi-encoder)은 같은 날의 금지된 실험과 별개로 진행됐다. Claude가 본 준비물 명세와 학습 설정에도 입력이 U50 후보 150개, BM25F 오답 풀, train16 정답, 토큰 캐시로 적혀 있다. 5.1절과 5.3절의 판정 칸은 그대로 비어 있다.

| 경로 | 신호 | 내용을 열지 않고 본 사실 | 판정 |
|---|---|---|---|
| `runs/aws_p3a_roberta_20261201_retrieved/` | 이름(수정 날짜 12-02) | RoBERTa-large cross-encoder의 AWS 학습 결과를 회수한 폴더다. `operations/build_p3_final_submission.py`가 DEV 점수를 여기서 읽는다. `scripts/run_aws_p3_ce.sh` 등 5개 파일이 가리킨다. 23특징 중 RoBERTa-large 3개의 출처이고 가중치 위치다([04](04_pipeline.md) 3.2, 3.3) | 정상 학습 결과. 12-01의 GPU 학습은 탐침·S 실험과 별개로 진행됐다(사용자 확인, 2026-12-18) |
| `runs/aws_p3c_biencoder_20261202_retrieved/` 안쪽의 `…/runs/aws_p3c_biencoder_20261201/` | 안쪽 실행 ID | RoBERTa-base bi-encoder의 AWS 학습 실행 ID다. `operations/p3c_extra_recall_diag.py`가 가중치와 DEV 코사인을 여기서 읽어 `runs/p3c_extra_diag_20261202/`를 만든다. 최종 후보가 그 폴더의 추가 후보 50개를 읽는다 | 정상 학습 결과. 12-01의 GPU 학습은 탐침·S 실험과 별개로 진행됐다(사용자 확인, 2026-12-18) |
| `prepared/ce_deberta_20261201_d150/`, `prepared/tokens_deberta_v3_large_20261201/` | 이름 | DeBERTa 입력 준비물. `operations/build_p3b_test_topk.py` 등 5개 스크립트가 가리킨다 | 정상 학습 결과. 12-01의 GPU 학습은 탐침·S 실험과 별개로 진행됐다(사용자 확인, 2026-12-18) |
| `prepared/ce_roberta_20261201_d150/`, `prepared/tokens_roberta_large_20261201/` | 이름 | RoBERTa 입력 준비물. `operations/p3c_extra_recall_diag.py`, `operations/retro_dev_only.py`가 가리킨다 | 정상 학습 결과. 12-01의 GPU 학습은 탐침·S 실험과 별개로 진행됐다(사용자 확인, 2026-12-18) |
| `prepared/deploy_aws_p3a_roberta_20261201.zip`, `deploy_aws_p3b_deberta_20261201.zip`, `deploy_aws_p3c_overlay_20261201.zip`과 `.receipt.json` 2개 | 이름 | AWS 전송 묶음과 영수증. 안은 보지 않았다 | 정상 학습 결과. 12-01의 GPU 학습은 탐침·S 실험과 별개로 진행됐다(사용자 확인, 2026-12-18) |

### 5.3 이름에 `probe`나 `prior`가 들어가고 날짜는 12-01이 아닌 경로

| 경로 | 신호 | 내용을 열지 않고 본 사실 | 판정 |
|---|---|---|---|
| `operations/hubness_rerank_probe.py` | 이름 | Git 추적. CSLS 구현이며 최종 후보가 `Bank`를 가져다 쓴다. 제출 명령 0, 리더보드 낱말 0 | |
| `runs/kaggle_p3b_probe_20261203_retrieved/`, `dist/kaggle_p3b_probe_20261203/` | 이름 | `operations/prepare_p4_w2_test_method_b.py`가 가리킨다 | |
| `runs/kaggle_p4a_electra_probe_20261205/` | 이름 | `operations/eval_p4a_electra_r4.py`가 가리킨다(ELECTRA는 미채택) | |
| `runs/sub_known_prior_csls_20261207/` | 이름 | [02](02_state.md)의 "제출 최고"(보정 계열, TA 확답 전 최종 후보에서 제외). 최종 후보 스크립트는 이 CSV를 예측끼리 비교하는 데만 읽는다(295행 이하, 정답 정보 없음) | |
| `operations/known_review/c40_overlap_diag.py`, `c49_known_logit.py`, `c50_checks_and_candidates.py`, `c51_prior_mechanism.py` | 이름, 참조 | Git 추적. 이전 B 후보(보정 계열)의 재현용이다(`operations/known_review/README.md`). c40과 c49는 `runs/stack_ceiling_20261201`을 가리키고 c50은 c49를 불러온다 | |
| `operations/train_test_overlap_probe.py` | 이름 | 미추적. 머리말에 따르면 test 정답 중 train 상품의 비율을 리뷰 유사도로 로컬에서 추정한다. 제출 명령 0, 리더보드 낱말 0. 결과는 읽지 않았다 | |
