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
