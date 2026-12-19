# 18. 규정 준수와 제출물 점검 · 2026-12-18

> Claude가 2026-12-18 17시대에 점검했다. 사용자 검토 전이다. 마감은 2026-12-19 23:59 KST다.
>
> 기준 문서는 [01](01_requirements.md)(제출물), [07](07_policy_compliance.md)(정책)이다. 근거 파일은 `runs/final_verify_20261218_V4TV2H/`에 있다.
>
> **점검하지 않은 범위:** 프로젝트 밖의 사람 전용 폴더, "AI 사용 금지" 안내문이 붙은 파일 두 개(`experiments/results_log.md`, `submissions/README.md`), `backups/`, 문서 정리 커밋과 그 이전 Git 이력의 본문, LMS와 Kaggle 웹 화면. 이 범위는 사용자가 직접 확인한다.

상태 표기: **완료**(이번에 확인), **필요**(마감 전에 해야 함), **사용자**(사용자만 할 수 있거나 정해야 함), **미정**(규정 해석이 남음).

## 1. Kaggle 예측

| 항목 | 상태 | 근거 |
|---|---|---|
| 파일 이름 `studentID_final.csv` | 완료 | `2024320196_final.csv` |
| 형식(헤더, 19,858행, 행마다 서로 다른 상품 10개) | 완료 | 12-18 14:09 제출 전 점검, 17시대 재현본의 스크립트 내부 대조 |
| 현재 제출본 | 완료 | `logit_all`, SHA-256 `d9fac9e7…`, ref 60071348, Public 0.89132(12-19 01:51). 이전 최고는 `champion_slots` `1aef91f4…`, ref 60043965, 0.87994 |
| 팀 이름 = `User_IDs.xlsx`의 User ID | **사용자** | 학번과 팀 이름을 Kaggle 화면에서 확인한 기록이 없다([02](02_state.md) 3절) |
| 최종 채점에 쓰일 제출의 선택 | **사용자** | 대회 화면에서 최종 제출을 따로 골라야 하는지 AI는 확인하지 않았다. 골라야 한다면 ref 60043965를 고른다 |
| 추가 제출 | 보류 | 사용자 결정(12-18 16:05, 17시). 로컬 후보 6개는 4절에 보존 |

## 2. GitHub 코드

저장소는 `min536/20262R0136DATA30400`, 17:02 조회 기준 PRIVATE, 마지막 푸시는 12-11 17:31 KST다.

| 항목 | 상태 | 근거와 할 일 |
|---|---|---|
| **최고 점수 코드가 GitHub에 있는가** | **필요** | 로컬 `main`이 `origin/main`보다 4커밋 앞서 있다. 최종 단계 코드(`operations/ceiling/`, `scripts/reproduce_final.sh`, `operations/build_ranker_c_p3bx50.py`)가 든 커밋 `9185631`이 아직 원격에 없다. 마감 뒤의 커밋은 무시된다 |
| 커밋되지 않은 변경 | **필요** | 수정: `README.md`, `docs/README.md`, `docs/plan/02_state.md`, `docs/plan/07_policy_compliance.md`, `docs/plan/14_ceiling_20261218.md`, `tests/test_p3b_4k_continue.py`. 새 파일: `docs/plan/15`~`18`, `operations/ceiling/archive_manifest.json`. 커밋과 푸시는 사용자가 요청할 때 한다 |
| 새 clone에서 수정 없이 재현 | 완료 | 3절. 커밋 `637c107`을 clone해 `bash scripts/reproduce_final.sh`로 `1aef91f4…`를 다시 만들었다 |
| 여러 단계를 도는 `.sh` | 일부 | `scripts/reproduce_final.sh`는 보관된 모델 점수에서 시작한다(랭커 재적합 → 마지막 단계). 모델 학습과 GPU 채점까지 잇는 하나의 스크립트는 없다([04](04_pipeline.md) 3.3절). README가 그 사실을 적고 있다 |
| **큰 파일의 외부 저장소 링크** | **필요 · 사용자** | README 24행이 "링크를 마감 전에 넣는다"로 남아 있다. 필요한 파일은 3절의 81개, 1,085 MiB다. 리뷰에서 계산한 점수·임베딩이라 공개 링크로 두면 안 된다([07](07_policy_compliance.md) 전송 경계). 조교만 볼 수 있는 공유 방식과 링크는 사용자가 정한다 |
| README의 보관 파일 크기 | 완료(수정, 커밋 전) | README는 "about 330 MB"라고 적고 있었다. 그 값은 2단계만 돌릴 때(12개, 329 MiB)의 양이고, 문서에 적힌 기본 명령은 81개 1,085 MiB를 읽는다. 두 값과 목록 파일의 위치를 README에 적었다 |
| README의 낡은 문장 | 일부 수정 | "Their Kaggle scores are pending"을 고쳤다(세 기준선은 12-18에 제출돼 점수가 있다). "remain to be arranged"(조교가 보관 파일을 받는 경로) 두 곳은 링크가 정해지면 사용자가 고친다 |
| `bash scripts/check.sh` | 완료(수정) | CPU 환경에서 `tests/test_p3b_4k_continue.py`가 `torch`를 조건 없이 불러와 실패했다. 다른 테스트와 같은 방식으로 건너뛰게 고쳤다. 고친 뒤 130개 실행, 47개 건너뜀, 실패 0. neural 환경에서는 그 파일의 3개가 그대로 통과한다 |
| 시드 고정 명시 | 완료 | `src/reviewmatch/artifacts.py`의 `seed_everything`에 네 줄(`random`, `numpy`, `torch`, `torch.cuda`)이 있다. 재현 경로(`operations/ceiling/inputs.py`, `operations/build_ranker_c_p3bx50.py`)는 torch를 쓰지 않고 `random`과 `numpy`를 42로 고정한다 |
| 리뷰 원문·토큰이 Git에 없음 | 완료 | 추적 파일 319개와 커밋 예정 문서 2개를 리뷰 199,290개의 8단어 연속과 대조했다. 겹친 2건은 설정 파일의 숫자 격자(`0.5 0.6 0.7 0.8`)로 오탐이다. `.npy`, `.npz`, `.pt`, `.zip`, `.csv`, `.env`, `.jsonl`과 200KB를 넘는 추적 파일은 없다. 비밀값 모양의 문자열 0건 |
| `llm_calls/` | **사용자** | Git 추적 밖이고 `.gitignore`에도 없다. `git add -A`를 쓰면 34MB 장부가 올라간다. 올릴지 말지는 아래 4절의 API 기록 제출 방식과 함께 정한다 |
| `operations/train_test_overlap_probe.py` | **사용자** | 미추적. test 정답 중 학습 상품 비율을 추정하는 스크립트라 12-07 기준에서 제외된 방법이다([07](07_policy_compliance.md)). 저장소에 넣지 않는 상태가 유지되고 있다 |
| 커밋 10개 이상(가산점) | 완료 | 로컬 57개. 원격에는 53개가 있다 |
| 제출 뒤 public 전환 | **사용자** | 전환 전에 Git 이력의 이전 문서를 사용자가 확인하기로 돼 있다([02](02_state.md) 3절). AI는 그 이력을 열지 않는다 |

## 3. 재현성 검증 (이번에 실행)

`runs/final_verify_20261218_V4TV2H/protocol.md`에 기준을 먼저 적었다.

| 실행 | 조건 | 결과 |
|---|---|---|
| A. 추적 실행 | 커밋 `637c107`을 임시 폴더에 clone. Git에 없는 보관 파일은 링크로 연결. 기존 `.venv-rerank` | DEV 3,240 / 3,333, 최종 CSV `1aef91f4…` 일치. 384초 |
| B. 최소 입력 + 새 환경 | 다시 clone. A에서 실제로 읽힌 81개 파일만 연결. `requirements-rerank.txt`로 새 가상환경(Python 3.11.15, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.9.1, LightGBM 4.6.0) | DEV 3,240 / 3,333, 최종 CSV `1aef91f4…` 일치(제출 파일과 `cmp`도 일치). 364초. 다시 적합한 랭커 C의 점수 해시가 A와 같다 |
| C. 2단계만 | `SKIP_RANKER_C=1`, 보관된 랭커 C 점수에서 시작 | 최종 CSV `1aef91f4…` 일치. 225초. 읽는 보관 파일은 12개, 329 MiB |

- 조건부 로짓의 계수는 세 실행 모두 12-18에 기록한 값과 차이가 0이었다.
- 보관 파일 81개를 한 묶음으로 만들었다: `runs/final_verify_20261218_V4TV2H/final_archive_bundle_20261218.tar`(1,138,112,000바이트, SHA-256 `d6ec2df2788cc0878ddbf257f9ffd5b598ed38d14dbe682c402cbaaf94c0d6cd`). 임시 폴더에 풀어 81개 파일의 해시가 목록과 모두 같은 것을 확인했다. 저장소 루트에서 풀면 파일이 제 경로에 놓인다. **이 묶음은 리뷰에서 계산한 자료라 어디에도 올리지 않았다.** 조교에게 줄 방법은 사용자가 정한다.
- 같은 목록을 저장소 안에 `operations/ceiling/archive_manifest.json`으로 두고 README에서 가리키게 했다(커밋 전).

- 재현되는 범위는 "보관된 모델 점수 → 랭커 C 재적합 → 마지막 단계 → CSV"다. 인코더 여섯 개의 학습과 GPU 채점은 다시 돌리지 않았고, GPU 결과는 비트 단위로 재현되지 않는다(README 36행에 적혀 있다).
- 실제로 필요한 보관 파일의 목록·크기·SHA-256: `runs/final_verify_20261218_V4TV2H/archive_manifest.json`. 큰 것부터 `runs/p3c_extra_diag_20261202`(221 MiB, bi-encoder 임베딩), `runs/aws_core_20261105_retrieved`(217 MiB), `runs/eval_p4a_electra_r4_20261206_final`(190 MiB, 랭커 E), `runs/hubness_rerank_20261129`(146 MiB), `runs/c60_eight_col_p3bx50_20261218_yfTdu5`(82 MiB, 랭커 C 보관본)이다.
- 배포 파일 네 개는 `../project_release`에서 읽는다.
- clone은 커밋된 파일만 담으므로 커밋되지 않은 수정은 이 재현에 쓰이지 않았다.

## 4. 정책 (LLM, Honor Code)

| 항목 | 상태 | 근거 |
|---|---|---|
| 제공 자료 외 사용 없음 | 완료(12-18 14:10 점검 유지) | [07](07_policy_compliance.md) 12-18 전체 점검. 이후 추가된 실행(G1, G3)은 배포 자료와 기존 산출물만 읽었다 |
| 사전학습 모델 | 완료, 표시만 **사용자** | 제출본 경로의 모델 여섯 개와 ELECTRA는 [05](05_models.md)에 기록돼 있다. RetroMAE, Sup-SimCSE, NLI DeBERTa는 제출본에 들어가지 않았다. Honor Code 칸의 최종 확인 표시는 사용자가 한다 |
| GPT-4o mini만, 1,000회 이내 | 완료 | 274회([06](06_llm_api.md)). 12-18에 새 호출 없음 |
| 제출본의 예측 경로에 API 출력 없음 | 완료 | `champion_slots`의 입력은 랭커 C, E와 배포 자료다. 로컬 후보 가운데 `keyword_slots`, `upper_slots`만 API 키워드를 쓴다(미제출) |
| **API 프롬프트·출력·호출 수 제출** | **필요 · 사용자** | 장부 `llm_calls/calls.jsonl`(34MB, 274건)의 제출 방식이 정해지지 않았다([06](06_llm_api.md)). 과제는 제출을 요구한다 |
| 리뷰를 외부 LLM에 보내지 않음 | 완료(12-18 14:10 점검 유지) | 12-18 오후의 Kaggle·AWS 전송은 본인 계정의 비공개 실행 환경이고 LLM API가 아니다 |
| 비공개 실행 환경 | 완료 | 12-18에 만든 Kaggle 데이터셋 `g1-rrf-rows-20261218`과 커널 `g1-rrf-dev-20261218`은 비공개로 만들었다. 저장소는 PRIVATE |
| 숨은 정답을 얻으려는 제출 없음 | 완료 | 12-18 14:09 이후 제출 0건. `champion`과 `champion_slots`를 함께 내는 비교는 하지 않았다 |
| CSLS·경쟁 감점(다른 test 질의의 점수 사용) | **미정** | 개별 승인 답변이 없다. 제출본에 들어 있다. 보고서에 방법을 적는다 |
| S1 0.50의 출처 | **미정** | 제출본은 S1을 쓰지 않는다. `287ba879`, `9f9f97ac`, `91791966`은 미제출 상태다 |
| 03 문서 5.1절, 5.3절의 경로 판정 | **미정** | 판정 칸이 비어 있다. 제출본 코드는 5.1절 경로를 읽지 않는다. 5.3절의 `runs/kaggle_p4a_electra_probe_20261205/`는 랭커 E를 만든 스크립트가 가리키는 경로다 |
| 최초 구조 점검 때의 리뷰 노출 건 | 미해결 그대로 | [07](07_policy_compliance.md) "유지할 기록" 절 |

## 5. 보고서 (영어, 지정 템플릿, 8쪽 이내, LMS에 PDF와 GitHub 링크)

| 항목 | 상태 | 근거 |
|---|---|---|
| 본문 | **필요 · 사용자** | `report/draft.md`는 U50 단계(0.72273)까지다(11-17 수정). 12-02 이후의 방법이 없다 |
| 프레임워크 그림 | **필요 · 사용자** | `report/figures/`에 U50 기준 그림만 있다 |
| 결과 표와 ablation, 필수 세 방법의 Kaggle 점수 | 수치 준비됨 | [17](17_report_numbers_20261218.md) 1~4절 |
| 성공·실패 사례 | 후보 준비됨 | [17](17_report_numbers_20261218.md) 6절(ID와 순위만). 본문 확인과 서술은 사용자 |
| 공개 문구 | **사용자** | AI는 쓰지 않는다. 공개가 필요한 사항이 있다는 것만 알린다([17](17_report_numbers_20261218.md) 7절) |

## 6. 마감 전에 남은 일 (순서 제안)

1. 커밋과 푸시(2절). 지금 원격에는 최고 점수 코드가 없다.
2. 보관 파일 81개의 비공개 공유 경로를 정하고 README에 링크와 크기를 고친다.
3. API 장부의 제출 방식을 정한다.
4. Kaggle 팀 이름과 최종 제출 선택을 화면에서 확인한다.
5. 보고서를 쓴다.
