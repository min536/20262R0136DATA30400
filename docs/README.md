# 문서 지도 (2026-12-07 갱신 · Public 0.86484, 4위)

> **AI 사용 금지.** 리더보드 점수로 숨은 test 정답이나 그 분포를 알아내는 제출을 금지한다. 해당 실험의 기록과 파생 내용은 AI가 열람·인용하거나 계산·판단에 사용할 수 없다.

현재 상태만 알고 싶으면 [현재 상태](plan/02_current_status.md) 맨 위 12-07 갱신과 첫 표의 문서를 읽는다. 나머지는 날짜가 붙은 실행 기록이며 당시 상태 그대로 둔다.

## 지금 상태를 보는 문서

| 문서 | 내용 |
|---|---|
| **[P4 방향 검토·진행 기록 (Claude, 12-04~12-07)](P4_DIRECTION_CLAUDE_20261204.md)** | **최신 기록은 여기 있다.** XLM-R 관문(§22), ELECTRA R4 FAIL(§33), P3-B 2k 4k 미진행(§34), base23 inner5 제출(§35), API 키워드 보강 시험·본 호출·관문 미달(§36–48), 카테고리 특징 미달(§49), train 상품 제외안 폐기와 "아는 리뷰" 결합 **Public 0.86484**(§50–51) |
| [P4 최종 계획 요약 (Claude, 12-04)](P4_FINAL_PLAN_20261204.md) | 12-04 당시 계획. `ELECTRA`+`XLM-R` 추가와 `4k` 추가 학습("찐막")은 12-06까지 모두 미채택으로 끝났다. 일정(GPU 12-14 밤 종료, 12-19 마감)은 유효 |
| **[P4 방향 검토 회신 (Antigravity, 12-04)](P4_ANTIGRAVITY_REVIEW_20261204.md)** | Claude 지적 수용(§7.4 정정), 추가 리스크 3건(`④` AWS 97% 한도·`ELECTRA` SDPA 미지원·`top-50` 고정 시점), 오늘 Kaggle 잔여(`~3.4h`) 실행 확인 |
| [Track P3·P4 실행 기록 (12-02 ~ 12-06 12:40)](P3_EXECUTION_LOG_20261202.md) | SHA·실측·관문 결과. P3-A·P3-B·P3-C, P4 ①·② 관문과 ② 채택(§8.6–8.9), 랭커 inner5·ELECTRA·XLM-R·2k 실행(§8.10). 12-06 오후 이후는 P4 방향 기록에 있다 |
| **[P3 독립 검증 기록 (Claude, 12-03)](P3_CLAUDE_REVIEW_20261203.md)** | Claude 독립 재계산 (`A2` `C3`, `P3-B` `C1` 누출 0·단순 z-합 `+148`, `S3-6` probe 확인, `D5` 메모) |
| **[P3 완료 실행 문서 (12-02 확정 런북)](P3_COMPLETION_RUNBOOK_20261202.md)** | P3 사전 등록 규칙 (`R1–R7`) 및 `S0–S8` 실행 절차 |
| [확장 마스터 계획 Plan v5.2 (12-02 로드맵)](MASTER_PLAN_V52_20261202.md) | P3 이후(Phase B·D: 제3 백본, 20k 재학습, API 1,000회, 95% Extra Credit) 중기 로드맵. P3 실행 절차는 위 런북이 우선 |
| [마스터 실행 계획 Plan v5.1 (12-01 정공법 본선)](MASTER_PLAN_20261201.md) | 비BERT 패치 및 GPU 실험 원안. 확장 계획은 v5.2에 있다. |
| **[현재 상태](plan/02_current_status.md)** | **제출 후보, 끝난 일, 자원, 남은 일 (12-07 갱신)** |
| [11-17 LMS Q&A 전체 기록](LMS_QA_BOARD_20261117.md) | 최신 게시글 5개·댓글 6개 직접 확인. train/test 상품 겹침 가능성, API·모델 규정, Lecture 11 정오표 |
| [11-15 교수님 API 답변](LMS_QA_API_AUGMENTATION_20261115.md) | 상품 증강·합성 리뷰·추론 허용, 묶음 호출 계산, 코딩 도움 범위 |
| [실험 결과 기록](../experiments/results_log.md) | 모든 실험의 DEV·Kaggle 숫자 (날짜순 표, 12-07 반영) |
| [현황과 계획 (12-01 갱신)](STATUS_AND_PLAN_20261117.md) | 단계별 실험 이력과 계획 |
| [FP-8 호출 없는 증강 CPU 관문 (12-01)](NOAPI_AUG_PROBE_20261201.md) | CE의 S 양성 노출 쏠림 확인(m1 +12.5%p / +10.8%p, test S/DEV정답 lift 1.18–1.27), `(가)`·`(나)` CPU 관문 통과. 12-01 비판 검토로 `(가)` 폐기·`(나)` 보류 |
| [FP-10 후보 천장·stack 변형 (12-01)](STACK_CEILING_20261201.md) | nested 2,895(+16, [−2, +33]) 미통과. 11–150위 정답 769개 대 후보 확장 여지 +29 → 순위 쪽 새 신호 필요 |
| [P1 허브 벌점(CSLS) 실험·제출 (11-29)](HUBNESS_RERANK_20261129.md) | M3 점수에 CSLS 허브 벌점, DEV nested 2,879 대 2,853, public 0.75073(19위). |
| [M5 합성 리뷰 v2 설계 (11-29)](API_SYNTHETIC_REVIEWS_V2_20261129.md) | 길이 목표, 잘린 응답 살리기, 묶음 규칙, 1단계 판정 규칙, 호출 추정표, 시험 6회 요청(호출 0회, **12-01 사용자 결정으로 보류**) |
| [large seed 7 회수·test 채점 (11-26 갱신)](BERT_LARGE_SEED7_20261125.md) | DEV 2,853 대 2,824, 체크포인트 백업, test v1 실패 원인과 입력 로더 수정 검증 |
| [M3 test 채점 작업 인계 (11-27)](CLAUDE_CODE_HANDOFF_20261127.md) | M3 test CSV를 만들기 위한 Claude Code 인계 지시(시작 위치·우선 읽을 파일·범위). 결과는 위 large seed 7 기록 |
| [통합 계획 (11-16)](NEXT_PLAN_20261116.md) | 판정 규칙, 0단계 실험 조건, API 호출 예산과 합성 리뷰 시험 기준 (계속 유효). 순서와 상태는 위 문서가 대신한다 |
| [증강 계획](AUGMENTATION_PLAN_20261116.md) | 증강 후보별 근거와 CPU 관문 수치 |
| [다음 방향](NEXT_DIRECTIONS_20261110.md) | 11-10 기록 분석과 후보별 근거 (이전 계획, 이력) |
| [1단계 실행 안내](STEP1_RUNBOOK_20261110.md) | 평가 경로와 오류 분해의 실행 명령, 결과 읽는 법 (11-10 실행 완료) |
| [API 상품 보강 실행 안내](API_RUNBOOK_20261111.md) | GPT-4o mini 상품 보강의 요청 생성·장부·전송 조건·특징 비교 (11-11 준비, 호출 0회) |
| [제출 기록](../submissions/README.md) | Kaggle 제출 기록(12-07 ref 59473599까지), 미제출 CSV의 경로와 해시 |

## 날짜순 실행 기록

| 날짜 | 문서 | 다룬 일 | 결과 |
|---|---|---|---|
| 10-28 | [BASELINE_STATUS](BASELINE_STATUS.md) | BM25 기준선과 재현 토대 | DEV 18.20% |
| 11-02 | [INTHON_TRANSFER_AND_PREAWS](INTHON_TRANSFER_AND_PREAWS_20261102.md) | 전체 데이터 감사, AWS 전 CPU 준비 | 준비 완료 |
| 11-05 | [AWS_CORE](AWS_CORE_20261105.md) | AWS dense·projection·LTR 실행과 회수 | 1.95% / 20.175% / 27.575% |
| 11-05–06 | [AWS_CROSS_ENCODER](AWS_CROSS_ENCODER_20261105.md) | AWS cross-encoder 준비와 실행 절차 | 실행 결과는 실험 결과 기록의 S6 (66.625%) |
| 11-06–07 | [KAGGLE_CROSS_ENCODER](KAGGLE_CROSS_ENCODER_20261106.md) | Kaggle T4 재학습 s1–s4, 제출 | q256 69.225%, U50 70.600% |
| 11-07 | [CLAUDE_REVIEW](CLAUDE_REVIEW_20261107.md) | 전체 검수, 오답 분해, U50 재현 묶음 | 재현 일치, 오답 352 + 824 |
| 11-08 | [U50_SCORE_UPGRADE](U50_SCORE_UPGRADE_20261108.md) | CPU 7조건, GPU 3조건 비교 | 모두 미채택 |
| 11-08 | [API_PLAN_REVIEW](API_PLAN_REVIEW_20261108.md) | API 계획 재검토 | 호출 0회, TA 답 대기 |

Stage 1·5의 CPU 실험은 별도 문서 없이 [실험 결과 기록](../experiments/results_log.md)의 절과 `experiments/evidence/`의 집계 JSON에 있다.

## 계획과 규칙

| 문서 | 내용 | 상태 |
|---|---|---|
| [plan/01 요구사항](plan/01_requirements.md) | 과제 원문 정리 | 유지 |
| [plan/02 현재 상태](plan/02_current_status.md) | 완료·미완료 | 11-10 갱신 |
| [plan/03 연구 흐름](plan/03_roadmap.md) | 단계별 질문과 결론 | 11-10 갱신 |
| [plan/04 실험 계획](plan/04_experiments.md) | 실험 ID별 상태 | 11-10 갱신 |
| [plan/05 제출 체크리스트](plan/05_submission_checklist.md) | Kaggle·GitHub·LMS | 유지 |
| [plan/06 보고서 구성안](plan/06_report_outline.md) | 영문 보고서 절 구성 | 유지 |
| [plan/07 정책 점검](plan/07_policy_compliance.md) | LLM 정책, Honor Code | 11-17 Q&A 재확인·train 상품 답변 반영 |
| [plan/08 합의·인계](plan/08_decisions_and_handoff.md) | 11-04까지의 결정과 전달물 | 역사 기록 |
| [plan/09 API 계획](plan/09_llm_api_plan.md) | 11-06 원안 | 역사 기록 (현재안은 API_RUNBOOK) |
| [PROTOCOL](PROTOCOL.md) | 고정 분할, 단계별 선택 규칙 | 11-10에 Stage 6 추가 |
| [AWS_HANDOFF](AWS_HANDOFF.md) | 수업 AWS 사용 절차 | 유지 (절차 문서) |

## 문의 이력

| 문서 | 상태 |
|---|---|
| [TA 문의 초안](TA_문의_초안.md) | 11-08 초안 자체는 미발송으로 보존 |
| [실제 게시 질문·답변](LMS_QA_API_AUGMENTATION_20261115.md) | 사용자 11-13 게시, 교수님 11-15 답변 |
| [Q&A 게시판 전체 원문](LMS_QA_BOARD_20261117.md) | 11-17 현재 전체 글·댓글·출처·시각 보존 |

## 그 밖의 위치

- 보고서 원고와 그림: [report/](../report/README.md)
- 집계 증거(JSON, 숫자·해시만): `experiments/evidence/`
- 실행 산출물: `runs/` (Git 제외, 리뷰 유래 자료 포함)
- 저장소 실행 방법(영문): [README](../README.md)
- 테스트 실행: pytest가 없으므로 `PYTHONPATH=src .venv-rerank/bin/python -m unittest discover -s tests`, torch가 필요한 코드는 `.venv-neural`
