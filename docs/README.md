# 문서 지도 (2026-11-17 Q&A 갱신)

현재 상태만 알고 싶으면 첫 표의 문서를 읽는다. 나머지는 날짜가 붙은 실행 기록이며 당시 상태 그대로 둔다.

## 지금 상태를 보는 문서

| 문서 | 내용 |
|---|---|
| [현재 상태](plan/02_current_status.md) | 제출 후보, 끝난 일, 남은 일 |
| [11-17 LMS Q&A 전체 기록](LMS_QA_BOARD_20261117.md) | 최신 게시글 5개·댓글 6개 직접 확인. train/test 상품 겹침 가능성, API·모델 규정, Lecture 11 정오표 |
| [11-15 교수님 API 답변](LMS_QA_API_AUGMENTATION_20261115.md) | 상품 증강·합성 리뷰·추론 허용, 묶음 호출 계산, 코딩 도움 범위 |
| [실험 결과 기록](../experiments/results_log.md) | 모든 실험의 DEV·Kaggle 숫자 (날짜순 표) |
| [현황과 계획 (11-17)](STATUS_AND_PLAN_20261117.md) | **현재 실행 기준.** 지금까지의 시도와 결과, 확인된 것, 남은 후보의 순서, 필수 제출물, 날짜, 사용자 결정 항목 |
| [통합 계획 (11-16)](NEXT_PLAN_20261116.md) | 판정 규칙, 0단계 실험 조건, API 호출 예산과 합성 리뷰 시험 기준 (계속 유효). 순서와 상태는 위 문서가 대신한다 |
| [증강 계획](AUGMENTATION_PLAN_20261116.md) | 증강 후보별 근거와 CPU 관문 수치 |
| [다음 방향](NEXT_DIRECTIONS_20261110.md) | 11-10 기록 분석과 후보별 근거 (이전 계획, 이력) |
| [1단계 실행 안내](STEP1_RUNBOOK_20261110.md) | 평가 경로와 오류 분해의 실행 명령, 결과 읽는 법 (11-10 실행 완료) |
| [API 상품 보강 실행 안내](API_RUNBOOK_20261111.md) | GPT-4o mini 상품 보강의 요청 생성·장부·전송 조건·특징 비교 (11-11 준비, 호출 0회) |
| [제출 기록](../submissions/README.md) | Kaggle 제출 3건, 미제출 CSV의 경로와 해시 |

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
