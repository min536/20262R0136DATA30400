# 문서 지도

2026-12-11에 문서를 정리했다. 규정과 교수님 답변만 남기고, 계획·이력 문서 40개를 작업 폴더에서 지운 뒤 현재 상태를 한 문서로 새로 썼다.

## 읽는 순서

1. 프로젝트 루트의 `CLAUDE.md`: 금지 사항과 작업 전 점검. `AGENTS.md`는 같은 내용이다.
2. [현재 상태와 유효한 결정](plan/02_state.md): 후보 파일, 결정, 마감까지 할 일, 한 일.
3. [최종 후보의 파이프라인](plan/04_pipeline.md): 무엇으로 만들어졌고 어디까지 다시 만들 수 있는지.
4. 작업에 해당하는 규정 문서(아래 표).

## 남은 문서

| 문서 | 내용 | 성격 |
|---|---|---|
| [plan/01_requirements.md](plan/01_requirements.md) | 과제 요구사항(배포 PDF 기준) | 규정 |
| [plan/07_policy_compliance.md](plan/07_policy_compliance.md) | LLM 사용 규칙, Honor Code, 전송 경계 | 규정 |
| [LMS_QA_PRETRAINED_MODELS_20261106.md](LMS_QA_PRETRAINED_MODELS_20261106.md) | 사전학습 모델에 대한 교수님 답변 원문 | 답변 원문 |
| [LMS_QA_API_AUGMENTATION_20261115.md](LMS_QA_API_AUGMENTATION_20261115.md) | API 증강·코딩 도움에 대한 교수님 답변 원문 | 답변 원문 |
| [LMS_QA_BOARD_20261117.md](LMS_QA_BOARD_20261117.md) | LMS Q&A 게시글과 댓글 전체 확인 기록 | 답변 원문 |
| [plan/02_state.md](plan/02_state.md) | 현재 상태와 유효한 결정, 실험 결과 전체 표(4절: 점수 궤적, 12-18 실험, 채택하지 않은 시도) | 12-11 새로 씀, 12-18 4절 다시 씀 |
| [plan/03_forbidden_line_candidates.md](plan/03_forbidden_line_candidates.md) | 금지 주제어가 걸린 줄의 위치(줄 번호만)와 금지 실험 산출물일 수 있는 경로 후보(5절, 판정 칸은 비어 있음) | 12-11 새로 씀, 12-12 5절 추가 |
| [plan/04_pipeline.md](plan/04_pipeline.md) | 최종 후보의 구성(후보 200개, 23특징 랭커, 아는 리뷰 9열, CSLS)과 재현 상태 | 12-11 새로 씀 |
| [plan/05_models.md](plan/05_models.md) | 사전학습 체크포인트 8개의 리비전과 학습 자료 기록, 12-18에 대조한 모델(쓰지 않는 MiniLM-L12, 동결 특징으로 시험한 Sup-SimCSE와 NLI DeBERTa) | 12-11 새로 씀, 12-18 추가 |
| [plan/06_llm_api.md](plan/06_llm_api.md) | GPT-4o mini 호출 274회의 집계와 쓰인 곳 | 12-11 새로 씀 |
| [plan/08_blind_resources.md](plan/08_blind_resources.md) | 가림 모드 세션이 읽는 일정·계산 자원·API 잔여 횟수. 과거 작업은 적지 않았다 | 12-17 새로 씀 |
| [plan/09_blind_proposals.md](plan/09_blind_proposals.md) | 과거 작업을 가린 세션이 낸 새 작업 제안 22개(1~3절)와, 그것을 기존 실험 기록과 대조한 표(4절) | 12-17 가림 모드 세션이 씀, 12-18 4절 추가 |
| [plan/10_score_opportunities_20261218.md](plan/10_score_opportunities_20261218.md) | 기존 200개 내 추가 50개 채점·자리 고정 등 Recall@10 개선 제안 | 12-18 새로 씀 |
| [plan/11_gpu_options_20261218.md](plan/11_gpu_options_20261218.md) | 마감 전 GPU 실험 후보(DeBERTa 선별 채점, MiniLM-L12, Contriever, RetroMAE 보류) | 12-18 새로 씀 |
| [plan/12_new_models_20261218.md](plan/12_new_models_20261218.md) | Codex가 고른 새 모델 7개와 먼저 검증할 3개. MS MARCO로 학습된 것은 [13](plan/13_model_research_20261218.md)에서 쓰지 않는 것으로 정리했다 | 12-18 Codex가 씀 |
| [plan/13_model_research_20261218.md](plan/13_model_research_20261218.md) | 새 체크포인트·방법 조사(규정 판단 표, T4 실행 가능성, RetroMAE bi-encoder 선정 근거) | 12-18 새로 씀 |
| [plan/14_ceiling_20261218.md](plan/14_ceiling_20261218.md) | 하한 기준을 풀고 순증 구간 상단으로 고른 탐색(Codex, 12-18 오후). DEV 3,240 → 3,333, 로컬 CSV 세 개 미제출. 3절은 Claude가 확인한 기록 상태와 빠진 것 | 12-18 Codex가 씀, 3절은 Claude |
| [plan/12_aws_upload_solution_20261218.md](plan/12_aws_upload_solution_20261218.md) | AWS 업로드·실행 실패 원인 진단, Chrome DevTools MCP(`upload_file`) 해결 절차 및 연결 점검 기록 | 12-18 새로 씀 |
| [plan/15_claude_handoff_20261218.md](plan/15_claude_handoff_20261218.md) | 하한 해제 뒤 다시 연 실험 614개 설정과 GPU 대기 목록(Codex), 8절은 CSV 검토·G1·G3 결과, 9절은 제출 정리 단계, 10절은 저녁의 제안 검토와 후속 실험(Claude) | 12-18 Codex가 씀, 8~10절은 Claude |
| [plan/16_antigravity_aws_g1_20261218.md](plan/16_antigravity_aws_g1_20261218.md) | 수업 AWS에서 G1을 돌리는 절차(Antigravity용) | 12-18 Codex가 씀 |
| [plan/17_report_numbers_20261218.md](plan/17_report_numbers_20261218.md) | 보고서에 쓸 수치: 필수 세 방법의 Kaggle 점수, 점수 궤적, 마지막 단계의 ablation, 채택하지 않은 시도, 오류 구간, 사례 후보 | 12-18 새로 씀 |
| [plan/18_submission_checklist_20261218.md](plan/18_submission_checklist_20261218.md) | 제출물 세 가지와 정책 항목의 상태, 새 clone 재현 결과, 마감 전에 남은 일 | 12-18 새로 씀 |
| [plan/19_antigravity_aws_fulldev_20261218.md](plan/19_antigravity_aws_fulldev_20261218.md) | 수업 AWS에서 DeBERTa를 DEV 4,000개로 이어 학습하고 test 상위 20개를 다시 채점하는 절차(Antigravity용) | 12-18 저녁 새로 씀 |
| [PROTOCOL.md](PROTOCOL.md) | 고정 검증 분할과 평가 규칙 | 코드가 소스 묶음에 넣는다 |
| [AWS_HANDOFF.md](AWS_HANDOFF.md) | 초기 AWS 인계 안내(11월 초 기준) | 코드가 소스 묶음에 넣는다 |

`PROTOCOL.md`와 `AWS_HANDOFF.md`는 `src/reviewmatch/cli.py`의 기준선 실행이 소스 묶음에 넣는 파일이라 지우지 않았다. 내용은 정리 전 그대로이며 일부 링크는 지운 문서를 가리킨다.

## 그대로 둔 기록

아래는 지침이 아니라 근거 기록이라 손대지 않았다. 지운 문서를 가리키는 링크가 남아 있다.

- `submissions/README.md`: 제출별 SHA-256, Kaggle ref, Public 점수
- `experiments/results_log.md`: 실험 수치 기록
- `report/`: 보고서 초안과 그림
- `operations/known_review/README.md`: 아는 리뷰 모델 재현 절차
- `runs/` 아래 각 실행 폴더의 `protocol.md`와 `RESULTS.md`

## 지운 문서를 볼 때

- 정리 전의 md 전체(182개): `backups/all_md_20261211_1646.tar.gz`. SHA-256은 같은 이름의 `.sha256` 파일에 있다.
- 추적되던 문서는 Git 이력에도 있다(정리 전 마지막 커밋 `7a367b4`).
- **백업과 이력에는 "AI 사용 금지" 안내문이 붙었던 문서가 그대로 들어 있다.** AI 에이전트는 백업을 풀거나 이력에서 그 문서를 되살리지 않는다. 필요한 내용은 사용자가 직접 꺼낸다.
- `backups/`는 이 컴퓨터에서만 Git 추적에서 제외돼 있다(`.git/info/exclude`).
