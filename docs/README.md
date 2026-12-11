# 문서 지도

2026-12-11에 문서를 정리했다. 규정과 교수님 답변만 남기고, 계획·이력 문서 40개를 작업 폴더에서 지운 뒤 현재 상태를 한 문서로 새로 썼다.

## 읽는 순서

1. 프로젝트 루트의 `CLAUDE.md`: 금지 사항과 작업 전 점검. `AGENTS.md`는 같은 내용이다.
2. [현재 상태와 유효한 결정](plan/02_state.md): 후보 파일, 결정, 마감까지 할 일, 한 일.
3. 작업에 해당하는 규정 문서(아래 표).

## 남은 문서

| 문서 | 내용 | 성격 |
|---|---|---|
| [plan/01_requirements.md](plan/01_requirements.md) | 과제 요구사항(배포 PDF 기준) | 규정 |
| [plan/07_policy_compliance.md](plan/07_policy_compliance.md) | LLM 사용 규칙, Honor Code, 전송 경계 | 규정 |
| [LMS_QA_PRETRAINED_MODELS_20261106.md](LMS_QA_PRETRAINED_MODELS_20261106.md) | 사전학습 모델에 대한 교수님 답변 원문 | 답변 원문 |
| [LMS_QA_API_AUGMENTATION_20261115.md](LMS_QA_API_AUGMENTATION_20261115.md) | API 증강·코딩 도움에 대한 교수님 답변 원문 | 답변 원문 |
| [LMS_QA_BOARD_20261117.md](LMS_QA_BOARD_20261117.md) | LMS Q&A 게시글과 댓글 전체 확인 기록 | 답변 원문 |
| [plan/02_state.md](plan/02_state.md) | 현재 상태와 유효한 결정 | 12-11 새로 씀 |
| [plan/03_forbidden_line_candidates.md](plan/03_forbidden_line_candidates.md) | 금지 주제어가 걸린 줄의 위치(줄 번호만) | 12-11 새로 씀 |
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
