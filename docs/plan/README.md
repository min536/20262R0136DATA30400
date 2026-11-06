# 기말 프로젝트 작업 계획 (인덱스)

작성일: 2026-11-04 · 마감: **2026-12-19 23:59 KST** (LMS + Kaggle)
출처: `BIG_DATA/# 과제/final_project.pdf` (7쪽 전체 확인)

2026-11-04 대화·기존 실행 기록 대조 완료. 다음 작업자는 [합의·인계 기록](08_decisions_and_handoff.md)과 [현재 상태](02_current_status.md)를 먼저 읽는다. 공식 요구사항, 사용자 결정, 로컬 검증, 미실행 후보를 구분한다. LMS/Kaggle의 최신 추가 공지는 이번 정리에서 실시간 확인하지 않았다.

| 문서 | 내용 |
|---|---|
| [01_requirements.md](01_requirements.md) | 과제 원문 요구사항 정리 |
| [02_current_status.md](02_current_status.md) | 현재 완료/미완료 상태 |
| [03_roadmap.md](03_roadmap.md) | 연구 흐름: 단계별 질문·분기·남길 결론 |
| [04_experiments.md](04_experiments.md) | 실험 계획 (BM25 / dense / LTR / 개선 후보) |
| [05_submission_checklist.md](05_submission_checklist.md) | Kaggle·GitHub·LMS 제출 체크리스트 |
| [06_report_outline.md](06_report_outline.md) | 영문 보고서 구성안 |
| [07_policy_compliance.md](07_policy_compliance.md) | LLM 정책·Honor Code 준수 점검 |
| [08_decisions_and_handoff.md](08_decisions_and_handoff.md) | 우리 대화의 결정, 인톤 재사용 범위, 배칭·자원·전달물 인계 |
| [09_llm_api_plan.md](09_llm_api_plan.md) | GPT-4o mini API 1,000회 사용 계획·선행 조건·안전장치 (현재 0회) |

## 저장소 폴더 구성

| 폴더 | 용도 | Git 포함 |
|---|---|---|
| `src/reviewmatch/` | 파이프라인 코드 | O |
| `scripts/` | 실행·점검 셸/파이썬 스크립트 | O |
| `configs/` | 실험 설정 JSON | O |
| `tests/` | 합성 데이터 테스트 | O |
| `docs/` | 프로토콜·AWS 인계·기준선 기록 | O |
| `docs/plan/` | 작업 계획 (이 폴더) | O |
| `experiments/` | 실험 결과 요약 기록 (숫자만) | O |
| `submissions/` | Kaggle 제출 기록 (CSV 자체는 제외) | 기록만 O |
| `report/` | 영문 보고서 원고·그림 | O |
| `runs/`, `prepared/`, `caches/`, `dist/` | 생성 산출물·토큰 캐시·모델 | X (`.gitignore`) |

리뷰 원문·요약·토큰 캐시는 어떤 폴더에도 커밋하지 않는다.

## 근거를 찾는 위치

- [고정 평가 프로토콜](../PROTOCOL.md): 분할·전체 후보·DEV 선택 기준.
- [11월 2일 실제 준비 결과](../INTHON_TRANSFER_AND_PREAWS_20261102.md): 전체 데이터 감사·인톤 근거·CPU 검증 범위.
- [공유 가능한 집계 증거](../../experiments/evidence/preaws_20261102.json): 점수·해시·테스트 수. 원본 상세 로그와 비공개 데이터는 로컬에 보존한다.
- [AWS 인계](../AWS_HANDOFF.md): 장비 확인·전달·실행·중지 절차. 현재 2시간은 큐의 기본 세션 예산이다.
