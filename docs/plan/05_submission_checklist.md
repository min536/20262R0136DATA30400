# 05. 제출 체크리스트

## Kaggle

- [ ] `User_IDs.xlsx`에서 내 User ID 확인
- [ ] Kaggle 팀 이름을 User ID로 설정 (필수, 안 하면 점수 미반영)
- [ ] 파일명 `학번_final.csv`
- [ ] 형식: `query_id,item_id_1,...,item_id_10`, 19,858행, 행마다 서로 다른 카탈로그 ID 10개
- [ ] BM25 / dense / LTR 각각 제출하고 점수 기록 (`submissions/README.md`)
- [ ] 최종 제출본 선택 (private leaderboard로 채점)

## GitHub (`min536/20262R0136DATA30400`)

- [ ] README.md에 설치 → 데이터 위치 → 전체 실행 → 출력 위치
- [ ] 전체 과정을 한 번에 돌리는 `run_all.sh` (최고 점수 경로)
- [ ] 시드 4줄 명시 (`random`, `np.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`)
- [ ] 학습 모델·큰 중간 파일 외부 링크 (리뷰 유래 캐시는 공유 범위 주의)
- [ ] 새 디렉터리에 clone → 수정 없이 실행 → CSV 일치 확인
- [ ] 커밋 10개 이상, 모두 마감 전
- [ ] 리뷰 원문·토큰 캐시·`.env` 미포함 확인
- [ ] LLM을 썼다면 프롬프트·출력 파일 포함
- [ ] 제출 후 public 전환

## LMS (마감 2026-12-19 23:59 KST)

- [ ] 보고서 PDF (템플릿, 영어, 8쪽 이내)
- [ ] GitHub 저장소 링크
