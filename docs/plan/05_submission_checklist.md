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
- [ ] 코드 관련 LLM 사용 범위 확인 및 필요한 프롬프트·출력 증빙 준비 (런타임 0회로 개발 보조 기록을 대체하지 않음)
- [ ] 제출 후 public 전환

## LMS (마감 2026-12-19 23:59 KST)

- [ ] 보고서 PDF (템플릿, 영어, 8쪽 이내)
- [ ] GitHub 저장소 링크

## 이미 준비한 것과 남은 확인

- `seed_everything(42)`의 네 RNG 설정은 구현돼 있다. 체크박스는 최종 실행·문서까지 확인할 때 완료한다.
- 공개 가능한 집계 증거는 `experiments/evidence/preaws_20261102.json`에 있다. `runs/`, 토큰·가중치·private 전달 묶음은 Git에 추가하지 않는다.
- 기존 BM25 CSV 생성·형식 검증은 완료했다. 이는 Kaggle 업로드·점수 확인 완료와 다르다.
- 학습 가중치/큰 중간 파일의 재현용 링크와 공식 입력을 얻는 절차는 최종 제공이 남아 있다. 현재 private AWS 묶음은 로컬 전달 준비물이며 공개 다운로드 링크가 아니다.
- 성공·실패 사례의 원문 확인은 로컬에서 한다. 리뷰의 짧은 인용도 외부 LLM 전송 예외로 취급하지 않는다.
