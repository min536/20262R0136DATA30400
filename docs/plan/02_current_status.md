# 02. 현재 상태 (2026-11-04)

## 완료

| 항목 | 근거 |
|---|---|
| 데이터 구조·개수·해시 검증 | `docs/BASELINE_STATUS.md` |
| 고정 검증 분할 (상품 단위, seed 42, train 16,000 / val 4,000) | `docs/PROTOCOL.md` |
| BM25 기준선 (k1=1.2, b=0.75, 전체 50,000 후보) | `runs/bm25_baseline_20261028/` |
| BM25 재현 검증 (별도 프로세스, CSV 바이트 일치) | `verification.json` |
| AWS GPU 실험 큐 코드 (dense / projection / LTR, 체크포인트·재개) | `src/reviewmatch/aws_queue.py`, `configs/aws_experiments.json` |
| 토큰 캐시·BERT 자산 사전 준비 (CPU) | `prepared/tokens_20261102_clean`, `caches/bert_base_86b5e093` |
| tiny BERT CPU 학습·재개 테스트 | `tests/test_neural_preparation.py` |
| GitHub private 저장소 생성·push | `min536/20262R0136DATA30400` |

## BM25 로컬 검증 결과 (Kaggle 점수 아님)

| 지표 | 값 |
|---|---:|
| Recall@1 | 5.00% |
| Recall@5 | 12.80% |
| **Recall@10** | **18.20%** |
| MRR@10 | 0.0840 |

## 미완료

- [ ] AWS GPU에서 전체 데이터 dense retrieval 실행
- [ ] AWS GPU에서 LTR fine-tuning 실행 (bert_top2)
- [ ] Kaggle 제출 0회. 세 방법의 리더보드 점수 없음
- [ ] 학번·Kaggle 팀 이름(User ID) 확인
- [ ] 최종 결과를 한 번에 재현하는 단일 `.sh`
- [ ] 학습 모델·캐시 외부 다운로드 링크
- [ ] 최종 코드의 시드 4줄 명시 여부 확인
- [ ] 영문 보고서 (0%)
- [ ] 커밋 10개 이상 (현재 초기 2개 + 이번 정리분)
- [ ] 개발 과정 Codex 사용이 LLM 정책에 맞는지 검토

## 검증되지 않은 것

- 전체 데이터 신경망 학습, CUDA mixed precision·처리량, 실제 AWS 실행
- RTX PRO 6000 사용 가능 여부 (선택 자원, 미확인)
- 남은 AWS 사용 시간 (수업 접근 종료 2026-12-19 23:59 KST)
