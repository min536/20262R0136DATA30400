# 06. 보고서 구성안 (영어, 템플릿, 8쪽 이내)

원고와 그림은 `report/`에 둔다.

| 절 | 내용 | 분량 | 필요한 자료 |
|---|---|---|---|
| 1. Introduction | 과제, 데이터, Recall@10 | 0.5쪽 | |
| 2. Framework | **전체 파이프라인 그림** (reviews + metadata → retrieval → fusion/rerank → top-10), 설계 근거 | 1.5쪽 | `report/figures/framework.*` |
| 3. Data preparation | 텍스트 정제, 리뷰 5개 결합 방식(balanced5 등), 메타데이터 필드 | 1쪽 | `docs/PROTOCOL.md` |
| 4. Training | 대조 손실·온도, 하드 네거티브, 층 해제 범위, 하이퍼파라미터, 시드 | 1.5쪽 | `configs/aws_experiments.json`, run 기록 |
| 5. Results | **BM25 / dense / LTR / 최종 방법 Kaggle Recall@10 표** + 로컬 지표 + ablation | 1.5쪽 | `experiments/results_log.md`, `submissions/README.md` |
| 6. Case study & discussion | 성공 1+, 실패 1+, 혼동 원인, 방법의 한계. **샤워 커튼 문장 1~2줄** | 1.5쪽 | 검증 분할 예시 (리뷰 인용은 짧게) |
| 7. Conclusion | 요약, 향후 과제 | 0.5쪽 | |

## 주의

- 결과 표 점수는 Kaggle 리더보드 기준으로 적는다. 로컬 점수는 따로 표시.
- 사전학습 모델이 Amazon 데이터로 파인튜닝되지 않았다는 근거 한 줄 (`bert-base-uncased`, 고정 revision).
- LLM은 문법·초안·구조 개선에만 사용 가능하며, 내용 책임은 본인에게 있다.
