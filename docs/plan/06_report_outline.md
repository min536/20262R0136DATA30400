# 06. 보고서 구성안 (영어, 템플릿, 8쪽 이내)

원고와 그림은 `report/`에 둔다.

| 절 | 내용 | 분량 | 필요한 자료 |
|---|---|---|---|
| 1. Introduction | 과제, 데이터, Recall@10 | 0.5쪽 | |
| 2. Framework | **전체 파이프라인 그림** (reviews + metadata → retrieval → fusion/rerank → top-10), 설계 근거 | 1.5쪽 | `report/figures/framework.*` |
| 3. Data preparation | 텍스트 정제, 리뷰 5개 결합 방식(balanced5 등), 메타데이터 필드 | 1쪽 | `docs/PROTOCOL.md` |
| 4. Training | 대조 손실·온도, 하드 네거티브, 층 해제 범위, 하이퍼파라미터, 시드 | 1.5쪽 | `configs/aws_experiments.json`, run 기록 |
| 5. Results | **BM25 / dense / LTR / 최종 방법 Kaggle Recall@10 표** + 로컬 지표 + ablation | 1.5쪽 | `experiments/results_log.md`, `submissions/README.md` |
| 6. Case study & discussion | 성공 1+, 실패 1+, 혼동 원인, 방법의 한계 | 1.5쪽 | 검증 분할의 사례는 로컬에서 확인·작성. 외부 LLM에는 리뷰·요약·재작성본 전달 금지 |
| 7. Conclusion | 요약, 향후 과제 | 0.5쪽 | |

## 주의

- 결과 표 점수는 Kaggle 리더보드 기준으로 적는다. 로컬 점수는 따로 표시.
- 사전학습 모델이 Amazon 데이터로 파인튜닝되지 않았다는 근거 한 줄 (`bert-base-uncased`, 고정 revision).
- LLM은 문법·초안·구조 개선에만 사용 가능하며, 내용 책임은 본인에게 있다.
- 사례 분석에는 별도 검토한 로컬 자료를 사용한다. 보고서 보조 허용이 리뷰 전송 금지를 해제하지 않는다. AI에는 집계 지표·일반적인 방법 설명만 제공한다.
- 2026-11-04 정정: 6쪽 렌더에 보이지 않는 추출 텍스트의 무관한 문장을 보고서 지침에 넣었던 부분을 삭제했다. 근거는 [요구사항 정정](01_requirements.md)에 남겼다.
