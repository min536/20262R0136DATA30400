# 02. 현재 상태 (2026-11-05)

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
| BM25 4설정 재실행·CSV 저장·별도 hit 계산 | `runs/preaws_20261102/cpu_trials_verified/verification.json` |
| 전체 데이터 중복·길이·대응 교란 감사 | `docs/INTHON_TRANSFER_AND_PREAWS_20261102.md` |
| BM25 top100·학습 16,000 positive/hard-negative 쌍 | `prepared/preaws_20261102_ready` |
| 신경 환경 60/60, CPU 전용 51 통과·9 선택 의존성 skip | 11/02 로컬 로그, `experiments/evidence/preaws_20261102.json` |
| 포장 소스를 공백·# 경로에 풀어 테스트 60개 통과 | `runs/preaws_20261102/relocated_source_tests.log` |
| 고정 원본 BERT CPU 2행 forward, 768차원 유한 출력 | `runs/preaws_20261102/model_smoke_clean.json` |
| SHA 검증한 소스 ZIP·비공개 AWS 입력 묶음 | [합의·인계 기록](08_decisions_and_handoff.md) |
| Python·NumPy·PyTorch·CUDA 시드 고정 구현 | `src/reviewmatch/artifacts.py::seed_everything`, seed 42 |
| 카탈로그 구성 집계 (2026-11-04): train 20,000 질의 = 서로 다른 상품 20,000개, 모두 카탈로그에 포함, 나머지 30,000개 | 이번 대화의 로컬 집계(개수만 출력). 활용은 TA 확인 전 보류, [연구 흐름](03_roadmap.md) 별도 트랙 |

## BM25 로컬 검증 결과 (Kaggle 점수 아님)

| 지표 | 값 |
|---|---:|
| Recall@1 | 5.00% |
| Recall@5 | 12.80% |
| **Recall@10** | **18.20%** |
| MRR@10 | 0.0840 |

**2026-11-04 Stage 1 완료:** BM25F(필드별 정규화)·필드 가중·binary 질의 설정이 DEV R@10 **51.40% (2,056/4,000)**, R@100 81.275%, R@200 87.725%다. 선택은 train 16,000건으로 했고 DEV는 재사용 세트다. test CSV(19,858행, 형식 점검 완료)와 top-200 후보는 `runs/stage1_lexical_v3_20261104`에 로컬로 있다. Kaggle 미제출.

**2026-11-05 Stage 5 재정렬 (CPU):** S1 top-200을 LightGBM LambdaMART로 다시 정렬한다. 어휘 특징만 쓴 v1이 DEV R@10 **55.65%**, 카테고리 분류기·TF-IDF cosine·LSA·LSA projection 신호를 더한 v2가 **59.575% (2,383/4,000)**다. 재정렬기 선택은 train 안의 내부 holdout 2,000건으로 했다. test CSV는 `runs/stage5_rerank_v2_20261105`에 로컬로 있고 Kaggle 미제출이다. 같은 CPU 단계의 TF-IDF cosine(23.9%)·LSA(17.15%)·LSA projection(22.6%) 전체 카탈로그 검색 결과는 보고서 비교표의 수업 방법 행으로 쓸 수 있다.

**2026-11-05 BERT 점수 결합 (CPU, 현재 최고):** AWS core의 bert_top2 임베딩으로 같은 S1 top-200 후보의 BERT cosine을 계산해 v2 점수와 질의별 z점수로 더했다(BERT 가중치 0.5). DEV R@10 **62.125% (2,485/4,000)**, v2 대비 +2.55%p [1.7, 3.4]. BERT가 train 질의 전체로 학습되어 결합은 DEV 5-fold 교차적합으로 고르고 평가했다. test CSV는 `runs/stage5_dense_fusion_20261105`에 있고 Kaggle 미제출. A2·A2'·A3 단독/융합 test CSV도 `runs/aws_core_20261105_exports`에 로컬로 만들어 두었다.

**다음 AWS 후보: cross-encoder (준비 완료, 미실행).** S5-dense 상위 50개를 리뷰·상품 쌍으로 다시 매긴다. 입력·코드·로컬 CPU 시험·7.5MB 전송 ZIP 준비 완료. [실행 순서](../AWS_CROSS_ENCODER_20261105.md)

추가 4설정 중 같은 재사용 DEV에서 가장 높은 값은 `k1=1.8, b=0.75`의 **19.825% (793/4,000)**다. 원래 18.20% 기준선과 제출 CSV는 보존했다. 독립 확인·Kaggle 결과가 아니며 11/02 GPU 큐 입력은 원래 기준선이며, 11/05 실제 core는 Stage 1 BM25F로 다시 준비한 후보를 사용했다. 전체 비교는 [실험 기록](../../experiments/results_log.md)에 있다.

## 미완료

- [x] AWS GPU 전체 dense retrieval 완료. [core 종료 기록](../AWS_CORE_20261105.md)
- [x] AWS GPU LTR fine-tuning 1,000 update 완료, BM25F 융합 DEV 54.925%. 백업·Stopped 확인
- [ ] Kaggle 제출 0회. 세 방법의 리더보드 점수 없음 (BM25·Dense·LTR·최고 후보 test CSV는 모두 로컬 준비·형식 검사 완료)
- [ ] 최종 프로젝트용 학번·Kaggle 팀 이름(User ID) 재확인 (이전 과제 배정으로 대체하지 않음)
- [ ] 최종 결과를 한 번에 재현하는 단일 `.sh`
- [ ] 학습 모델·캐시 외부 다운로드 링크
- [x] core 실행에서 시드·결정성 설정과 실제 CUDA 환경 기록 확인 (최종 재학습·제출 검증은 별도)
- [ ] 영문 보고서 (0%)
- [ ] 의미 있는 커밋 10개 이상 (이번 대조 시작 시 main 5개; 현재 수는 `git rev-list --count HEAD`)
- [ ] 개발 과정 Codex 사용이 LLM 정책에 맞는지 검토
- [ ] TA 확인: test 후보에서 train 정답 상품 제외 허용 여부 (개발 보조 정책 문의와 함께)

## 검증되지 않은 것

- 최종 전체 20,000건 재학습·Kaggle 성능·전체 학습 중단재개 동등성 (core AWS 실행과 tiny 재개 검증은 완료)
- RTX PRO 6000 사용 가능 여부 (선택 자원, 미확인)
- 남은 AWS 사용 시간 (수업 접근 종료 2026-12-19 23:59 KST)

GPU 큐의 기본 2시간/10분 예비는 운영 설정이며 총 실험 예산·Kaggle 추론 제한이 아니다. 더 깊은 모델·넓은 파인튜닝·선택적 PRO 6000을 성능 기준으로 검토할 수 있다. [11월 2일 합의](08_decisions_and_handoff.md)를 유지한다.

11/02 증거는 당시 로컬 검증이며, 11/05 core는 실제 CUDA 실행·회수·종료 증거다. 최종 재학습과 제출 검증은 아직 별도다.
