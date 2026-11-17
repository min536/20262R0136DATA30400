# 02. 현재 상태 (2026-11-10)

> **2026-11-17:** 11-10 이후의 실험과 지금의 계획은 [현황과 계획 (11-17)](../STATUS_AND_PLAN_20261117.md)에 있다. 제출 후보는 그대로 U50이다.

> **2026-11-17 Q&A 갱신:** [게시글 5개·댓글 6개](../LMS_QA_BOARD_20261117.md)를 직접 확인했다. 교수님은 train 정답 상품도 test 정답이 될 수 있다고 명시했다. 전체 50,000개 카탈로그를 유지하며, `TA 확인 전` 상태는 아래에서 정정했다. 이번에는 실험 결과·실행 상태를 재검증하지 않았다.

> **2026-11-15 정책 갱신:** [교수님 답변](../LMS_QA_API_AUGMENTATION_20261115.md)으로 상품 증강·묶음 호출·코딩 도움 범위가 확인됐다. API 전송은 계속 꺼져 있다. 아래 날짜별 실험 기록은 이번 정책 정리에서 재검증하지 않았다.

**현재 제출 후보 U50**은 재사용 DEV 70.600%(2,824/4,000)이며 Kaggle public은 **0.72273**(2026-11-07 제출)이다. q256 C4 대체 사본은 DEV 69.225%, public 0.71155다. 로컬에서 U50 공식 test 19,858행을 새 프로세스로 다시 만들어 기존 제출 사본과 바이트 일치를 확인했다. [Claude 작업 검수와 재현](../CLAUDE_REVIEW_20261107.md)

11-08에 CPU 7조건과 Kaggle T4 3조건을 U50과 비교했고 모두 채택 기준을 넘지 못했다. 그 뒤 새 실험과 제출은 없다. 11-10에 문서를 정리하고 기록을 분석했다. 다음 작업의 순서는 사용자 검토를 거쳐 TA 문의 발송 → 오류 원인 분해와 평가 경로 정비 → API 연결부 준비(호출 없음) → cross-encoder backbone·bi-encoder 비교 순으로 정했다. [다음 방향](../NEXT_DIRECTIONS_20261110.md) · [문서 지도](../README.md)

| 단계 | DEV R@10 | Kaggle public |
|---|---:|---:|
| BM25 기준선 | 18.200% | 미제출 |
| Stage 1 BM25F | 51.400% | 미제출 |
| Stage 5 LambdaMART (어휘 → +카테고리·TF-IDF·LSA) | 55.650% → 59.575% | 미제출 |
| + BERT bi-encoder cosine | 62.125% | 미제출 |
| Stage 6 cross-encoder (AWS, 상위 50) | 66.625% | 0.67851 |
| Kaggle cross-encoder 256토큰 (C4, 상위 100) | 69.225% | 0.71155 |
| **+ bi-encoder 추가 후보 50 (U50)** | **70.600%** | **0.72273** |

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
| 카탈로그 구성 집계 (2026-11-04): train 20,000 질의 = 서로 다른 상품 20,000개, 모두 카탈로그에 포함, 나머지 30,000개 | 당시 로컬 집계. **11-17 확인한 교수님 답변: train 상품도 test 정답 가능.** 비중첩 가정으로 후보를 제외하지 않음. [정책 점검](07_policy_compliance.md) |

## BM25 로컬 검증 결과 (Kaggle 점수 아님)

| 지표 | 값 |
|---|---:|
| Recall@1 | 5.00% |
| Recall@5 | 12.80% |
| **Recall@10** | **18.20%** |
| MRR@10 | 0.0840 |

**2026-11-04 Stage 1 완료:** BM25F(필드별 정규화)·필드 가중·binary 질의 설정이 DEV R@10 **51.40% (2,056/4,000)**, R@100 81.275%, R@200 87.725%다. 선택은 train 16,000건으로 했고 DEV는 재사용 세트다. test CSV(19,858행, 형식 점검 완료)와 top-200 후보는 `runs/stage1_lexical_v3_20261104`에 로컬로 있다. Kaggle 미제출.

**2026-11-05 Stage 5 재정렬 (CPU):** S1 top-200을 LightGBM LambdaMART로 다시 정렬한다. 어휘 특징만 쓴 v1이 DEV R@10 **55.65%**, 카테고리 분류기·TF-IDF cosine·LSA·LSA projection 신호를 더한 v2가 **59.575% (2,383/4,000)**다. 재정렬기 선택은 train 안의 내부 holdout 2,000건으로 했다. test CSV는 `runs/stage5_rerank_v2_20261105`에 로컬로 있고 Kaggle 미제출이다. 같은 CPU 단계의 TF-IDF cosine(23.9%)·LSA(17.15%)·LSA projection(22.6%) 전체 카탈로그 검색 결과는 보고서 비교표의 수업 방법 행으로 쓸 수 있다.

**2026-11-05 BERT 점수 결합 (CPU):** AWS core의 bert_top2 임베딩으로 같은 S1 top-200 후보의 BERT cosine을 계산해 v2 점수와 질의별 z점수로 더했다(BERT 가중치 0.5). DEV R@10 **62.125% (2,485/4,000)**, v2 대비 +2.55%p [1.7, 3.4]. BERT가 train 질의 전체로 학습되어 결합은 DEV 5-fold 교차적합으로 고르고 평가했다. test CSV는 `runs/stage5_dense_fusion_20261105`에 있고 Kaggle 미제출. A2·A2'·A3 단독/융합 test CSV도 `runs/aws_core_20261105_exports`에 로컬로 만들어 두었다.

**2026-11-06~07 cross-encoder 완료:** AWS 상위 50개 stack 66.625%, Kaggle q256 상위 100개 69.225%, bi-encoder 추가 50개 U50 70.600%. 리뷰 2번째 창과 seed 추가는 채택 기준 미통과. [실험 기록](../KAGGLE_CROSS_ENCODER_20261106.md)

**2026-11-08 U50 개선 비교 (모두 미채택):** CPU 7조건은 DEV 2,808–2,824건으로 U50(2,824)을 넘지 못했다. Kaggle T4에서 hard negative로 다시 학습한 cross-encoder는 교체 시 2,758건(−1.65%p [−2.4, −0.925]), 보조 특징으로는 2,821건(−0.075%p)이었다. 이웃 후보 25개 추가는 2,803건(−0.525%p [−1.0, −0.075])이었다. U50의 오답 1,176건은 후보 밖 352건과 후보 안 순위 실패 824건이다. [점수 개선 실험](../U50_SCORE_UPGRADE_20261108.md)

**2026-11-10 두 seed 평균 CE 확인 (CPU, 미채택):** 상위 100 후보에서 seed 42·seed 7 CE의 평균으로 C4의 CE 자리를 바꾼 결합은 2,778건(C4 2,769 대비 +0.225%p [−0.35, 0.8])이다. 대조인 seed 7 단독 교체는 2,790건(+0.525%p [−0.15, 1.2])이다. 모두 하한이 0 이하라 채택하지 않는다. [실험 기록](../../experiments/results_log.md)

**2026-11-11 API 상품 보강 연결부 준비 (호출 0회):** TA가 카탈로그 보강을 허용한다는 가정 아래 요청 생성·장부·전송 차단·수집·특징 생성을 `operations/api_enrichment.py`에 준비했다. 실제 카탈로그로 요청 250개(상품 200개씩)를 만들었고 전부 카탈로그와 계획만으로 재현된다. 전송은 계획 파일에서 꺼져 있고 장부는 0/980이다. DEV 효과 판정은 250회를 다 쓴 뒤에야 가능하다(DEV 후보가 상품 49,634개를 쓴다). [실행 안내](../API_RUNBOOK_20261111.md)

**2026-11-10 U50 오류 원인 분해 (CPU):** 순위 실패 824건 중 변형 혼동 7건, 단서 잘림 161건(적중과 같은 비율), 어휘 불일치 183건(적중 9.4% 대 순위 실패 22.2%, 후보 밖 59.4%), 세 조건 해당 없음 475건이다. 동일 후보 평가 경로는 U50 순위를 전부 재현했다. [실험 기록](../../experiments/results_log.md)

추가 4설정 중 같은 재사용 DEV에서 가장 높은 값은 `k1=1.8, b=0.75`의 **19.825% (793/4,000)**다. 원래 18.20% 기준선과 제출 CSV는 보존했다. 독립 확인·Kaggle 결과가 아니며 11/02 GPU 큐 입력은 원래 기준선이며, 11/05 실제 core는 Stage 1 BM25F로 다시 준비한 후보를 사용했다. 전체 비교는 [실험 기록](../../experiments/results_log.md)에 있다.

## 제출 준비

- [x] AWS GPU 전체 dense retrieval 완료. [core 종료 기록](../AWS_CORE_20261105.md)
- [x] AWS GPU LTR fine-tuning 1,000 update 완료, BM25F 융합 DEV 54.925%. 백업·Stopped 확인
- [x] S6, q256 C4, U50 제출 기록 확인. U50과 q256 C4의 로컬 CSV 및 회수 결과 검증
- [x] 보고서 필수 BM25·dense·LTR 세 파일의 로컬 형식·사본 해시 확인
- [ ] 필수 세 방법의 Kaggle 점수 확보
- [ ] 최종 프로젝트용 학번·Kaggle 팀 이름(User ID) 재확인 (이전 과제 배정으로 대체하지 않음)
- [x] 저장 점수부터 U50을 만드는 `scripts/replay_u50.sh`, 새 폴더 전체 test CSV 바이트 일치
- [ ] 재현 묶음과 학습 모델의 조교 접근 경로, 원본부터의 재학습 검증 범위 확정
- [x] core 실행에서 시드·결정성 설정과 실제 CUDA 환경 기록 확인 (최종 재학습·제출 검증은 별도)
- [x] 영문 보고서 초안과 파이프라인 그림
- [ ] 지정 템플릿 적용·사례 관찰 보완·8쪽 PDF 점검
- [x] 로컬 main 커밋 27개 (`a4a5334`, 2026-11-06 기준)
- [ ] 그 뒤 작업의 커밋: Kaggle cross-encoder·U50 결합 코드와 설정, 11-07 검수 수정, 11-08 실험 스크립트, 11-07–10 문서가 아직 커밋되지 않았다
- [x] TA 문의 초안 작성 ([초안](../TA_문의_초안.md), 미발송)
- [x] 사용자가 11-13 API 증강 문의 게시, 11-15 교수님 답변 수신: 상품 보강·합성 리뷰·관련 상황 추론·묶음 호출·코딩 도움 확인 ([원문](../LMS_QA_API_AUGMENTATION_20261115.md))
- [x] 11-17 전체 Q&A 직접 확인: train 상품 제외·감점은 학생 선택이나 train 정답 상품도 test 정답 가능 ([원문](../LMS_QA_BOARD_20261117.md#train-gold))
- [ ] 실제 API 실행 요청 뒤 시험 호출·검색 표현 생성·동일 후보 평가 진행 (전송 차단 유지). 과거 리뷰 노출 건은 확인한 Q&A에서 다뤄지지 않음

## 검증되지 않은 것

- 비공개 leaderboard 점수, U50 전체 신경망 재학습과 타 장비에서의 바이트 재현. 현재 Kaggle 제출의 학습 분할은 16,000/4,000이다.
- [다음 방향](../NEXT_DIRECTIONS_20261110.md)의 후보는 어느 것도 이득을 측정하지 않았다. 문서에는 관측·가정·첫 관문만 적었다.
- 이번 주 남은 Kaggle GPU 한도 (주 30시간, 11-07 09:00 KST에 초기화된 뒤 11-07–08 실행분 사용. 실제 잔여는 미확인)
- RTX PRO 6000 사용 가능 여부 (선택 자원, 미확인)
- 남은 AWS 사용 시간 (수업 접근 종료 2026-12-19 23:59 KST)

GPU 큐의 기본 2시간/10분 예비는 운영 설정이며 총 실험 예산·Kaggle 추론 제한이 아니다. 더 깊은 모델·넓은 파인튜닝·선택적 PRO 6000을 성능 기준으로 검토할 수 있다. [11월 2일 합의](08_decisions_and_handoff.md)를 유지한다.

11/02 증거는 당시 로컬 검증이며, 11/05 core는 실제 CUDA 실행·회수·종료 증거다. 최종 재학습과 제출 검증은 아직 별도다.
