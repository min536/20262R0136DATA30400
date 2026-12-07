# 후보 천장 점검과 stack 변형 (FP-10, 2026-12-01)

**판정 (사전 규칙): 통과하지 못했다. 저장된 점수로는 stack 여지 없음.** 변형 선택까지 nested로 한 결과는 2,895/4,000이다. M3+CSLS 2,879보다 +16이지만 paired bootstrap 95% 구간이 [−2, +33]질의라 하한이 0 아래다. test CSV는 만들지 않았다.

**천장이 주는 의미:** M3+CSLS에서 11–150위 정답은 769개, 후보 밖 정답은 352개다. 후보 밖 352개 가운데 1단계 BM25F 200개 안에 있는 것은 29개뿐이다. 따라서 후보를 1단계 풀 안에서 넓히는 쪽의 여지는 최대 +29다. 남은 여지는 순위 쪽(769개, 그중 11–20위 321개)이 크다. 다만 저장된 점수로 만든 stack 변형으로는 그 여지를 확실히 끌어내지 못했다. 그러려면 새 신호(새 점수)가 필요하다.

- 실행 범위: CPU만, 저장된 점수만 썼다. GPU·재학습(CE)·외부 API·Kaggle 제출·AWS·git commit은 하지 않았다.
- 코드: `operations/stack_ceiling_probe.py` (`fit` → `evaluate` → `candidate`)
- 산출: `runs/stack_ceiling_20261201/summary.json`, `fit.json`, `cache/*.npz`(점수 캐시 528MB, `runs/`는 git 제외)
- 아래에는 집계·경로·hash만 적는다. 개별 질의·상품 ID와 리뷰 원문은 적지 않는다.

## 0. 재현 (관문 통과)

| 확인 | 결과 |
|---|---|
| M3 5-fold refit DEV 순위 = `add_large_s7/dev_ranks.npz` | 4,000개 일치, hits@10 **2,853** |
| refit DEV OOF·fold별 test 점수 = `runs/hubness_rerank_20261129/scores.npz` | 배열 완전 일치 (best_iteration 21/89/72/75/79) |
| M3+CSLS nested (P1 격자 85개, P1 bank·fold·규칙) | **2,879**. fold 선택도 P1과 같다(fold 2만 k=10, 나머지 k=3·λ=0.35·중앙값) |
| 변형용 격자(변경 없음 + P1 CSLS 30개)로 M3를 다시 고름 | 2,879. 질의별로도 P1 기준과 같다(승/패 0/0) |

## A. 후보 천장 (DEV 4,000)

정답 순위 분포. 후보는 M3의 150개다. BM25F는 1단계 순위이며 150위 밖은 "후보 밖"으로 센다.

| 모델 | 1위 | 2–10위 | 11–20위 | 21–50위 | 51–150위 | 후보 밖 | hits@10 | 11–150위 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3+CSLS (nested) | 1,613 | 1,266 | 321 | 318 | 130 | 352 | 2,879 | 769 |
| M3 | 1,552 | 1,301 | 328 | 330 | 137 | 352 | 2,853 | 795 |
| CE large seed 7 단독 | 1,401 | 1,219 | 366 | 445 | 217 | 352 | 2,620 | 1,028 |
| BM25F (1단계, 상위 150) | 916 | 1,140 | 377 | 498 | 485 | 584 | 2,056 | 1,360 |

후보 수별 천장 (정답이 후보 안에 있는 질의 수):

| 후보 목록 | 100개 | 150개 | 200개 |
|---|---:|---:|---:|
| BM25F 1단계 순서 상위 k | 3,251 | 3,416 | 3,509 |
| 5단계 재순위 순서 상위 k (같은 200개 풀) | 3,456 | 3,505 | 3,509 |
| M3 후보 (5단계+dense 상위 100, +bi-encoder 추가 50) | 3,470 | **3,648** | — |
| M3 150개 ∪ BM25F 200개 | | | 3,677 (+29) |

**판단에 쓸 한 줄:** M3+CSLS 11–150위 정답 **769개** 대 후보 밖 정답 **352개**(그중 1단계 200개 안 29개).

## B. stack 변형 (결과 전에 고정)

- 공통: M3와 같은 5-fold, 같은 LightGBM 설정에서 출발했다. 각 변형 뒤에 CSLS를 다시 붙였다.
  - CSLS 격자는 "변경 없음" + P1 CSLS 30개다.
  - 선택은 P1 규칙을 따랐다. 4개 fold의 주 bank hits로 고르고 남은 fold에서 평가한다.
  - bank는 fold f의 DEV(OOF)와 그 fold ranker가 점수를 낸 test 19,858개다.
- 비교: M3+CSLS nested 2,879와 같은 질의로 대응 비교했다. paired bootstrap 2,000회, seed 0을 썼다.

| 변형 | 정의 | stack만 | +CSLS nested | 차이 | 95% 구간(질의) | 승/패 |
|---|---|---:|---:|---:|---|---|
| M3 | 기준 | 2,853 | 2,879 | — | — | — |
| s1 | 점수 특징 4개(ce·rr·dense·large)마다 질의 안 순위·z점수 추가 | 2,855 | 2,878 | −1 | [−22, +20] | 62/63 |
| s2 | stack seed 42–46 점수 평균 | 2,854 | 2,894 | +15 | [−2, +31] | 44/29 |
| s3 | 허브 통계를 특징으로 추가: leave-one-out top-3 평균, 다른 질의 top-10 등장 수 | **2,896** | 2,890 | +11 | [−10, +32] | 68/57 |
| s4 | 목적함수 rank_xendcg | 2,834 | 2,836 | −43 | [−69, −18] | 66/109 |

- 개별 변형의 구간은 참고용이다. 어느 것도 하한이 0을 넘지 않았다.
- s3은 stack만으로도 M3+CSLS 수준이다(2,896). 그 위에 CSLS를 더 붙이면 오르지 않는다(2,890). 허브 벌점과 같은 정보를 담기 때문으로 보인다.
- 설치된 다른 순위 학습기는 확인하지 않았다. xgboost는 설치되어 있지 않다. 새 패키지는 설치하지 않았다.

**변형 선택까지 nested (판정 기준):**

- outer fold마다 후보 5개(M3+CSLS, s1–s4+CSLS) 가운데 하나를 inner fold로 골랐다.
- inner 점수 = inner fold g마다 {f, g}를 뺀 fold로 CSLS 파라미터를 고르고 g에서 센 hits의 합이다.
- 고른 변형은 f를 뺀 fold로 고른 CSLS 파라미터로 outer fold f에서 평가했다.

| outer fold | 고른 변형 | outer hits | M3+CSLS |
|---|---|---:|---:|
| 0 | s2 | 577 | 570 |
| 1 | s2 | 578 | 576 |
| 2 | s3 | 591 | 589 |
| 3 | s2 | 583 | 581 |
| 4 | s2 | 566 | 563 |
| 합 | | **2,895** | 2,879 |

차이는 +16이다. 95% 구간 [−2, +33]이고 승/패는 53/37이다. **하한 ≤ 0이므로 통과하지 못했다.**

## 한계

- stack OOF 점수는 nested의 모든 층에서 다시 쓴다(P1과 같은 방식). fold g의 stack 모델은 outer fold f의 라벨로 학습되었다.
- s3의 학습 행 허브 특징은 fold g ranker 점수로 만든다. 그 ranker는 fold f 라벨을 본 모델이라 2차 누출이 약하게 있을 수 있다. 판정이 통과하지 못했으므로 결론의 방향은 바뀌지 않는다.
- s2의 +15, s3의 stack 단독 +43(M3 stack 대비)은 재사용 DEV에서의 점추정이다. 독립 확인이 아니다.
- 상태 문서(STATUS·results_log·README) 반영은 하지 않았다. 나중에 따로 한다.

## 재현

```
PYTHONPATH=src .venv-rerank/bin/python operations/stack_ceiling_probe.py fit        # 약 114초 (M3 재현 + 변형 4개 적합)
PYTHONPATH=src .venv-rerank/bin/python operations/stack_ceiling_probe.py evaluate   # 약 212초
PYTHONPATH=src .venv-rerank/bin/python operations/stack_ceiling_probe.py candidate  # 통과하지 않아 CSV 없음
```

- 코드 SHA `874bd852…`(`summary.json`의 `operation_sha256`)
- 캐시 SHA는 `fit.json`의 `cache_sha256`, 입력 SHA는 `inputs_sha256`에 있다.
- `summary.json` SHA `94695bbb3e16d530…`
