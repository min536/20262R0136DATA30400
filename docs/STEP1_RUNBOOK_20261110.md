# 1단계 실행 안내 (2026-11-10 갱신)

[다음 방향](NEXT_DIRECTIONS_20261110.md) 1단계의 동일 후보 평가 경로와 오류 원인 분해의 코드와 실행 방법이다. 동일 후보 평가 경로는 실제 DEV 검증까지 완료했다. 오류 원인 분해도 2026-11-10에 실행을 마쳤다(4.6초, `runs/u50_error_decomposition_20261110/`). 결과와 해석은 [다음 방향](NEXT_DIRECTIONS_20261110.md)의 후보 3 절과 [실험 결과 기록](../experiments/results_log.md)에 있다.

| 확인한 것 | 확인하지 않은 것 |
|---|---|
| 동일 후보 평가의 실제 DEV U50 재현 및 특징 비교 경로 | 분해에서 나온 특징의 U50 대비 비교 (2단계) |
| 오류 분해의 실제 DEV 실행. 결과별 건수가 기록과 일치하고, 잘리지 않은 1,125개 질의에서 단서 잘림 오판 0건 | 개별 사례 열람 (하지 않았다) |

## 동일 후보 평가 경로 검증 완료

2026-11-10에 사용자 요청 범위인 평가 경로만 CPU로 검증했다. 저장된 신경망 점수에서 LightGBM 랭커를 같은 fold로 다시 학습했다.

- U50 재현은 10.3초였고 DEV 4,000개 질의의 순위가 기존 기록과 전부 일치했다. 적중 2,824, 후보 안 순위 실패 824, 후보 밖 352건이다.
- 비교 경로는 상수 특징 하나와 전부 NaN인 특징 하나를 추가해 검증했다. 18.5초가 걸렸으며 모든 순위가 같고 승 0·패 0, 95% 구간 [0, 0], 채택 False였다. 이 실행은 평가 코드 검증이다.
- fold별 적중은 565 / 561 / 581 / 562 / 555건이다. 열람 fold 출력 검증용으로 0·1을 지정해 1,600건과 나머지 2,400건의 집계가 전체와 일치함을 확인했다. 이 지정은 실제 사례 열람 기록이 아니다.
- 입력 점검 13개가 통과했다. 질의·후보 순서 불일치, 배열 크기 오류, 무한대, 잘못된 특징 이름·차원, 빈 특징, 결과 저장 키와 충돌하는 실험 ID를 거부하고 NaN은 허용한다.
- 합성 예측에서 승 2·패 1의 집계와 fold 합계를 따로 확인했다.
- 결과는 `runs/u50_eval_validation_20261110/`에 보존했다. [집계 검증 기록](../experiments/evidence/u50_feature_eval_validation_20261110.json)에 실행 시간, 순위 일치, 입력 검사, 코드·계획·결과 해시를 기록했다.

U50 재현만 별도로 실행하려면 아직 존재하지 않는 출력 폴더를 지정한다.

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONHASHSEED=42 .venv-rerank/bin/python operations/u50_feature_eval.py baseline --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --plan experiments/u50_feature_eval.json --output runs/<새 폴더>/baseline
```

## 한 번에 실행

프로젝트 폴더에서 아래 한 줄을 실행한다. 저장된 점수만 읽는 CPU 작업이며 학습, test 출력, 제출, 외부 전송이 없다.

```bash
bash operations/run_step1.sh
```

자체 점검 → U50 재현 → 오류 분해 순서로 돌고 `runs/step1_<날짜_시각>/`에 결과를 쓴다. 예상 시간은 합쳐서 몇 분이지만 재지 않은 추정이다. U50 재현은 11-08에 약 1분이었다.

## 단계별 확인

| 단계 | 정상일 때 보이는 것 | 다르면 |
|---|---|---|
| 1. 자체 점검 | `self-test passed` | 멈춘다. 코드 문제다 |
| 2. U50 재현 | `U50 reproduced: 2824/4000 hits@10, outcomes {'hit': 2824, 'rank_fail': 824, 'outside': 352}` | 스크립트가 오류로 멈춘다. 저장 점수나 소스가 11-07과 다르다는 뜻이므로 분해로 넘어가지 않는다 |
| 3. 오류 분해 | 결과별 건수, 범주표, `Checks:` 한 줄 | 아래 "점검 값" 참고 |

## 오류 분해가 재는 것

기준은 실행 전에 [계획 파일](../experiments/u50_error_decomposition.json)에 고정했다. 같은 측정을 적중 2,824건에도 그대로 적용해 대조한다.

| 범주 (배정 우선순위 순) | 판정 기준 |
|---|---|
| 변형 혼동 | U50 top-10에 정답과 store가 같고 제목 토큰 Jaccard 0.6 이상인 상품이 2개 이상 |
| 단서 잘림 | 정답 제목의 구별 단어(카탈로그 제목의 1% 미만에만 나오는 단어) 중 리뷰에 있는 것의 33% 이상이 256토큰 리뷰 창 밖 |
| 어휘 불일치 | 리뷰가 담은 정답 제목 토큰 비율이 25% 미만 (11-07의 겹침 정의와 같다) |
| 단서가 입력에 있는데 밀림 | 위 셋에 해당하지 않는 순위 실패 |
| 후보 밖 | 정답이 150개 후보에 없음. 위 측정값은 따로 집계한다 |

## 결과 읽는 법

- **적중과의 차이를 먼저 본다.** `summary.json`의 각 범주에 `rank_fail_share_minus_hit_share`가 있다. 순위 실패에서의 비율이 적중에서의 비율과 비슷하면 그 조건은 실패를 설명하지 못한다.
- **두 표를 구분한다.** `exclusive`는 우선순위대로 하나씩만 배정한 표이고, `flags`는 겹침을 허용한 표다. 우선순위가 결과를 바꾸는지는 `flags`로 확인한다.
- **임계값 민감도**: `sensitivity_variant_confusion`에 Jaccard 0.5·0.6·0.7과 최소 개수 1·2·3의 조합이 있다. 주 기준은 0.6과 2개이고 나머지는 참고용이다.
- **fold별 건수**: `rank_fail_by_fold`가 있다. 사례를 직접 열어 볼 때는 일부 fold로 범위를 정해 두고, 특징 비교에서 그 fold를 `--inspected-folds`로 넘긴다.

### 점검 값

| `Checks`의 항목 | 기대 | 의미 |
|---|---|---|
| `outcomes_match_u50_record` | `True` | 2,824 / 824 / 352와 일치 |
| `window_not_full_but_cue_counted_lost` | 0에 가까움 | 잘리지 않은 질의인데 단서가 창 밖으로 세어진 건수. 단어 복원의 오차다 |
| `window_not_full_but_review_word_missing` | 0에 가까움 | 같은 오차를 리뷰 전체 단어로 본 값 |
| `queries_with_unknown_piece_in_window` | 참고 | 사전에 없어 복원할 수 없는 조각이 있는 질의 수 |

단서 잘림은 토큰 캐시의 WordPiece를 단어로 되붙여 판정한다. 위 두 오차 값이 수십 건 이상이면 단서 잘림 건수는 그만큼 부풀려진 것으로 읽는다.

## 범주가 크면 향하는 곳

| 큰 범주 | 다음 작업 |
|---|---|
| 변형 혼동 | 구별 단서 특징(2단계). 리뷰에 단서가 없으면 고칠 수 없는 몫으로 기록 |
| 단서 잘림 | 입력 구성(리뷰 창, 길이) |
| 어휘 불일치, 후보 밖 | bi-encoder, TA 허용 시 API 상품 보강 |
| 단서가 입력에 있는데 밀림 | cross-encoder backbone |

## 특징 비교 (2단계에서 쓴다)

분해에서 나온 특징을 U50의 8특징 뒤에 붙여 같은 후보·fold에서 비교하는 명령이다. 지금은 넣을 특징 파일이 없으므로 실행 대상이 아니다.

```bash
PYTHONPATH=src PYTHONHASHSEED=42 OMP_NUM_THREADS=4 .venv-rerank/bin/python operations/u50_feature_eval.py compare --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --plan experiments/u50_feature_eval.json --features runs/<특징파일>.npz --id <이름> --inspected-folds 0 1 --output runs/<새 폴더>
```

- 특징 파일(`.npz`)의 키: `query_ids`(DEV 순서), `candidates`(U50의 150개와 같은 카탈로그 위치), `features`(질의 × 150 × k, 없는 값은 NaN), `names`(k개 문자열의 1차원 배열). k는 1 이상이며 이름은 Python 식별자 형식으로 중복 없이 지정한다.
- 실험 `--id`에는 `U50_stack`, `query_ids`, `fold_of`, `file`을 사용할 수 없다. 결과 저장 키와 충돌하기 때문이다.
- `candidates`와 `query_ids`는 2단계 출력 `baseline/u50_dev.npz`에서 그대로 가져온다.
- 출력은 적중 수, 승·패, 95% 구간(30,000회, seed 42), fold별 건수, 살펴본 fold와 나머지 fold의 건수다. 하한이 0보다 클 때만 통과다.

## 주의

- 출력 폴더는 매번 새로 만든다. 같은 이름이 있으면 멈춘다.
- 결과 파일은 건수·비율·질의 ID·해시만 담는다. 리뷰 본문과 토큰 ID는 쓰지 않는다. `per_query.npz`는 `runs/` 아래에 두며 Git에 올라가지 않는다.
- DEV는 재사용 세트다. 실패 사례를 보고 만든 특징을 같은 DEV로 재면 낙관적으로 나온다.
- 건수는 조건과 실패의 연관을 보여 줄 뿐 원인을 증명하지 않는다.

## 관련 파일

| 파일 | 역할 |
|---|---|
| `operations/run_step1.sh` | 세 단계를 차례로 실행 |
| `operations/u50_feature_eval.py` | U50 재현(`baseline`), 특징 비교(`compare`) |
| `operations/u50_error_decomposition.py` | 오류 분해(`run`), 자체 점검(`self-test`) |
| `experiments/u50_feature_eval.json` | 평가 경로의 기준 실행과 채택 규칙 |
| `experiments/u50_error_decomposition.json` | 분해의 임계값·정의·우선순위 |
