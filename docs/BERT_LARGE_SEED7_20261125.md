# BERT-large seed 7 회수·판정과 test 채점 · 2026-11-25

## 결론

11-18에 시작한 `reviewmatch-cm-l2-20261118`은 이미 완료되어 있었다. 11-25에 결과를 회수해 사전 지정한 주 비교를 실행했고, **U50 + seed-7 large 점수·순위·간격**이 관문을 통과했다. [현재 계획](STATUS_AND_PLAN_20261117.md)의 M2를 통과한 후보로 11-28에 M3 test 채점·CSV 검증까지 완료했다.

기존 제출 U50은 그대로 보존한다. 새 구성의 Kaggle 점수는 아직 없고, 이번 관문은 여러 번 재사용한 DEV에서의 선택이다. 통계 구간의 하한이 매우 작으므로 독립 검증이나 확실한 일반화 개선으로 표현하지 않는다.

## 같은 후보·fold에서의 결과

모두 DEV 4,000개, 질의별 동일한 150개 후보, 동일한 5개 fold와 랭커 설정을 사용했다. 기준 U50은 2,824/4,000(70.600%)이며 매 비교에서 4,000개 기존 순위를 전부 재현했다.

| 비교 | 적중 / 4,000 | R@10 | U50 대비 승/패 | 차이의 95% 구간 (%p) | 판정 |
|---|---:|---:|---:|---|---|
| **주 비교: add_large_s7** | **2,853** | **71.325%** | **120 / 91** | **[+0.025, +1.450]** | **사전 기준 통과; test 대상** |
| large seed 7로 기존 CE를 교체 | 2,832 | 70.800% | 149 / 141 | [−0.650, +1.050] | 진단 전용 |
| base·large seed 7의 z-score 평균 특징 | 2,844 | 71.100% | 104 / 84 | [−0.175, +1.175] | 진단 전용 |
| large 두 seed를 함께 특징으로 추가 | 2,848 | 71.200% | 122 / 98 | [−0.125, +1.350] | 진단 전용 |

주 비교의 순이득은 **29개(+0.725%p)**다. fold별 순이득은 `−1, +6, +2, +17, +5`이며, fold 3의 비중이 여전히 크다. seed 42 특징 추가도 2,853개였지만 당시 승/패는 124/95, 하한은 0이어서 미통과였다. 총 적중 수가 같아도 U50과 다른 판정이 난 질의 수가 달라 구간은 달라진다.

### 사전 기준과 bootstrap 설정

- 채택 대상과 기준은 [seed-7 설정](../configs/kaggle_ce_q256_large_seed7.json)의 `evaluation.adoption`에 11-18 고정되어 있다. `add_large_s7`만 선택 대상이고, paired bootstrap 10,000회·seed 42·95% 하한 > 0이다.
- 공용 `experiments/u50_feature_eval.json`은 실제로 30,000회를 기본값으로 사용한다. seed-7 결과를 적합하기 전에 사전 기준에 맞춘 사본 `runs/ce_large_seed7_closeout_20261125/u50_feature_eval_seed7_fixed.json`을 만들었고, `selection.resamples`만 10,000으로 바꿨다. 모든 seed-7 특징 비교에 같은 사본을 썼다.
- seed 42 특징 추가의 저장된 `summary.json`도 실제로 30,000회였다. 결과 기록의 “10,000회” 표기를 정정했다. 기존 결과나 구간은 재계산하지 않았다.
- 이득이 작고 재사용 DEV이므로 통과는 계획상의 test 채점 진행 조건이다. 공개·비공개 점수 향상을 뜻하지 않는다.

## 회수와 백업

| 항목 | 확인 |
|---|---|
| 원래 실행 | `min536/reviewmatch-cm-l2-20261118`, `KernelWorkerStatus.COMPLETE` |
| 종료 시각 | 원래 로그 기준 11-18 19:57 KST |
| 학습·DEV 채점 | train/base/extra 종료 코드 모두 0, 2,000 update |
| 원래 세션 시간 | 29,018.9초(8.06시간), 이 중 학습 19,308.0초 |
| 결과 압축본 | 3,043,319 bytes, SHA-256 `d95dea6d1405d794ea66a760844223ceb40d818fa5b4118c901e59017d8bf707` |
| 최종 체크포인트 | 4,022,285,313 bytes, SHA-256 `4067683b24e52057f8ba34df47407c52067a285ffe77033bbe6aee042c6f28e2` |
| 장비·정밀도 | T4 15,360 MiB 두 개, fp16 |

결과는 `runs/kaggle_cm_l2_20261118_retrieved`에 있고, 체크포인트는 `runs/ce_large_seed7_closeout_20261125/checkpoint_backup`에 별도 보존했다. 압축본·최종 체크포인트·소스·입력 바인딩을 대조했다. 원래 Kaggle 출력도 유지한다.

집계 근거는 [evidence JSON](../experiments/evidence/bert_large_seed7_20261125.json)에 보존했다. 로컬 상세 경로:

- 주 비교: `runs/ce_large_ensemble_s7_20261125/add_large_s7/{summary.json,dev_ranks.npz}`
- 나머지 특징 비교: `runs/ce_large_ensemble_s7_20261125/{meanz_bl_s7,add_both}`
- 단독 교체: `runs/stage6_bert_large_seed7_20261125/compare_u50.json`
- 회수 영수증: `runs/ce_large_seed7_closeout_20261125/recovery.json`

## M3: test만 채점

11-25 사용자 요청 “계획 문서 확인하고 다음 작업”에 따라, M2 통과 시 M3로 이동하는 기존 순서를 진행한다. 새 학습·LLM API 전송·Kaggle 제출·Git push는 하지 않는다.

- 기존 학습 체크포인트와 비공개 Kaggle 입력 두 개를 연결한다. 새 데이터셋 업로드는 없다.
- test 19,858개 × 기존 후보 150개 = **2,978,700쌍**만 large로 채점한다. 기존 base 점수는 재사용한다.
- T4 두 개에 후보 열을 80개 / 70개로 나눈다. seed-7 DEV 실측 52.3 / 43.6 pairs/s를 적용한 예상은 각각 30,376 / 30,367초, 약 8.4시간이다. 준비·입출력과 실제 test 길이 차이를 포함해 **8–10시간 추정**이며 실측 완료 시간이 아니다.
- 512쌍 배치, 길이 정렬, 다음 배치 준비, 메모리 부족 시 배치 분할, 질의 256개 단위 저장을 기존 채점 함수 그대로 사용한다.
- 시작할 때 GPU별 32쌍(총 64쌍)의 DEV 표본을 원래 캐시와 대조한다. 허용 오차를 넘으면 전체 test 채점을 진행하지 않는다. DEV 전체 재채점은 없다.
- 내부 종료 기준은 시작 후 39,600초(11시간), Kaggle 요청 제한은 42,000초다. 실패·시간 초과 시 부분 점수와 로그를 묶고 종료하며 새 GPU 세션을 자동 재시작하지 않는다.
- 완료 결과는 소형 압축본과 SHA-256으로 회수한다. 두 분할의 체크포인트·토큰·소스·질의·후보 열·점수 파일 해시를 확인한 뒤 동일한 DEV 랭커 5개를 평균해 CSV를 만든다.

### 실행 전 검증

1. 실제 test 19,858 × 150의 순서·고유 후보·분할 복원 확인.
2. 합성 토큰 1,050쌍으로 한 번에 채점한 결과와 80/70 분할 결과가 정확히 일치. 캐시 재사용 시 모델 호출 없음, 다른 캐시 identity는 거부.
3. 기존 U50 DEV 순위 4,000개와 새 후보 DEV 순위 4,000개를 재적합하여 모두 일치 확인. 새 후보 fold별 best iteration은 `21, 89, 72, 75, 79`.
4. 같은 test 생성 경로로 기존 U50 CSV를 재현: 19,858행·11열, SHA-256 `93c5b55db06262f7753716bbff4fa001b1c7b70f688c5d1cdd87895f5f4b1aad` 일치(27.7초).

CPU 검증은 GPU 정밀도나 실제 large test 점수를 검증한 것이 아니다. 실행 시작 시 표본 대조와 실제 처리량 확인이 별도로 남아 있다.

### 경로와 회수 명령

- 실행 묶음: v1 `dist/kaggle_large_seed7_test_20261125`, 완료한 v2 `dist/kaggle_large_seed7_test_mountfix_20261126`
- Kaggle: `min536/reviewmatch-large-seed7-test-20261125`
- 실행 기록: 묶음의 `launch.json`, `watch_status.json`, `recovery.json`
- 원격 실행 코드: [kaggle_large_test_session.py](../operations/kaggle_large_test_session.py)
- 준비·회수·CSV 도구: [large_seed7_test.py](../operations/large_seed7_test.py)
- 최종 CSV 경로: `runs/u50_large_seed7_test_20261125/test_predictions.csv`

```bash
PYTHONPATH=src .venv-rerank/bin/python operations/large_seed7_test.py recover --dist dist/kaggle_large_seed7_test_mountfix_20261126
```

회수 명령은 원격 완료 뒤 실행한다. CSV 생성은 채점 완료·전체 provenance 대조·기존 DEV 순위 재현·ID/행/열 검사를 통과해야 완료로 기록한다. 원격 실행의 실제 상태는 아래에 갱신한다.

### 실행 상태

**11-26 확인 결과.** 11-25 15:01 KST에 요청한 v1은 `ERROR`로 종료됐다. 로컬 감시가 15:18 KST에 오류를 기록했고 11-26에 원격 상태·로그·출력 목록을 다시 확인했다. 스크립트 시작 6.01초에 `Expected one immutable seed-7 overlay`가 발생했다. DEV 표본 대조와 test 채점 모두 시작 전이었다. test 0 / 2,978,700쌍, 출력 파일 0개, CSV 미생성이다. 이 구성의 DEV는 2,853/4,000이고 Kaggle 리더보드에는 미제출이다.

v1은 `reviewmatch_ce_masking_overlay.tar`만 찾았다. 연결된 Kaggle 데이터셋은 `ce_masking_overlay/` 아래에 풀린 131개 파일을 제공했다. 원격 파일 목록은 로컬 압축본 내용과 일치했고, 내려받은 `OVERLAY.json`의 SHA-256도 고정된 계획과 같았다. 11-18 학습 로그에도 같은 폴더를 사용한 기록이 있다. v1 감시는 오류를 기록하고 종료했다.

11-26에는 입력을 찾는 코드를 수정했다. 동일한 폴더 구조에서 v1 오류를 재현한 뒤 새 묶음으로 압축본·풀린 폴더 모두 검사했다. 목록에 등록된 130개 파일의 해시, 모델·토큰·소스, test 19,858개 × 후보 150개의 순서가 일치했다. 별도 사본의 파일 하나를 변경했을 때는 검사가 이를 거부했다. 수정본은 `dist/kaggle_large_seed7_test_mountfix_20261126`에 있고 실행 계획 파일은 v1과 바이트 단위로 같다. 검증 범위는 로컬 입력 준비까지이며 이번 확인에서 추가 GPU 실행은 0회다. [집계 근거](../experiments/evidence/bert_large_seed7_20261125.json)

**11-27 수정본 실행.** 14:08 KST에 수정본으로 커널 version 2를 한 번 요청했다(`launch.json`, worker SHA-256 `e95310b0…0c0f`, 계획 `7d4965ed…f1`). 비공개·T4·입력 2개와 학습 커널 출력 연결은 `remote_verification.json`에서 확인했다. 14:24에 수정본 `--dist`로 감시를 시작했다(PID 57859, 5분 간격, 완료 시 자동 회수·CSV 생성, 재실행 없음). 14:26 기준 상태 `RUNNING`, GPU 사용량 0.28h / 잔여 29.72h. 실행 중에는 Kaggle 로그가 비어 있어(1 byte) DEV 표본 대조와 test 처리 건수는 완료 후 로그로 확인한다. test 점수·CSV는 아직 없다.

**11-28 v2 회수 및 CSV 검증 완료.** 커널 v2 요청 2026-11-27 14:08:37, CSV 완성 2026-11-28 18:50:33 (KST). 요청부터 CSV 기록까지 28시간 41분 56초, Kaggle 세션 36,429.5초, 로컬 CSV 생성 절차 25.7초. 로컬 감시는 11-27 23:32에 상태 조회 12회 연속 실패로 종료됐다. 원격에서 완료한 v2를 수동 회수했다.

완료 로그 67.35초에 토큰·모델·준비 입력 해시 검증을 확인했다. overlay 오류와 DEV 표본 대조 오류는 없었다. 두 GPU 종료 코드는 [0, 0]이고 추가 학습은 0회였다. 기존 base test 점수 캐시 3개의 SHA-256도 대조했다. 회수한 압축본 SHA-256 `aa19577848f04bff23d3c32eff31f5531b2d6924c11949998bd5f569576d1fdf`가 원격 체크섬 및 회수 기록과 일치했다.

| GPU | 후보 열 | 첫 test 진행 로그 | 전체 test 처리 | DEV 32쌍 최대 절대오차 |
|---|---|---|---|---:|
| 0 | [0, 80) | 256질의 · 20,480쌍 · 610.04초 · 44.82쌍/초 | 1,588,640쌍 · 36,316.2초 · 43.74쌍/초 | 0 |
| 1 | [80, 150) | 256질의 · 17,920쌍 · 550.04초 · 44.26쌍/초 | 1,390,060쌍 · 32,109.3초 · 43.29쌍/초 | 0 |

첫 기록의 시간은 Kaggle 로그 시작 기준이며, 전체 처리량은 GPU별 점수 manifest의 채점 시간 기준이다. 채점한 2,978,700쌍은 모두 유한하며 두 점수 파일의 SHA-256이 각각 manifest와 일치했다. 기존·새 후보의 DEV 순위 4,000개씩을 재현했다. 새 후보 적중은 2,853/4,000(71.325%), fold별 최적 반복은 21, 89, 72, 75, 79다.

원본 `runs/u50_large_seed7_test_20261125/test_predictions.csv`, 학번 사본 `submissions/candidates_20261127/u50_large_seed7/2024320196_final.csv`. 새 프로세스에서 전체 19,858행·11열, 배포 질의 순서와 행별 고유 카탈로그 ID 10개를 확인했다. 원본과 보존 사본의 SHA-256은 `1a4c8f98462f8eda1ecad161b32e09ac630894533a11477ff100b06ca27a759d`이다. 기존 U50 제출본 SHA-256도 `93c5b55db06262f7753716bbff4fa001b1c7b70f688c5d1cdd87895f5f4b1aad`로 기존 값과 일치한다. 기존 U50과 test 1위 일치율은 69.69%, 상위 10개 평균 겹침은 8.0564개다. 리더보드 미제출.
