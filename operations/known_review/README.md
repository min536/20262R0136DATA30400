# B 후보 CPU 재현

## 12월 7일 이후 새 후보의 기준

새 후보에서는 test 정답 중 train 상품의 비율을 추정해 학습·검증 조건이나 점수 가중치를 정하는 방법을 제외한다. 상품이 train 정답 목록에 있다는 사실만으로 주는 가감점도 제외한다.

CSLS는 DEV에서 비교할 수 있는 순위 조정 방법으로 둔다. 현재 구현은 같은 상품이 다른 질의에서도 높은 점수를 받는 정도를 구해 그 상품의 점수를 낮춘다. 입력은 후보 상품 ID와 모델 점수이며, test 추론 시 다른 test 질의의 점수도 함께 사용한다. 사용 여부와 설정은 DEV에서 정한다. 배포 PDF 2쪽·5쪽을 근거로 한 프로젝트 판단이며 CSLS에 대한 개별 승인 답변은 확인되지 않았다.

리뷰 계절성은 아직 실험 전이다. train 리뷰의 작성 월로 상품 또는 상품군의 계절 경향을 계산한다. 예를 들어 서로 다른 해의 12월 리뷰도 같은 계절의 관측으로 센다. 상품당 관측이 적고 작성일과 구매일은 다를 수 있으므로, DEV에서 같은 후보와 분할을 사용해 이 특징 한 열의 효과를 비교한다.

아래 명령은 이전 B 후보와 9열 실험을 재현하는 용도다. 기존 `runs/known_review_timegap_no_prior_20261207` CSV는 test 전용 추가점만 0으로 둔 사본이다. DEV에서 학습한 train 등장 여부 계수와 최종 CSLS는 둘 다 적용돼 있다.

## 이전 B 후보 재현 절차

프로젝트 루트에서 실행한다. Python 패키지 버전은 이번 재현 환경의 NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.9.1이다. 먼저 배포 데이터와 기존 모델의 로컬 중간 산출물을 준비한다.

- `../project_release`와 `runs/bm25_baseline_20261028`의 고정 분할
- `runs/eval_p4_ranker_precheck_20261205/base23_inner5_seed42.npz`
- `runs/u50_eval_validation_20261110/baseline/u50_dev.npz`
- `runs/p3c_extra_diag_20261202/{dev,test}_extra50_rows.npy`
- `runs/stack_ceiling_20261201/cache/base.npz`의 test 후보와 fold_of
- `runs/sub_base23_inner5_20261206/2024320196_final.csv`

빈 출력 폴더 하나를 생성한다. c50은 c49를 import하면서 실행한다. c51은 추가 진단이다. 로그에는 로컬 집계가 기록된다.

```sh
set -eu
export KNOWN_REVIEW_RUN="runs/known_review_$(date +%Y%m%d_%H%M%S)"
mkdir "$KNOWN_REVIEW_RUN"
py=.venv-rerank/bin/python
src=operations/known_review
"$py" "$src/c40_overlap_diag.py" > "$KNOWN_REVIEW_RUN/c40.log"
"$py" "$src/c50_checks_and_candidates.py" > "$KNOWN_REVIEW_RUN/c50.log"
"$py" "$src/verify_replay.py" "$KNOWN_REVIEW_RUN" > "$KNOWN_REVIEW_RUN/replay_check.json"
"$py" "$src/c51_prior_mechanism.py" > "$KNOWN_REVIEW_RUN/c51.log"
```

B 후보는 출력 폴더의 `cands/cand_B_known_prior_csls.csv`다. 검증기는 DEV 적중 수·짝지은 비교 결과·제출 CSV의 SHA-256을 대조한다. 새 clone에서는 위 선행 산출물도 별도로 복원해야 한다.

## 최근접 작성 시각 한 열 비교

위 기준선 검증 후, 같은 프로젝트 루트에서 새 출력 디렉터리 이름으로 실행한다.

```sh
"$py" "$src/time_gap.py" "$KNOWN_REVIEW_RUN" "${KNOWN_REVIEW_RUN}_timegap"
```

각 질의 리뷰의 작성 시각에서 가장 가까운 후보 리뷰까지의 거리를 연 단위로 구하고, 질의 리뷰들에 걸친 거리 중앙값에 `-log(0.1 + 거리)`를 적용한다. 아는 후보 안에서 표준화한 값 한 열을 추가한다. 같은 8열 기준선에 대해 새 열·순열 열·잡음 열을 각각 비교한다. 주 실험은 S1 seed 42를 쓴다. CSLS 전후 두 비교에서 각각 paired bootstrap 95% 하한이 양수면 test CSV를 만들고 형식을 검증한다. 하나라도 하한이 −10~+10건이면 S1 seed 43으로 기준선·후보·대조군을 다시 계산한다. 결과와 충실도 점검은 새 폴더의 `summary.json`에 기록한다.
