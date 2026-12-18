# 16. 안티그래비티 인계 · AWS G1 단일 ZIP

> 프로젝트 루트에서 AGENTS.md와 이 문서를 읽고 수업 AWS의 G1을 맡아 줘. 먼저 현재 비용 사용률·시각·예상 소요를 보고하고 해당 세션의 승인을 확인해. 1절에 지정한 ZIP 한 개만 전송하고 원격 SHA-256을 확인해. 승인받은 범위가 업로드까지면 3절에서 멈추고 상태를 알려 줘. 실행까지 승인받았다면 4~5절대로 DEV만 처리하고 결과 ZIP·해시와 Stopped 확인을 남겨 줘. 추가 GPU 작업이나 제출은 하지 마.

**현재 상태**는 로컬 준비 완료다. AWS 예산, 노트북 상태, GPU 및 중지 권한은 이번 준비 중 조회하지 않았다. 기존 [15번 인계서](15_claude_handoff_20261218.md)의 G1 행 번호 전용 묶음을 수업 AWS에서 독립 실행할 수 있게 확장했다. 무관한 세션이 동작 중이면 그 세션을 중지하거나 여기에 다른 작업을 얹지 않는다.

## 1. 전송 대상과 예상 비용

**전송 허용 파일은 아래 절대 경로 하나다.** ZIP 내용은 비공개다. 모델·토큰을 열어 대화창에 붙이지 않는다. 기존 `rrf_rows.zip`, 다른 실행 폴더, 바탕화면 파일, 대화나 저장소 전체, 이 인계서, 감시기 파일은 전송하지 않는다.

```text
/Users/handongmin/Desktop/KU 26-2R/# CLASS/BIG_DATA/final_project/runs/g1_aws_rrf_20261218_eD9mKQVK/G1_AWS_DEV.zip
```

- 파일 크기 **602,079,881바이트**(약 574.2 MiB). SHA-256 `f724b8c95e840c74289f7d69cb1d0c9c5c196c8e58330c408dd47e3e6eca4774`.
- [18개 파일 목록과 각 해시](../../runs/g1_aws_rrf_20261218_eD9mKQVK/manifest.json) · [로컬 검증 기록](../../runs/g1_aws_rrf_20261218_eD9mKQVK/RESULTS.md) · [실험 계획](../../runs/g1_aws_rrf_20261218_eD9mKQVK/protocol.md). 이 프로젝트에서 학습한 P3-A step 2000 자체 가중치가 대부분을 차지한다. 기존 개인 볼륨에 해당 파일이 있다고 가정하지 않는다. 07의 비공개 실행 경계와 03의 5.2절에서 사용자가 확인한 정상 학습 계열을 따른다. 기존 검산용 점수 64개와 토큰은 포함한다. 원문 JSON, 정답, test, 계정 파일은 포함하지 않는다.
- 대상은 수업 콘솔의 **us-east-1 / ku-bda-07 / ml.g6.2xlarge**다. 수업 대시보드의 금액·한도·사용률·KST 시각과 노트북 이름·상태를 확인해 사용자에게 먼저 보고한다. 로컬 기본 AWS CLI를 사용하지 않는다. 승인 범위에 부팅·업로드·실행·회수·종료 중 어디까지 포함되는지 확인한다. 촉박하면 업로드만 하고 장시간 대기하지 않는다.
- 종전 T4 한 장에서 20만 쌍을 4,586.4초에 채점했다. 동일 처리량이면 76,500쌍은 약 29분이다. L4 실측은 이번에 하지 않았다. 부팅·감시기 5~10분, 전송 10~25분(과거 유사 크기 약 16분), 설정·검산 3~5분, 추론 30~40분, 회수·종료 5~10분으로 **약 55~90분**을 계획한다. 아래 감시기는 Start 요청 90분 뒤 중지를 요청한다. 마지막 10분을 회수에 남긴다. 중지 권한 거절이나 상태 전환 지연은 별도 위험이다.
- [업로드 규칙과 이전 장애](12_aws_upload_solution_20261218.md)를 따른다. 가용 시간·예산이 부족하거나 승인 시한이 이 절차와 맞지 않으면 세션을 시작하지 않는다.

로컬에서 프로젝트 루트 기준으로 전송 직전 확인한다.

```bash
(cd 'runs/g1_aws_rrf_20261218_eD9mKQVK' && printf '%s  %s\n' 'f724b8c95e840c74289f7d69cb1d0c9c5c196c8e58330c408dd47e3e6eca4774' G1_AWS_DEV.zip | shasum -a 256 -c -)
```

## 2. 시작 직후 감시기부터 등록

실제 시작 승인이 있을 때만 수행한다. 승인된 담당자가 Start를 누르기 직전 `date +%s`로 10자리 초를 기록한다. 수업 콘솔에 중지 시각 알림을 병행한다. InService 직후 같은 노트북 JupyterLab 터미널에서 실행한다. **Start 15분 안, InService 확인 5분 안**에 감시기가 등록되지 않으면 콘솔에서 즉시 중지한다. [원본 셸](../../runs/g1_aws_rrf_20261218_eD9mKQVK/arm_stop.sh)과 동일한 아래 본문을 터미널 명령으로 사용한다. 스크립트 파일을 업로드할 필요가 없다.

```bash
read -r -p 'Start request epoch (UTC seconds): ' G1_START
bash -s -- "$G1_START" <<'G1_WATCHDOG_SCRIPT'
#!/usr/bin/env bash
# Run in the target private notebook terminal BEFORE the upload, with the launch-request UTC epoch.
set -euo pipefail
umask 077
start=${1:?Pass the recorded notebook start-request epoch}
[[ $start =~ ^[0-9]{10}$ ]]
now=$(date +%s)
(( start <= now && now < start + 15*60 ))
# Use only the attached notebook role.
unset AWS_PROFILE AWS_DEFAULT_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_SECURITY_TOKEN
unset AWS_WEB_IDENTITY_TOKEN_FILE AWS_ROLE_ARN AWS_CONTAINER_CREDENTIALS_FULL_URI AWS_CONTAINER_CREDENTIALS_RELATIVE_URI
export AWS_CONFIG_FILE=/dev/null AWS_SHARED_CREDENTIALS_FILE=/dev/null AWS_IGNORE_CONFIGURED_ENDPOINT_URLS=true
unset AWS_ENDPOINT_URL AWS_ENDPOINT_URL_STS AWS_ENDPOINT_URL_SAGEMAKER
account=$(python3 - <<'PY'
import json,re
with open("/opt/ml/metadata/resource-metadata.json") as f:
    r=json.load(f)
if r.get("ResourceName")!="ku-bda-07" or not re.fullmatch(r"arn:aws:sagemaker:us-east-1:[0-9]{12}:notebook-instance/ku-bda-07", r.get("ResourceArn","")):
    raise SystemExit("Wrong notebook identity")
print(r["ResourceArn"].split(":")[4])
PY
)
command -v aws >/dev/null
command -v setsid >/dev/null
command -v flock >/dev/null
caller=$(aws sts get-caller-identity --region us-east-1 --query Account --output text --cli-connect-timeout 5 --cli-read-timeout 10)
[[ "$caller" == "$account" ]] || { echo 'Wrong AWS account' >&2; exit 1; }
boot=$(cat /proc/sys/kernel/random/boot_id)
guard_dir=$(mktemp -d "/tmp/g1_rrf_eD9mKQVK.XXXXXXXX")
printf '%s\n' "$boot" > "$guard_dir/boot"
lock=/tmp/g1_rrf_eD9mKQVK-"$UID"-"$boot".lock
deadline=$((start+90*60))
printf '%s\n' "$deadline" > "$guard_dir/deadline"
# The detached session survives a closed Jupyter terminal. Only this named notebook can be stopped.
nohup setsid bash -s -- "$guard_dir" "$deadline" "$lock" >"$guard_dir/guard.log" 2>&1 <<'WATCHDOG' &
set -eu
dir=$1
end=$2
exec 9>"$3"
flock -n 9 || { echo 'Another guard is active.'; exit 1; }
awk '{print $22}' /proc/$$/stat > "$dir/proc_start"
echo "$$" > "$dir/pid"
while (( $(date +%s) < end )) && [[ ! -f "$dir/stop_now" ]]; do sleep 5; done
while ! AWS_MAX_ATTEMPTS=2 aws sagemaker stop-notebook-instance --region us-east-1 --notebook-instance-name ku-bda-07 --cli-connect-timeout 5 --cli-read-timeout 10; do
    date -u '+Stop request failed at %FT%TZ. Retrying.' || true
    touch "$dir/stop_failed" || true
    sleep 15
done
date -u '+Stop request accepted at %FT%TZ'
WATCHDOG
for i in {1..10}; do
    if [[ -s "$guard_dir/pid" ]] && kill -0 "$(cat "$guard_dir/pid")" 2>/dev/null; then
        printf 'Watchdog armed, UTC deadline epoch %s, G1_GUARD_DIR=%s\n' "$deadline" "$guard_dir"
        exit 0
    fi
    sleep 1
done
echo 'Watchdog did not arm. Stop the notebook from the course console.' >&2
exit 1
G1_WATCHDOG_SCRIPT
```

성공 줄의 `G1_GUARD_DIR=/tmp/g1_rrf_eD9mKQVK.…`에서 등호 뒤의 경로만 아래 입력에 붙인다. 같은 터미널에서 계속한다. 역할의 실제 StopNotebookInstance 권한은 아직 확인되지 않았다. CLI가 중지를 요청해도 콘솔에서 Stopped까지 확인해야 한다.

```bash
read -r -p 'Guard directory: ' G1_GUARD_DIR
export G1_GUARD_DIR
cd /home/ec2-user/SageMaker && umask 077 && G1_WORK=$(mktemp -d "$PWD/g1_aws_XXXXXXXX") && cd "$G1_WORK" && pwd
df -h .
conda env list
```

표시된 빈 작업 경로를 기록한다. 여유 디스크는 3 GiB 이상을 권한다. CUDA PyTorch가 설치된 환경의 Python 절대경로를 선택한다. 아래 확인이 실패하면 올바른 커널을 확인한다. ZIP 내 네 wheel은 인터넷 없이 별도 디렉터리에 설치된다. 기본 환경의 다른 패키지를 덮어쓰지 않는다.

```bash
read -r -p 'CUDA PyTorch environment Python path: ' G1_PYTHON
export G1_PYTHON
"$G1_PYTHON" -B - <<'PY'
import platform, sys, torch, numpy, pip, regex, yaml, requests, tqdm, packaging, filelock, fsspec
assert sys.version_info >= (3,10) and platform.machine() == 'x86_64'
assert torch.cuda.is_available()
print(sys.version.split()[0], torch.__version__, torch.cuda.get_device_name(0))
PY
```

## 3. 업로드와 원격 해시

JupyterLab 파일 브라우저에서 방금 만든 **빈 폴더**를 열고 위치를 확인한다. OS 파일 선택 창을 열지 않고 CDP 등으로 1절의 절대 경로 하나만 지정한다. 이 방법이 불가능하면 사용자에게 업로드를 맡긴다. 실패한 업로드, 중복 파일명, 크기나 해시 차이가 있으면 압축 해제와 실행을 하지 않는다.

```bash
export G1_UPLOAD_SHA256='f724b8c95e840c74289f7d69cb1d0c9c5c196c8e58330c408dd47e3e6eca4774'
(
  set -eu
  cd "$G1_WORK"
  test -f G1_AWS_DEV.zip && test ! -L G1_AWS_DEV.zip || exit 1
  test "$(stat -c %s G1_AWS_DEV.zip)" = 602079881
  printf '%s  %s\n' "$G1_UPLOAD_SHA256" G1_AWS_DEV.zip | sha256sum -c -
)
```

업로드만 요청받았다면 여기서 실제 파일 위치와 확인한 SHA, 감시기 시한을 보고한다. **본인이 이 작업 때문에 시작한 노트북은 다른 승인된 담당자가 곧바로 인계받지 않는 한 중지하고 Stopped를 확인한다.** 파일은 영구 볼륨에 둔다. 나중에 다시 시작하면 새 승인과 새 감시기를 사용하고 기록한 폴더로 이동해 ZIP을 다시 검증한다.

## 4. 승인된 경우에만 실행

가용 시간이 50분 미만이면 남은 10분의 회수 예비 시간을 고려해 진행 여부를 다시 판단한다. 아래 명령은 해시가 맞을 때만 새 폴더로 풀고 그 안의 파일을 검증한다. 노트북의 열린 터미널에서 진행률을 유지한다. 터미널을 옮기면 환경 변수를 복원한다. `G1_WORK`는 2절의 실제 절대 경로다.

```bash
(
  set -eu
  cd "$G1_WORK"
  printf '%s  %s\n' "$G1_UPLOAD_SHA256" G1_AWS_DEV.zip | sha256sum -c -
  mkdir -m 700 task
  "$G1_PYTHON" -m zipfile -e G1_AWS_DEV.zip task
  cd task
  sha256sum --quiet -c files.sha256
  bash run.sh
)
```

- 처음 64쌍의 최대 오차가 0.25 이하여야 하고 상관계수가 0.998 이상이어야 한다. 실패 시 추가 채점에 들어가지 않는다. 로그에는 합계와 환경만 남긴다. 3,200쌍씩 저장하므로 동일 환경·동일 입력으로 재개할 수 있다.
- 중단 시 `task/progress.log`와 남은 시간, 감시기를 확인한다. 같은 승인 세션에서 원인을 해결하고 기존 `task`의 검증이 통과한 경우에만 `(cd "$G1_WORK/task" && bash run.sh)`로 재개한다. 다른 승인 세션이라면 새 지출 보고·승인·감시기 절차를 먼저 따른다. 출력 해시가 다르거나 시간 초과, GPU 배정 실패, 감시기 오류가 나면 콘솔에서 즉시 중지한다.
- 성공 시 `READY g1_result.zip <sha256>`과 `sha256sum` 결과를 따로 기록한다. `task/g1_result.zip`에는 check.npy, pairs.npy, receipt.json 세 파일만 담긴다. 원격에 기존 결과가 있다면 덮어쓰지 않는다.

## 5. 회수와 종료

결과 ZIP을 로컬의 `runs/g1_aws_rrf_20261218_eD9mKQVK/retrieved/g1_result.zip`으로 회수한다. 다른 파일을 실행하거나 프로젝트 밖 자료를 전송하지 않는다. 원격 터미널에서 본 64자리 결과 해시를 사용해 **로컬**에서 아래를 실행한다. 맥에서는 bash에서 실행한다.

```bash
(
  set -eu
  PY="$PWD/.venv-rerank/bin/python"
  cd 'runs/g1_aws_rrf_20261218_eD9mKQVK'
  read -r -p 'Remote result SHA-256: ' REMOTE_SHA
  [[ "$REMOTE_SHA" =~ ^[a-f0-9]{64}$ ]]
  printf '%s  %s\n' "$REMOTE_SHA" retrieved/g1_result.zip | shasum -a 256 -c -
  PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 \
    "$PY" -B recover.py retrieved/g1_result.zip "$REMOTE_SHA"
)
```

회수 확인 후 원격 터미널에서 `touch "$G1_GUARD_DIR/stop_now"`로 중지 요청하거나 수업 콘솔에서 Stop을 요청한다. 감시기 동작과 관계없이 **Stopped**를 확인한다. 잔여 시간이 짧으면 우선 중지하고 볼륨의 결과를 보존한다. 실패했어도 실행 중인 노트북을 방치하지 않는다.

회수기는 새 `returned_*/` 아래에 `metrics.json`, `rrf_dev.csv`, `base_vs_old250.csv`, `keyword_vs_old250.csv`, 점수 및 적중 배열을 보존한다. 비교 기준은 실제 DEV 3,333건과 같은 부모의 기존 250개 후보 3,335건·3,339건이다. 수업 콘솔 시작·종료 시각, 사용률, ZIP 해시, 점수 검산, 중지 상태를 [결과 기록](../../runs/g1_aws_rrf_20261218_eD9mKQVK/RESULTS.md)에 추가하고 사용자에게 폴더를 전달한다. 실제 회수 파일은 Codex가 다시 대조할 수 있다.
