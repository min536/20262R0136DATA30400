# 19. 안티그래비티 인계 · AWS에서 DEV 포함 이어 학습과 test 재채점

> 프로젝트 루트에서 AGENTS.md와 이 문서를 읽고 수업 AWS 작업을 맡아 줘. 먼저 수업 대시보드의 현재 사용률·금액·KST 시각과 이 문서의 예상 소요를 사용자에게 보고하고 이번 세션의 승인을 확인해. 1절의 ZIP 한 개만 전송하고 원격 SHA-256을 대조한 뒤에만 풀어서 실행해. 끝나면 결과 ZIP과 해시, Stopped 확인, 종료 후 사용률을 6절에 적어 줘. 이 문서에 없는 GPU 작업이나 Kaggle 제출은 하지 마.

작성: Claude, 2026-12-18 18:30 KST. 사용자가 18:20경 이 실행(A안)을 고르고, AWS용 묶음은 사용자를 거쳐 Antigravity가 실행하기로 정했다. 준비는 로컬에서 끝났고 AWS에는 아직 아무것도 보내지 않았다.

## 0. 무엇을 하는 실행인가

- DeBERTa-v3-large 교차 인코더(P3-B, train16으로 학습)를 **DEV 4,000개 질의로 250업데이트 이어 학습**한다. 설정은 12-06에 만든 `configs/aws_ce_p3b_deberta_4k.json` 그대로다(학습률 7.5e-6, LLRD 0.90, 오답 7개, bf16, gradient checkpointing).
- 이어 학습한 가중치로 **test 질의마다 현재 제출본이 가장 높게 본 후보 20개**(19,858 × 20 = 397,160쌍)를 다시 채점한다.
- DEV가 학습 자료가 되므로 이 실행은 DEV로 검증할 수 없다. 12-06의 절반 DEV 관문은 −4 [−14, +6]이었고(처음 보는 상품 기준), 사용자가 12-18에 검증용 정답도 학습에 쓰기로 정했다. 64개 질의 점검은 실행이 정상인지 보는 용도다.
- 규정 대조: 배포 자료와 승인된 체크포인트(`microsoft/deberta-v3-large` @ `64a8c8ea`, [05](05_models.md))만 쓴다. 외부 전송은 수업 AWS로 가는 ZIP 한 개와 AWS가 PyPI·Hugging Face에서 받는 패키지·모델뿐이다(12-02, 12-06 실행과 같다).

## 1. 전송 허용 파일

```
/Users/handongmin/Desktop/KU 26-2R/# CLASS/BIG_DATA/final_project/runs/fulldev_ce_aws_20261218_Hn3Qw8/FULLDEV_AWS.zip
```

- 크기 972,643,194바이트(928 MiB), SHA-256 `bea15d6f96ae95d8b9c8454df08b1486ad767aa455eabcf91beb77ef3cf60fcf`.
- 내용(48개): `final_project/`(코드와 설정), `tokens/`(DeBERTa 토큰 캐시), `ce_inputs/`(행 번호 배열), `parent/…/weights_only.pt`(P3-B 가중치 830MB), `run_fulldev.sh`, `MEMBERS.sha256`. 토큰과 가중치는 리뷰에서 만든 비공개 자료다. 열어서 대화창에 붙이지 않는다.
- 전송 전 로컬 확인:

```bash
(cd 'runs/fulldev_ce_aws_20261218_Hn3Qw8' && shasum -a 256 -c FULLDEV_AWS.zip.sha256)
```

- 이 ZIP 말고는 아무것도 보내지 않는다. 다른 실행 폴더, 홈 폴더, 이 문서도 보내지 않는다. 업로드 방법은 [12](12_aws_upload_solution_20261218.md)를 따른다(OS 파일 선택 창 금지). 928 MiB를 그 방법으로 보낼 수 없으면 멈추고 사용자에게 업로드를 맡긴다.

## 2. 대상, 시간, 비용

| 항목 | 값 |
|---|---|
| 대상 | 수업 콘솔 us-east-1 / **ku-bda-07** / ml.g6.2xlarge (L4 24GB). 로컬 기본 AWS CLI로 조회하지 않는다 |
| 마지막으로 기록된 사용률 | 10.2% · 10,051원 (12-18 16:22, G1 종료 후). 시작 전에 대시보드에서 다시 확인해 보고한다 |
| 학습 | 250업데이트 × 128쌍 = 32,000쌍. 12-06 실측 5.7쌍/초 → 약 94분 |
| test 채점 | 397,160쌍. 12-06 실측 29.1쌍/초 → 약 228분 |
| 준비 | 업로드, pip 설치, 모델 내려받기(약 1.7GB) 합쳐 20~40분으로 본다(실측 없음) |
| 예상 합계 | **약 5.6~6.2시간**. G1의 49분에 1,120원이 늘었으니 시간당 약 1,370원, 이 실행은 약 8,000~8,500원(+8%p 안팎) |
| 상한 | 감시기가 Start 후 **7.5시간**에 노트북을 멈춘다(약 10,300원). 큐 자체의 한도도 7.5시간이다 |
| 디스크 | 15GB 이상 비어 있어야 한다(ZIP 1GB, 풀린 것 1GB, 모델 2GB, 중간 체크포인트 약 7GB, 결과 1GB) |

`ku-bda-autostop`은 Jupyter 터미널이 60분 쉬면 노트북을 멈춘다. 실행은 **열려 있는 JupyterLab 터미널**에서 한다. 터미널을 닫거나 떼어 놓지 않는다.

## 3. 시작과 감시기

1. 사용자 승인 후 콘솔에서 Start를 누르기 직전에 로컬에서 `date +%s`로 10자리 초를 적는다.
2. InService가 되면 JupyterLab 터미널에서 감시기를 먼저 건다. [`runs/fulldev_ce_aws_20261218_Hn3Qw8/arm_stop.sh`](../../runs/fulldev_ce_aws_20261218_Hn3Qw8/arm_stop.sh)의 내용을 16번 문서 때와 같은 방법으로 터미널에 넣고, 적어 둔 초를 인자로 준다. G1 때 쓴 스크립트에서 이름표와 시한(90분 → 450분)만 바꾼 것이다(SHA-256 `2262f28a…`).
3. `Watchdog armed, UTC deadline epoch …, FULLDEV_GUARD_DIR=/tmp/fulldev_ce_Hn3Qw8.…` 줄이 나와야 한다. Start 후 15분 안에 이 줄이 안 나오면 콘솔에서 멈춘다. 등호 뒤 경로를 적어 둔다.

## 4. 업로드, 대조, 실행

같은 터미널에서 진행한다.

```bash
cd /home/ec2-user/SageMaker && umask 077 && FULLDEV_WORK=$(mktemp -d "$PWD/fulldev_aws_XXXXXXXX") && cd "$FULLDEV_WORK" && pwd && df -h . | tail -n 1
```

출력된 빈 폴더에 1절의 ZIP을 올린다. 그다음:

```bash
cd "$FULLDEV_WORK" && test -f FULLDEV_AWS.zip && test ! -L FULLDEV_AWS.zip \
  && test "$(stat -c %s FULLDEV_AWS.zip)" = 972643194 \
  && printf '%s  %s\n' bea15d6f96ae95d8b9c8454df08b1486ad767aa455eabcf91beb77ef3cf60fcf FULLDEV_AWS.zip | sha256sum -c -
```

`OK`가 나온 뒤에만 푼다. 크기나 해시가 다르면 풀지 않고 멈춘다.

```bash
cd "$FULLDEV_WORK" && mkdir task && python3 -m zipfile -e FULLDEV_AWS.zip task && cd task \
  && FULLDEV_GUARD_DIR=<3절에서 적은 경로> bash run_fulldev.sh /home/ec2-user/anaconda3/envs/pytorch_p310/bin/python
```

- Python 경로는 CUDA PyTorch가 있는 환경의 것이어야 한다. 스크립트가 처음에 노트북 이름(ku-bda-07), 묶음 안 파일 48개의 해시, CUDA를 확인하고 하나라도 틀리면 멈춘다.
- 이어서 기존 실행기(`final_project/scripts/run_aws_p3_ce.sh`)가 가상환경을 만들고 패키지를 설치하고 모델을 내려받은 뒤 큐를 돌린다. PyPI나 Hugging Face에 닿지 못해 멈추면 다시 시도하지 말고 로그의 마지막 줄 위치만 보고한다.
- 학습 첫 줄(`update 1/250 … pairs/s`)에서 속도가 4쌍/초 아래이거나 OOM이 나면 멈추고 보고한다.

## 5. 지켜볼 것과 끝난 뒤

- 진행: `task/final_project/runs/aws_p3b_4k_test20_20261218/status.json`(단계, 진행률, 속도)과 터미널 출력. `stage`가 `train` → `score_dev` → `score_test` → `complete` 순으로 간다.
- 정상 종료하면 터미널에 `READY fulldev_result.zip <sha256> <크기> bytes, exit 0`이 나온다. 이 파일(점수와 영수증, 수 MB)만 회수한다. 가중치(약 830MB)는 노트북 볼륨에 둔다.
- 회수 위치: 로컬 `runs/fulldev_ce_aws_20261218_Hn3Qw8/retrieved/fulldev_result.zip`. 원격에서 본 해시와 로컬 `shasum -a 256` 값을 대조한다.
- `READY` 뒤 15분이 지나면 스크립트가 감시기를 통해 노트북 중지를 요청한다. 그 안에 회수하지 못했으면 그대로 멈추게 둔다. 결과는 볼륨에 남고, 다음에 켤 때는 새 승인이 필요하다. 회수 중이라 더 켜 둬야 하면 `task/keep_alive` 파일을 만든다(그 경우 감시기 시한 전에 직접 멈춘다).
- 어떤 경우든 콘솔에서 **Stopped**를 확인하고, 종료 후 대시보드 사용률을 적는다.
- 중간에 실패했으면 다시 돌리지 말고 멈춘 단계와 종료 코드만 적는다. 큐는 같은 폴더에서 이어 돌 수 있게 만들어져 있으나, 재실행은 새 승인을 받고 한다.

## 6. 실행 기록 (Antigravity가 채운다)

| 항목 | 값 |
|---|---|
| 실행 전 사용률·금액·확인 시각 | `10.2%` · `10,051원` · `중지 (0원)` (`2026-12-18 18:28:23 KST` 확인, 대시보드 기준 `18:27`, 마지막 대사 `18:24`) |
| 사용자 승인 시각과 범위 | 본 실행: `2026-12-18 18:29 KST` (19번 문서 범위 전체: `ku-bda-07` 시작, 450분 감시기 등록, `FULLDEV_AWS.zip` 업로드·대조·실행·회수·중지) / 회수용 단기 재가동: `2026-12-19 21:14:32 KST` (GPU 작업 없이 `fulldev_result.zip` 회수·검증 후 즉시 중지, 약 10분 승인) |
| Start 요청 시각, InService 시각 | 본 실행: Start `2026-12-18 18:29:39 KST` (`START_EPOCH=1797586179`), InService `2026-12-18 18:34:47 KST` / 회수용 재가동: Start `2026-12-19 21:14:58 KST`, InService `2026-12-19 21:19:41 KST` |
| 감시기 등록 줄(시한, 경로) | `Watchdog armed, UTC deadline epoch 1797613179, FULLDEV_GUARD_DIR=/tmp/fulldev_ce_Hn3Qw8.wiCkr049` (SHA-256 `2262f28ab4b4c44f060d3e003dd0d46ef213a94bbcc7ce58ef58f18d16b2949a` 확인 후 `2026-12-18 18:39:25 KST` 등록, 강제 시한 `2026-12-19 01:59:39 KST`, PID `39053`, `run_fulldev.sh` `/proc/<pid>/environ` 전달 확인) |
| 원격 ZIP 크기와 SHA-256 대조 결과 | `972,643,194 bytes` · `FULLDEV_AWS.zip: OK` (`bea15d6f96ae95d8b9c8454df08b1486ad767aa455eabcf91beb77ef3cf60fcf` 일치, 내부 `MEMBERS.sha256` 48개 통과, 작업 폴더 `/home/ec2-user/SageMaker/fulldev_aws_ZoHXqwEe`) |
| 학습 속도(쌍/초), 학습 종료 시각 | `5.8 pairs/s` (정밀 `5.7528 pairs/s`, `update 1/250` `4.1` → `50~200` `5.7` → `250/250` `5.8`, `5,562.5s`, OOM·AMP overflow `0`건), 종료 **`2026-12-18 20:26:17 KST`** (`11:26:17 UTC`; `weights_only.pt` `870,260,107 bytes`, SHA-256 `efe299a8d48c0c3fd52d259192f546adc95404935e88182557467f13ec7ee709`) |
| test 채점 속도, 종료 시각 | **`29.0 pairs/s`** (`19,858 queries` / `397,160 pairs`, `13,686.4s`, `test/scores.npy` SHA-256 `334f24a3d9e6abcc64e5ee64cbdc7b136b1985d182c3c1c262b29a13de3a706d`), 종료 **`2026-12-19 00:15:14 KST`** (`2026-12-18 15:15:14 UTC`, `queue_exit_code=0`, 전체 큐 `19,349.85s`) |
| `READY` 줄의 SHA-256과 로컬 대조 결과 | 원격 `fulldev_result.zip` (`1,562,931 bytes`, `mtime 2026-12-19 00:16:33 KST`, 105개 멤버, `queue_exit_code=0`) SHA-256 `f0e32e09f79eaf4cf5cef49d98037cfd5228269b4512cfd82c3b9541ce7bfaf7` == 로컬 `runs/fulldev_ce_aws_20261218_Hn3Qw8/retrieved/fulldev_result.zip` (`shasum -a 256 -c fulldev_result.zip.sha256` → **`OK`**) |
| Stopped 확인 시각 | 본 실행 자동 중지 `Stopped`: `2026-12-19 21:13:51 KST` 확인 (콘솔 최종 업데이트 `Dec 18, 2026 16:26 UTC` = `2026-12-19 01:26 KST`) / 회수용 재가동 후 `Stopped`: `2026-12-19 21:31:16 KST` 확인 (`21:22:41 KST` 중지 요청, 콘솔 최종 업데이트 `Dec 19, 2026 12:29 UTC` = `21:29 KST`) |
| 종료 후 사용률·금액 | 본 실행 자동 중지 후: `23.1%` · `22,747원` · `중지` (`2026-12-19 21:13 KST`) / 회수 완료·최종 중지 후: **`23.3%` · `22,910원` · `중지 (0원)`** (`2026-12-19 21:31 KST` 확인, 대시보드 기준 `21:31`, 마지막 대사 `21:29`; 총 증감 `+13.1%p / +12,859원`) |
| 특이 사항 | ① `ku-bda-07` 실제 CUDA 환경 경로 `/home/ec2-user/anaconda3/envs/pytorch/bin/python` (`Python 3.10.20`, `PyTorch 2.10.0+cu128`, `NVIDIA L4`, `transformers 4.51.3`) 사용. ② 야간 맥북 절전으로 `READY`(`00:16 KST`) 직후 15분 유예 중 즉시 회수하지 못해 감시기가 자동 중지(`01:26 KST`)했고, 5절 규정에 따라 `2026-12-19 21:14 KST` 새 승인 후 회수용 단기 재가동(`~7.5분`, `+163원`)으로 `fulldev_result.zip` 회수·해시 대조·`Stopped` 확인 완료. ③ 64개 DEV 점검(`dev_metrics.json`, 학습 자료 포함으로 검증 불가): `28.4 pairs/s`, `hits@10 42 -> 43`. ④ 가중치(`weights_only.pt`, `870 MB`)와 `compact.tar.gz`(`658.6 MB`)는 `ku-bda-07` 볼륨 `/home/ec2-user/SageMaker/fulldev_aws_ZoHXqwEe/task/`에 보존됨. |

## 7. 회수한 뒤 (Claude가 한다)

회수한 점수로 test의 DeBERTa 특징 세 열을 바꾸고(채점한 20개만), 랭커 C·E의 test 예측과 마지막 단계를 다시 계산해 로컬 후보 CSV를 만든다. DEV 쪽 특징과 랭커 학습은 그대로 둔다(DEV는 이 모델의 학습 자료라서 쓸 수 없다). 제출은 사용자가 정한다.

### 7절 실행 기록 (Claude, 2026-12-19 22:02~22:18 KST)

- 회수 ZIP의 SHA-256(`f0e32e09…`)이 6절 기록과 일치하는 것을 확인하고 `test/scores.npy`(19,858 × 20)만 읽었다.
- `runs/fulldev_apply_20261219_Fd7Ap2/apply.py`가 랭커 C와 E의 test 특징에서 DeBERTa 첫 창 세 열(점수·순위·격차)을 다시 채점한 20개 후보에 한해 바꾸고 두 랭커를 다시 맞췄다. DEV 특징과 DEV 점수는 기존과 같다(C의 DEV 3,216건, 두 랭커의 DEV 점수 배열 동일).
- 기존 점수와 새 점수의 상관은 0.994이고, 새 점수의 평균이 약 1.3 높다. 다시 채점하지 않은 후보는 기존 점수를 그대로 쓰므로 한 질의 안에서 두 모델의 점수가 섞인다.
- 뒤 단계(`operations/ceiling/reproduce_final.py`, `operations/slot_evidence/reproduce_logit_all.py`)를 새 랭커 점수로 돌려 후보 CSV를 만들었다: `runs/fulldev_apply_20261219_Fd7Ap2/logit_all/final/2024320196_final.csv`, SHA-256 `86495e85200309bc16a9d5ed26d4210c8dea3b91c0569cae89913280af600a8a`. DEV 3,333건, 시뮬레이션 3,639건은 기존과 같다(DEV 입력이 바뀌지 않으므로 당연하다).
- 현재 제출본(`d9fac9e7…`, Public 0.89132)과 비교: 19,858개 질의 중 상위 10개 집합이 같은 질의 6,571개, 1위가 같은 질의 18,225개, 평균 겹침 9.11개.
- 이 변경의 효과는 로컬에서 잴 수 없다(DEV가 이 모델의 학습 자료다). 제출하지 않았다. 제출 여부는 사용자가 정한다.
- 제출(사용자 지시, 2026-12-19 22:20 KST): ref 60114892, Public **0.89082**. 현재 최고 제출(0.89132, ref 60071348)보다 낮다. 최종 제출, 보고서, 재현 스크립트는 바꾸지 않는다.
