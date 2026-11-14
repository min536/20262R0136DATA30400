# AWS cross-encoder 실행 준비 · 2026-11-05

> 2026-11-10 정리 메모: 아래는 11-05 준비 당시와 11-06 개정 당시의 기록이다. 실제 실행은 11-06에 끝났다(S6 결합 DEV 66.625%, public 0.67851). 결과는 [실험 결과 기록](../experiments/results_log.md)의 "2026-11-06 AWS cross-encoder 완료" 절에 있다.

준비만 끝났다. **AWS 실행·노트북 시작은 하지 않았다.** 실행은 사용자가 허락한 범위에서만 한다.

## 무엇을 하나

현재 최고 순서(S5-dense, DEV R@10 62.125%)의 상위 50개 후보를 BERT cross-encoder로 다시 점수 매긴다. 리뷰 묶음과 상품을 한 입력(`[CLS] 리뷰 [SEP] 상품 [SEP]`, 최대 255토큰)으로 읽기 때문에, 따로 임베딩하는 bi-encoder(단독 27.6%)보다 세밀한 일치를 볼 수 있다. DEV 정답 806건이 11–50위에 있어 이 구간이 목표다. 상위 50개 안 정답은 3,289건(82.2%)이 상한이다.

- 계획: [configs/aws_cross_encoder.json](../configs/aws_cross_encoder.json). core trial `ce_full_e1` 하나(전체 미세조정, lr 2e-5, 1 epoch, 1,000 update).
- 학습: train 16,000 질의 × (정답 1 + BM25F 상위 100에서 뽑은 오답 7). 묶음 안 softmax 손실. 오답은 (epoch, 질의)별 고정 seed라 재개해도 같다. DEV는 학습에 쓰지 않는다.
- 채점: DEV 4,000 × 50, test 19,858 × 50 쌍. 256질의 단위 shard로 저장해 끊겨도 이어서 한다.
- 결과 해석: 실행이 내는 DEV 수치는 cross-encoder 단독 순서다. v2·BERT 점수와의 결합은 회수 후 로컬에서 S5-dense와 같은 DEV 5-fold 교차적합으로 정한다.

## 로컬 확인 (완료)

- 입력 생성: `prepared/ce_20261105` (색인 배열만, 11MB, 비공개). 다시 만든 S5-dense 순서의 DEV hits@10이 기록값 2,489와 일치.
- 단위 테스트 6개: 쌍 구성·자르기, 오답 추출 재현, 학습 연속/재개 가중치 완전 일치, 채점 결과=직접 forward, shard 재개, 지표.
- 실제 BERT·실제 토큰으로 CPU 소형 실행(`--smoke 8`)과 배포 ZIP을 푼 구조에서 `--smoke 4` 통과. 첫 손실 2.117(무작위 기준 ln 8 = 2.079). CPU 처리량 학습 7.1, 채점 18 pairs/s(GPU 시간 예측에는 쓰지 않는다).
- 전체 테스트: 신경 환경 97개(9 skip), 재정렬 환경 97개(15 skip), CPU 환경 97개(24 skip) 통과.

## 전송 파일

| 파일 | 크기 | SHA-256 |
|---|---:|---|
| `dist/aws_ce_deploy_20261105.zip` (소스 + `ce_inputs/`) | 7.5MB | `7e1c2eca2c5ddc1cfa12d4b600d9304963b222404ae781b05768653bc29c61b0` |

소스 지문 `c100a451c1b4a56239b8097877cfafde94a59d5ebe63825db73518bc3a92ee49` (ZIP을 풀어 다시 계산해도 같음). 토큰 캐시·모델은 넣지 않았다. 노트북 디스크의 이전 core 배포 폴더 `aws_inputs/`(tokens, model)를 재사용하고, 실행 전에 모든 파일을 SHA-256으로 검사한다. 그 폴더가 없으면 `dist/private_aws_inputs_20261105.tar.gz`(494MB)를 다시 올려 푼다.

## 실행 순서 (사용자)

1. 노트북 시작 → `InService` → JupyterLab, 커널 `conda_pytorch`.
2. ZIP을 `/home/ec2-user/SageMaker/` 아래 새 폴더에 올리고 푼다(예: `ce_20261105/`).
3. `conda_pytorch` 노트북 셀에서 `import sys; print(sys.executable)`로 기본 Python 경로를 확인한다(보통 `/home/ec2-user/anaconda3/envs/pytorch/bin/python`, 직접 확인한 값을 쓴다). 터미널에서 (경로는 실제 위치로):

```bash
cd /home/ec2-user/SageMaker/ce_20261105
nohup bash final_project/scripts/run_aws_cross_encoder.sh <확인한_python_경로> /home/ec2-user/SageMaker/<이전_core_폴더>/aws_inputs > run.log 2>&1 &
tail -f operations/ce_core.log
```

4. 순서: 패키지 설치 → GPU 사전 점검 → GPU 소형 시험(8행) → 본 실행. 본 실행 로그에 학습 처리량, DEV hits@10(후보 순서 → cross-encoder)이 찍힌다.
5. 종료 코드 `0`이면 `aws_ce_results_small_20261105.tar.gz`(체크포인트 제외: 점수·지표·로그)와 `.sha256`이 생긴다. **이 작은 파일만 내려받는다.** 체크포인트(약 1.3GB × 최근 2개)는 노트북 디스크에 둔다.
6. 다운로드 SHA-256 일치 확인 후 `Actions → Stop` → **`Stopped` 확인.**
7. 종료 코드 `75`는 세션 예비시간 도달이다. 같은 명령을 `NEW_SESSION=1`을 붙여 다시 실행하면 체크포인트·shard에서 이어간다.

## 시간 추정 (미측정)

쌍 수는 학습 128,000(순전파+역전파), 채점 1,192,900(순전파). L4에서 255토큰 기준 학습 수백, 채점 1,000 pairs/s 안팎이라면 학습 약 10분, 채점 약 20분이다. 이는 추정이며 실제 처리량은 첫 로그에서 확인한다. 세션 상한 2시간·예비 10분 안에서 끊기면 재개한다.

## 회수 후 로컬 작업

결과를 받으면 cross-encoder 점수를 v2·BERT 점수와 같은 50개 안에서 DEV 5-fold 교차적합으로 결합하고(S5-dense와 같은 방식), 개선 시 test CSV를 만든다. Kaggle 제출은 사용자 몫이다.

## 2026-11-06 시간 최적화 개정

11-05 실행은 학습 중(100 update 체크포인트 이후) 사용자 요청으로 중지했다. 결과는 없다. 그 실행의 실측(설치 19초, 별도 smoke 약 2.5분 대부분 차가운 디스크 대기, 100 update 약 80초, GPU 메모리 5.7/23GB)을 근거로 다음을 바꿨다.

- 학습: microbatch 4→16질의(한 update를 한 forward로), BERT attention SDPA, TF32 허용, 체크포인트는 100 update마다 → 600초마다·epoch 끝·일시정지 시.
- 채점: 쌍 조립을 numpy 벡터화, shard 안에서 쌍 길이순(긴 것부터) 정렬, batch 256→1024쌍(OOM 시 분할), 다음 batch는 별도 스레드에서 미리 조립.
- 실행 스크립트: 별도 smoke 프로세스 제거(해시 검사·모델 로드 1회), 패키지 확인 동안 입력 파일 미리 읽기, `runs/aws_ce_20261106/status.json`(단계·진행·처리량·ETA), `operations/stage.txt`, 종료 시 `operations/DONE`.
- 검증: 벡터화 쌍=기존 구현 완전 일치, microbatch 16 대 분할 update 동일(Adam 첫 단계 부동소수 잡음 한도 내, 기울기 0인 head.bias 제외), 길이정렬 채점=쌍별 직접 forward, 전체 테스트 3환경 100개 통과, 실제 BERT CPU 소형 실행·ZIP을 푼 구조에서 소형 실행 통과.
- 설정이 바뀌어 11-05 체크포인트로는 재개하지 않는다. 새 출력 `runs/aws_ce_20261106`, 결과 묶음 `aws_ce_results_small_20261106.tar.gz`.

실행: 노트북 시작 → ZIP을 `/home/ec2-user/SageMaker/ce_20261106/`에 올려 풀고
`nohup bash final_project/scripts/run_aws_cross_encoder.sh /home/ec2-user/anaconda3/envs/pytorch/bin/python /home/ec2-user/SageMaker/core_20261105/aws_inputs > run.log 2>&1 &`
→ `operations/DONE` 확인 → 결과 묶음 SHA 대조 후 내려받기 → `Stopped` 확인. 시간은 추정(학습 8–9분, 채점 15–20분)이며 실측은 status.json으로 본다.
