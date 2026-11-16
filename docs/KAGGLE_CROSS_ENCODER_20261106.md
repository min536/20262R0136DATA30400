# Kaggle GPU cross-encoder 재학습 (2026-11-06)

[results_log](../experiments/results_log.md)의 S6 다음 단계. 수업 AWS 대신 Kaggle Notebook GPU(T4 ×2)를 쓴다. 허용 근거는 [정책 점검](plan/07_policy_compliance.md)의 실행 환경 항목(과제 원문에 실행 환경 제한 없음, 2026-11-06 사용자 결정).

## 질문과 비교

AWS `ce_full_e1`(1 epoch, 리뷰 128 + 상품 128 토큰, 상위 50)과 같은 데이터·negative·seed에서 다음 두 변화를 각각 본다.

| 설정 | 바꾼 것 | 근거 |
|---|---|---|
| `ce_e2_q128` (`configs/kaggle_ce_q128.json`) | 2 epoch, 후보 100개 | e1 손실이 마지막 700 update에도 1.13 → 1.00으로 감소 중. 51–100위 DEV 정답 181건(후보 recall 82.225% → 86.75%) |
| `ce_e2_q256` (`configs/kaggle_ce_q256.json`) | 위 + 리뷰 256 + 상품 256 토큰 | 128토큰에서 리뷰 묶음 97.7%, 상품 83.8%가 잘림(256에서는 72.0%, 53.8%) |

- 학습 데이터(train 16,000 질의, BM25F top-100 negative pool, seed 42)와 DEV/test 질의 순서는 AWS 입력과 SHA가 같다. 후보 100개의 앞 50개는 AWS 후보와 같다(`prepared/ce_20261106_d100`, DEV 순서 hits@10 2,489 재현).
- 선택은 이전과 같이 로컬 DEV 5-fold 교차적합 결합(`reviewmatch.ce_fusion`)으로 한다. Kaggle public 점수로 고르지 않는다.
- T4는 bf16 하드웨어가 없어 fp16 + gradient scaler로 학습한다(`neural.native_bf16`). AWS L4 결과(bf16)와 정밀도가 다르다.
- microbatch(8·4 질의)는 질의별 listwise 손실이라 학습 목표를 바꾸지 않는다(`test_one_microbatch_equals_split_update`). OOM이면 자동으로 절반으로 줄인다.

## 세션 계획

| 세션 | GPU 0 | GPU 1 |
|---|---|---|
| s1 | `ce_e2_q128` 학습 → DEV → test | `ce_e2_q256` 학습 → DEV (`--dev-only`) |
| s2 (q256이 DEV에서 이길 때만) | s1 출력에서 `ce_e2_q256` 복원 → test (`--new-session`) | — |

## 실행 방법

```bash
.venv-rerank/bin/python scripts/build_ce_prepared.py --data-dir ../project_release --baseline runs/bm25_baseline_20261028 \
  --tokens prepared/tokens_20261102_clean --stage1 runs/stage1_lexical_v3_20261104 --fusion-run runs/stage5_dense_fusion_20261105 \
  --plan configs/kaggle_ce_q128.json --output prepared/ce_20261106_d100
.venv-neural/bin/python scripts/package_kaggle_ce.py --inputs prepared/ce_20261106_d100 --tokens prepared/tokens_20261102_clean \
  --model-dir caches/bert_base_86b5e093 --dataset-id <owner>/reviewmatch-ce-inputs-20261106 --output dist/kaggle_ce_inputs_20261106
kaggle datasets create -p dist/kaggle_ce_inputs_20261106          # private (no --public)
.venv-neural/bin/python scripts/kaggle_ce_kernel.py --name s1-20261106 --dataset <owner>/reviewmatch-ce-inputs-20261106 \
  --receipt dist/kaggle_ce_inputs_20261106.receipt.json --output dist/kaggle_kernel_s1 \
  --job kaggle_ce_q128_20261106:0:configs/kaggle_ce_q128.json --job kaggle_ce_q256_20261106:1:configs/kaggle_ce_q256.json:dev_only
kaggle kernels push -p dist/kaggle_kernel_s1 --accelerator NvidiaTeslaT4
kaggle kernels status <owner>/reviewmatch-ce-s1-20261106
kaggle kernels output <owner>/reviewmatch-ce-s1-20261106 -p runs/kaggle_ce_s1_retrieved --file-pattern 'ce_results_small_.*'
```

- 묶음(`reviewmatch_ce_bundle.tar`)에는 소스·후보 색인·토큰 캐시·고정 BERT가 들어 있다. 토큰 ID는 리뷰 유래 자료라 dataset은 private로만 둔다.
- 세션 스크립트(`scripts/kaggle_ce_session.py`)는 묶음 SHA와 소스 지문을 확인하고, AWS와 같은 transformers 묶음(4.51.3 등)을 `--no-deps`로 설치한 뒤 GPU마다 queue를 하나씩 돌린다. 결과는 `/kaggle/working`(kernel output)에 남고, checkpoint를 뺀 작은 묶음 `ce_results_small_<세션>.tar.gz`와 SHA를 따로 만든다.
- 로컬 확인(2026-11-06): CPU `--smoke 2`로 두 설정의 DEV 전용 실행과 재개 후 test 채점, 세션 스크립트의 묶음 해제·지문 확인·복원 경로를 Kaggle 경로 대신 임시 폴더로 시험했다. GPU 처리량·메모리는 Kaggle 실행에서 처음 확인한다.

- 결합 단계(`reviewmatch.ce_fusion`)에 `--dev-only`를 추가했다(test 점수 없이 DEV 비교만). 기존 S6 설정을 다시 돌려 test CSV SHA `397b2de3…`와 DEV 2,665가 그대로인 것을 확인했고, DEV 전용 모드의 validation CSV도 바이트가 같다.

## 실행 기록

| 항목 | 값 |
|---|---|
| dataset | `min536/reviewmatch-ce-inputs-20261106` (private, 614MB). Kaggle이 tar를 자동으로 풀어 `bundle/`로 붙임 |
| 묶음 | `reviewmatch_ce_bundle.tar` 644,218,880 bytes, SHA-256 `cd4820538de66db6683ccdfe690c286730764a8e684dbe4372d3859c64323b68`, 소스 지문 `fa814e45…` |
| s1 kernel | `min536/reviewmatch-ce-s1-20261106` v1, 2026-11-06 17:05 KST push, T4 ×2(15,360MiB), 고정 transformers 설치 성공, 소스 지문 일치 |
| GPU 한도 | push 직전 30시간 중 6.52시간 사용(23.48시간 남음), 2026-11-07 09:00 KST 초기화 |
| s1 v1 결과 | **실패**, 362초 만에 두 job 모두 exit 1. q128은 update 47, q256은 update 59 부근에서 `RuntimeError: AMP overflow`. 초기 처리량은 q128 92.5 pairs/s(학습 ETA 46분), q256 41.1→36.5 pairs/s(ETA 약 1.9시간), GPU당 메모리 약 7.9GB |
| 원인 | fp16 gradient scaler는 overflow가 나면 그 update를 건너뛰고 scale을 낮추는 것이 정상 동작이다. 그런데 학습 루프가 scale이 낮아지면 바로 중단하도록 되어 있었다. 이 검사는 bf16(AWS L4, scaler 꺼짐)에서는 한 번도 걸리지 않아 CPU 모의 실행으로는 드러나지 않았다 |
| 수정 | `cross_encoder.apply_update`: overflow가 나면 같은 batch를 같은 dropout RNG로 다시 계산한다. optimizer·scheduler·step은 실제로 적용된 update에서만 진행되고, 연속 25회 overflow면 중단한다. 재시도 횟수는 `training.json`의 `amp_overflow_retries`에 남는다. `test_fp16_overflow_redoes_the_same_update`는 overflow를 3번 넣은 학습이 overflow 없는 학습과 가중치까지 같은지 확인하며, RNG 복원을 빼면 실패한다. 3개 환경 104 tests OK, CPU smoke OK |
| s1 v2 진행 | 2026-11-06 17:20 KST push(scriptVersionId 366212492). 17:29 KST에 q128 update 250(94.4 pairs/s, 손실 2.00→1.17), q256 update 109(40.3 pairs/s)로 v1 실패 지점을 지남. 학습 ETA는 q128 약 40분, q256 약 1.7시간이며 그 뒤 DEV·test 채점. 실행 중에는 CLI `kernels logs`가 비어 있어 브라우저의 version 로그 화면으로 확인함 |
| 주의 | s2는 s1 출력을 복원해 이어가고, queue session binding에 소스 지문이 들어 있다. 그러므로 s2가 끝날 때까지 dataset 새 버전을 올리지 않는다(로컬 코드·설정 변경은 묶음 밖이라 영향 없음) |
| 묶음 v2 | 소스 지문 `c11758d2…`, tar SHA-256 `77ac9d6f096bbde4ce63a77563d0ab2427b7f7459db5227cd5cc3b71adaeb7bd` (644,218,880 bytes). dataset 새 버전으로 올리고, kernel `s1-20261106`은 같은 id의 v2로 push |
| s1 v2 결과 | 2026-11-06 20:15 KST 무렵 완료, 세션 10,481.4초, 두 job exit 0, 고정 설치 exit 0, 묶음·소스 지문 일치. 작은 결과 묶음 11,253,847 bytes, SHA-256 `628ac55154632b12779ac357cd94dcf9a9c6f87f27931e5508eaa991c19931f8` 로컬 대조 일치 → `runs/kaggle_ce_s1_20261106_retrieved/` |
| q128 | 학습 2,000 update 2,744.5초(93.3 pairs/s, microbatch 8), AMP overflow 재계산 2회. DEV 채점 317.0, test 317.5 pairs/s. 250 update 평균 손실 1.541 → 1.104 → 1.082 → 1.007 → 0.798 → 0.776 → 0.820 → 0.803 |
| q256 | 학습 2,000 update 6,354.4초(40.3 pairs/s, microbatch 4), AMP overflow 재계산 3회. DEV 채점 144.1 pairs/s, test는 미채점(`--dev-only`). 250 update 평균 손실 1.461 → 1.016 → 0.944 → 0.892 → 0.691 → 0.667 → 0.710 → 0.678 |
| GPU 한도 | s1 뒤 9.53시간 사용(20.47시간 남음) |
| s2 | q256이 DEV에서 이겨서 진행. 2026-11-06 20:22:57 KST push(`min536/reviewmatch-ce-s2-20261106` v1, s1 output을 kernel source로 붙임). s1 output의 q256 checkpoint 포인터가 step 2000, SHA `4bc3e89b…`로 `training.json`과 같음을 push 전에 확인. test 1,985,800쌍 ÷ 144 pairs/s ≈ 3.8시간 예상. 20:25:43 KST에 s1 output에서 복원되었고, 20:30:43에 test 256/19,858(147.3 pairs/s)이 지나 재학습 없이 채점 중임을 확인. 완료는 11-07 00:20 KST 무렵 예상 |
| s2 결과 | 11-07 00:27 KST 무렵 완료, 세션 14,563.2초, exit 0, 고정 설치 exit 0. test 채점 약 139–147 pairs/s. 작은 결과 묶음 SHA-256 `36053454c7484cd975620eaa363e781041264bffaa05e8998bf5f15ff0cc044c` 로컬 대조 일치 → `runs/kaggle_ce_s2_20261106_retrieved/`. DEV 점수 파일은 s1과 바이트가 같다 |
| q256 test CSV | `configs/stage6_kaggle_ce_q256_test.json`(위 설정에서 CE 경로만 s2 출력으로 바꿈) → `runs/stage6_kaggle_ce_q256_20261107`. 선택 C4 2,769, validation CSV는 DEV 전용 실행과 바이트가 같다. test CSV SHA-256 `5bfe421849499298ec500eed9b1e24b5b8b007da622e16e140272a563b0efdf2`, 19,858행, 형식 검증 통과. 제출용 사본 `submissions/kaggle_20261107/5_s6k_q256/2024320196_final.csv`(SHA 같음). 제출은 사용자가 한다 |

## 결과

DEV 4,000건, hits@10. 결합은 5-fold 교차적합 값(`reviewmatch.ce_fusion`)이고 fold·질의 순서는 세 실행이 같다(`dev_ranks.npz`의 `query_ids`·`fold_of` 일치 확인).

| 방법 | AWS `ce_full_e1` (S6, 상위 50) | Kaggle `ce_e2_q128` (상위 100) | Kaggle `ce_e2_q256` (상위 100) |
|---|---|---|---|
| C0 S5-dense 순서 | 2,489 | 2,489 | 2,489 |
| C1 CE 단독 | 2,376 | 2,405 | **2,636** |
| C2 S5 + CE | 2,637 | 2,679 | 2,764 |
| C3 3개 결합 | 2,638 | 2,683 | 2,764 |
| **C4 stack (선택)** | 2,665 (66.625%) | 2,706 (67.65%) | **2,769 (69.225%)** |

paired bootstrap(10,000회, seed 42, 질의 단위 hits@10 차이):

| 비교 | 차이 | 95% 구간 | 승/패 |
|---|---|---|---|
| q128 C4 vs S6 | +1.025%p | [0.325, 1.725] | 126/85 |
| q256 C4 vs S6 | **+2.6%p** | [1.7, 3.525] | 220/116 |
| q256 C4 vs q128 C4 | +1.575%p | [0.7, 2.425] | 188/125 |
| q256 C4 vs S5-dense 교차적합(2,485) | +7.1%p | [6.025, 8.175] | 392/108 |

- 판단: q256을 다음 최종 후보로 둔다. test 점수는 s2에서 만든다. 그 전까지의 대체 후보는 q128 stack test CSV `runs/stage6_kaggle_ce_q128_20261106/test_predictions.csv`(SHA-256 `ad4838989c2a709fabb0bacf1f2fc8e1b28e35f53970a12d2b78964177bbf17d`, 19,858행, `validate_prediction_file` 통과)다. 같은 실행의 validation CSV는 `--dev-only` 실행과 바이트가 같다.
- 해석: q128과 q256은 epoch·후보·정밀도·데이터가 같고 토큰 길이만 다르다(microbatch 8 → 4는 질의별 손실이라 목표가 같다). 그래서 q256 − q128 차이(CE 단독 +231, stack +63)는 256토큰의 효과로 볼 수 있다. q128 − AWS 차이는 2 epoch, 상위 100, fp16이 함께 바뀐 결과라 원인을 나누지 않는다.
- 한계: 같은 DEV를 다시 써서 선택했다(5개 방법 중 C4 선택 포함). 상위 100 후보는 DEV 전체로 정한 S5-dense 가중치 0.5 순서에서 나온다. q256 test 점수는 아직 없다. `dev_metrics.json`의 role 문구는 계획 파일의 "50 candidates"를 그대로 옮긴 것이고, 실제 후보는 100개다(hits@100 3,470 = 후보 recall 86.75%).

## 후속 (2026-11-07): 다중 CE 결합·리뷰 2번째 창·seed 7

사용자가 정한 범위(2026-11-07): ① q256 test CSV 제출, ② CE 점수 여러 개를 함께 쓰는 결합, ③ 리뷰 2번째 창 채점, ④ q256 seed 7 재학습. 모두 이 순서로 진행한다.

### ② 다중 CE 결합 (`reviewmatch.ce_fusion`)

- 계획의 `inputs.extra_ce`에 CE 점수 묶음을 더 적을 수 있다. 방법 type `stacked_multi`는 C4의 8특징 뒤에 묶음마다 점수·질의 내 순위·1위와의 차이 3특징을 붙인다. 일부 질의만 채점한 묶음(③)은 그 질의의 3특징을 NaN으로 둔다. LightGBM은 이를 결측으로 처리한다.
- C0–C4는 그대로다. 기존 q256 설정을 다시 돌려 validation CSV와 `dev_ranks.npz`가 바이트까지 같음을 확인했다.
- DEV 미리보기(`configs/stage6_kaggle_ce_multi_q128.json`, q256 DEV 점수는 s1 출력): C5(q256 + q128) 2,786. C4 2,769 대비 +0.425%p [-0.05, 0.925], 58승/41패로 구간이 0을 포함한다. 미리 정한 규칙(하한 > 0)에 따라 **채택하지 않고 중립 결과로 남긴다**. fold 0 gain은 q128 3특징 합이 1.5%다.

### ③ 리뷰 2번째 창

- 질의는 리뷰 5개다. balanced256(1번째 창)은 250자리를 리뷰마다 한 토큰씩 돌아가며 나눠, 각 리뷰의 앞부분을 담는다. 2번째 창은 1번째 창이 남긴 각 리뷰의 나머지를 같은 방식으로 담는다(`batching.review_window_tokens`).
- `scripts/build_review_window.py`가 모든 리뷰를 같은 tokenizer와 정제로 다시 토큰화했다. 1번째 창이 기존 캐시 39,858행과 바이트까지 같음을 확인한 뒤 `prepared/tokens_20261102_clean/balanced256_w2/`에 2번째 창을 썼다. 기존 캐시 파일과 manifest는 바꾸지 않았고, 새 폴더의 `supplement.json`(기본 캐시 identity, 파일 SHA)을 queue가 확인한다. token ID라 private 규칙은 같다.
- 2번째 창이 있는 질의는 전체 28,599/39,858, DEV 2,864/4,000, test 14,419/19,858이다.
- 채점(`configs/kaggle_ce_q256_w2.json`)은 재학습 없이 q256 seed-42 가중치를 쓴다. checkpoint는 s1 kernel output에서 glob과 SHA `4bc3e89b…`, step 2000으로 찾는다(`ce_queue --checkpoint-root`). 2번째 창이 없는 질의는 채점하지 않고 `query_index.npy`(SHA 기록)로 채점한 질의를 남긴다.

### ④ seed 7

- `configs/kaggle_ce_q256_seed7.json`: q256과 데이터, negative pool, 하이퍼파라미터가 같고 seed만 7이다(negative 추첨, 순서, dropout, head 초기값이 바뀐다).

### s3 세션 계획

| GPU | job | 예상 |
|---|---|---|
| 0 | `kaggle_ce_q256seed7_20261107`: 학습 → DEV → test | 6,354 + 2,776 + 13,790초 ≈ 6.4시간 |
| 1 | `kaggle_ce_q256w2_20261107`: 채점만(DEV 2,864, test 14,419 질의) | 1,728,300쌍 ÷ 약 145 pairs/s ≈ 3.3시간 |

- 사전 확인: 107 tests(3개 환경) OK. CPU smoke로 seed 7 학습·DEV·test와 2번째 창 채점(DEV 2/4·test 4/4 질의)을 확인했다. s1에서 받은 실제 q256 checkpoint를 같은 규칙(glob·SHA·step)으로 불러 1번째 창 DEV 4질의를 채점하면 Kaggle q256 점수와 최대 차이 0.0069(fp16 반올림), 상관 0.9999996, top-10 순서가 같다. 묶음 v3로 Kaggle 경로를 흉내 낸 세션 모의 실행에서 SHA·지문 확인, INPUT_ROOT 아래 checkpoint 찾기, 두 job exit 0을 확인했다.
- 묶음 v3: `reviewmatch_ce_bundle.tar` 685,250,560 bytes, SHA-256 `cd43c6ea53a0ad80e583db9b1d7b5ea415b1af48379a35bb035b0ebcb8217c7b`, 소스 지문 `e86d4729…`. s2 종료 뒤 dataset 새 버전으로 올렸고(00:31 KST에 지문 확인), kernel `min536/reviewmatch-ce-s3-20261107` v1을 00:31:30 KST에 push했다(T4 ×2, s1 output을 kernel source로 붙임). push 직전 GPU 한도 13.58시간 사용(16.42시간 남음). 00:33 KST에 Kaggle에서 소스 지문 확인을 거쳐 두 job이 시작됐다. 00:37 KST에 seed 7은 update 60/2,000(35.4 pairs/s, 학습 ETA 약 1.95시간), 2번째 창은 checkpoint를 찾아 DEV 256/2,864 질의(167.3 pairs/s)를 채점했다. 끝나는 시각은 seed 7 test 채점까지 약 07:00–07:30 KST로 예상한다.
- 결합 설정은 `configs/stage6_kaggle_ce_s3.json`(C5 q128, C6 seed7, C7 w2, C8 전부)이다. 묶음을 넣은 stack이 q256 C4를 대체하는 것은 C4 대비 paired bootstrap 하한이 0보다 클 때만이다. 이 규칙은 실행 전에 정했다. 여러 후보를 같은 DEV에서 고르므로 이는 선택이지 확인이 아니다.

### s3 결과 (2026-11-07)

- 세션 종료 07:58 KST(26,797초). 두 job exit 0, 묶음 SHA·소스 지문이 push 값과 같다. `ce_results_small_s3-20261107.tar.gz`는 함께 받은 `.sha256`과 일치한다 → `runs/kaggle_ce_s3_20261107_retrieved`.
- CE 단독 DEV hits@10: seed 7 2,635 (q256 seed 42는 2,636). 2번째 창 1,419/2,864(창 1 없이 뒷부분만 본 점수라 단독으로는 약하다).
- 결합 `runs/stage6_kaggle_ce_s3_20261107`, C4 대비 paired bootstrap(10,000회, seed 42):

| 방법 | DEV hits@10 | C4 대비 R@10 | 95% 구간 | 승/패 |
|---|---|---|---|---|
| C4 q256 stack | 2,769 | — | — | — |
| C5 +q128 | 2,786 | +0.425%p | [-0.05, 0.925] | 58/41 |
| C6 +seed 7 | 2,770 | +0.025%p | [-0.55, 0.6] | 68/67 |
| C7 +2번째 창 | 2,783 | +0.35%p | [-0.25, 0.925] | 79/65 |
| C8 전부 | 2,770 | +0.025%p | [-0.675, 0.725] | 101/100 |

- 판정: 네 후보 모두 하한이 0 이하라 미리 정한 규칙에 따라 **채택하지 않는다**. 제출 후보는 q256 C4(public 0.71155) 그대로다. 도구 출력의 `adopt=True`는 S5-dense 대비 판정이며 이 규칙과 다르다.

## 후보 합집합 (2026-11-07, s4)

- 동기: s3까지의 결합은 모두 CE가 채점한 S5-dense 상위 100개 안에서만 순서를 바꿨다. DEV 4,000건 중 정답이 이 100개 밖에 있는 질의가 530건(13.3%)이고, 그중 491건은 Stage 1 BM25F 상위 200개 pool 밖이라 pool 안에서 후보를 200개로 늘려도 최대 39건만 더 들어온다.
- 추가 후보 규칙(`scripts/build_ce_extra_candidates.py` → `prepared/ce_20261107_bert_extra100`, 정답을 쓰지 않으며 DEV·test 동일): 질의마다 BERT bi-encoder(bert_top2 mean, 전체 카탈로그 내적, 동점은 카탈로그 순서) 순서에서 이미 채점한 상위 100개에 없는 앞쪽 100개. 다시 만들어도 DEV·test 배열이 바이트까지 같다.
- DEV 확인: 처음 25/50/100개가 정답을 127/178/247건 더 넣는다. 후보 안 정답은 3,470 → 3,717건(92.9%). 11-05의 LSA projection 합집합은 pool 기준 같은 100개로 212건이었고, 같은 기준에서 BERT는 233건이다. 추가 후보 중 Stage 1 pool 안에 있는 것은 DEV 5.3%, test 4.3%뿐이라 나머지는 v2 점수와 S5-dense 위치가 없다(LightGBM 결측).
- 채점(score-only): s1의 q256 checkpoint를 그대로 불러 추가 후보만 채점한다. `ce_queue`에 `candidates.columns`를 넣어 GPU 0은 1–50열(`configs/kaggle_ce_q256_extra_a.json`), GPU 1은 51–100열(`..._extra_b.json`)을 맡는다. 각 job은 DEV 200,000쌍과 test 992,900쌍이다.
- 결합(`configs/stage6_kaggle_ce_union.json`, 결과 전에 고정): C4와 같은 8특징·같은 LightGBM 설정으로 상위 100 + 추가 50(U50) 또는 + 추가 100(U100)을 DEV 5-fold 교차적합한다. 추가 후보의 `rr_score`, `rr_rank`, `s5_rank`는 pool 밖이면 결측이다. 채택 규칙: C4(2,769, public 0.71155) 대비 paired bootstrap 하한이 0보다 클 때만 제출 후보를 바꾸고, 둘 다 넘으면 DEV hits@10이 큰 쪽을 고른다. 같은 DEV에서 두 후보를 고르므로 선택이지 확인이 아니다.
- 사전 확인:
  - 111 tests OK(3개 환경).
  - 코드 수정 후 s3 결합을 다시 돌려 validation·test CSV와 `dev_ranks.npz`가 바이트까지 같다(`dev_evaluation.json`은 실행 시간 필드만 다름).
  - 추가 후보 점수 자리에 무작위 값을 넣은 연결 시험에서 U50/U100까지 끝까지 돌고 test CSV 형식 검사를 통과했다. 이때 U100은 C4와 차이가 없었다(+0.075%p [-0.5, 0.625]). 정보 없는 추가 후보가 기존 순위를 크게 해치지 않는다는 뜻이며, 성능 결과는 아니다.
  - 묶음 v4로 Kaggle 경로를 흉내 낸 CPU 모의 세션(smoke 2질의)에서 묶음 SHA·소스 지문 확인, checkpoint 찾기(`4bc3e89b…`, step 2000), 두 job이 각자의 50열을 채점하고 exit 0을 확인했다.
- 묶음 v4: `reviewmatch_ce_bundle.tar` 685,291,520 bytes, SHA-256 `88801d392982398f5ce08434efb52d671239ff4d8c491b9d6f9e84a485538503`, 소스 지문 `14fa176d…`.
- s4 시작: dataset v4가 반영된 것(BUNDLE.json 소스 지문 `14fa176d…`, 추가 후보 manifest SHA `f7af0367…`)을 확인하고 09:40:50 KST에 `min536/reviewmatch-ce-s4-20261107` v1을 push했다(T4 ×2, s1 output을 kernel source로 붙임, 직전 GPU 한도 30시간 남음). 09:41에 소스 지문 확인을 거쳐 두 job이 시작했고, 09:44부터 DEV를 GPU당 146–177 pairs/s로 채점한다. job당 약 119만 쌍이라 약 2.2시간, 끝나는 시각은 약 12:00 KST로 예상한다.
- 설정 변경(10:00 KST, 추가 후보 점수가 하나도 나오기 전): 사용자가 추가 후보를 줄이는 쪽을 원해 K=25(U25, 정답 +127건)를 넣고 판정 규칙을 바꿨다. C4 대비 하한 > 0인 union stack 가운데 **가장 작은 K**를 고르고, 더 큰 K는 작은 K를 상대로 한 paired bootstrap 하한이 0보다 클 때만 고른다. 이 비교를 위해 bootstrap 기준에 U25·U50을 더했다. 실행 중인 Kaggle 채점은 1–50열과 51–100열을 따로 내므로 K=25·50은 같은 결과에서 바로 계산된다(재실행 불필요). 이 변경으로 로컬 소스 지문은 묶음 v4(`14fa176d…`)와 달라졌지만, 바뀐 것은 결합 설정과 그 테스트뿐이고 Kaggle 채점 코드는 같다.

### 리뷰–정답 제목 단어 겹침별 후보 포함 (DEV, 로컬 집계)

| 제목 단어 겹침 | 질의 | C4 hits@10 | 상위 100 안 정답 | +추가 25 | +추가 50 | +추가 100 | 합집합 포함률 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 없음 | 29 | 3 | 3 | 8 | 9 | 14 | 58.6% |
| 25% 미만 | 629 | 215 | 339 | 70 | 98 | 137 | 75.7% |
| 25–50% | 1,989 | 1,330 | 1,788 | 45 | 65 | 90 | 94.4% |
| 50% 이상 | 1,353 | 1,221 | 1,340 | 4 | 6 | 6 | 99.5% |

- 추가 후보가 넣는 정답 247건 중 151건이 겹침 25% 미만 질의(658건)다. 이 구간의 후보 포함은 342건(52.0%) → 493건(74.9%)이 된다.
- 이 구간은 LLM API 계획([09](plan/09_llm_api_plan.md))이 어휘 사전으로 메우려던 "같은 것을 다른 말로 부르는" 실패와 같다. 추가 후보는 API 호출 없이, 리뷰를 밖으로 보내지 않고 같은 구간을 겨냥한다. 따라서 API의 남은 여지는 s4 결과를 본 뒤 다시 판단한다.

### s4 결과 (2026-11-07)

- 세션 종료 12:01 KST(8,344초). 두 job exit 0, 고정 설치 exit 0, 묶음 SHA·소스 지문이 push 값(`88801d39…`, `14fa176d…`)과 같다. `ce_results_small_s4-20261107.tar.gz`(9,054,614 bytes)는 함께 받은 `.sha256`(`0cfa618c…`)과 일치하고 묶음 안에 절대 경로·`..` 경로가 없다 → `runs/kaggle_ce_s4_20261107_retrieved`.
- DEV 채점 161.5 / 147.0 pairs/s. 추가 후보 안의 DEV 정답은 1–50열 178건, 51–100열 69건으로 준비 때 센 247건과 같다. 1–50열 안에서 정답을 1위에 놓은 질의는 bi-encoder 순서 14건, CE 55건이다.
- 결합 `runs/stage6_kaggle_ce_union_20261107`(63초), paired bootstrap(10,000회, seed 42). C4는 s3와 같은 2,769다.

| 방법 | DEV hits@10 | C4 대비 R@10 | 95% 구간 | 승/패 |
|---|---|---|---|---|
| C4 q256 stack | 2,769 | — | — | — |
| U25 (+추가 25) | 2,792 | +0.575%p | [-0.025, 1.2] | 90/67 |
| **U50 (+추가 50)** | **2,824** | **+1.375%p** | **[0.75, 2.0]** | 110/55 |
| U100 (+추가 100) | 2,796 | +0.675%p | [0.025, 1.325] | 99/72 |

- 판정(10:00 규칙): U25는 하한이 0 이하라 탈락하고 U50·U100이 통과한다. 가장 작은 통과 K는 50이고, U100은 U50보다 -0.7%p [-1.2, -0.2]로 낮아 더 큰 K로 바꿀 근거가 없다 → **U50 채택**(U25 대비로도 +0.8%p [0.275, 1.325]). 도구의 `Selected U50_stack`(최댓값 선택)과 결론이 같다. 세 K를 같은 DEV에서 골랐으므로 선택이지 확인이 아니며, 독립 확인은 public 점수뿐이다.
- 추가 후보가 top-10에 들어간 칸: DEV 7.2%(질의의 36.7%에 1개 이상), test 6.1%(32.1%). 비율이 비슷해 test에서도 같은 방식으로 작동한다고 본다.
- U50 DEV: R@1 37.225%, R@5 60.925%, R@10 70.6%, MRR@10 0.4747, R@100 90.475%. test CSV 형식 검사 통과(19,858행, 11열), SHA-256 `93c5b55d…` → 제출용 사본 `submissions/kaggle_20261107/6_s6k_u50/2024320196_final.csv`. 제출은 사용자 결정이다.
- K=100이 50보다 낮은 이유는 확인하지 않았다. 51–100열에는 정답이 69건뿐인데 질의마다 오답 후보가 50개씩 늘어난 탓으로 추정한다.
- 제출(사용자 요청, assistant CLI): 2026-11-07 13:52:57 KST, ref 58079698, 제출 직전 SHA `93c5b55d…` 재확인. **public 0.72273**으로 q256(0.71155)보다 +0.01118이다. DEV 이득(+1.375%p)과 방향이 같고 크기도 비슷하다. public은 test 일부의 점수 하나라 구간이 없다.

## 11월 7일 로컬 검수

s1–s4 결과·후보 열과 최신 제출 사본을 재검증했다. 결합에서 점수 출처와 채택 규칙을 강제한 뒤 s3의 선택은 C4, s4의 선택은 U50으로 재현됐다. U100의 뒤 50개는 top-10 7건을 추가했고, 이미 U50 후보에 정답이 있던 질의에서는 35건을 순손실했다. 오답 분해와 재현 묶음은 [검수 기록](CLAUDE_REVIEW_20261107.md)에 있다.
