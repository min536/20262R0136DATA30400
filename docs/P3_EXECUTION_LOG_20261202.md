# Track P3 실행 기록 (2026-12-04 · 12:58 KST 갱신)

> **AI 사용 금지.** 리더보드 점수로 숨은 test 정답이나 그 분포를 알아내는 제출을 금지한다. 해당 실험의 기록과 파생 내용은 AI가 열람·인용하거나 계산·판단에 사용할 수 없다.

> **기준 실행 문서:** [P3_COMPLETION_RUNBOOK_20261202.md](P3_COMPLETION_RUNBOOK_20261202.md) (P3-A·P3-B·P3-C 마무리 확정안; 확장 후속 전략은 [MASTER_PLAN_V52_20261202.md](MASTER_PLAN_V52_20261202.md))
> **프라이버시·규정:** 본 문서는 집계 수치·설정·경로·체크섬만 기록하며 리뷰 원문·개별 ID는 일절 포함하지 않는다.
> **사용자 확정 결정 & 불변 원칙:**
> - `epochs = 2` 절대 축소 금지 (`P3-A`·`P3-B` 모두 2 epoch 유지)
> - LLM API 호출 `0 / 1,000`회 보류 유지, 영문 보고서 마감 직전(12-17~18) 작성, freeze 12-10~12
> - Kaggle 제출·AWS 실행·git 커밋/push는 매번 사용자 명시 승인 후에만 수행.
> - **`D1+D2+D3` 확정 (`12-02 16:46 KST`):** `P3-B` `S0`(최소 변경 `deterministic: false`, `gc=True, micro=4, epochs=2` 불변) → `S1` → `S2` AWS 즉시 착수
> - **`D4` 확정 (`12-02 18:24 KST`, 사용자 결정):** `P3-B` test 채점 장비 = **`Kaggle T4×2` 확정** (세션 시작은 DEV 관문 통과 뒤 승인 B로 별도 확인). **`S3-6` Kaggle `fp16` probe(`≥ 512쌍`, NaN/inf 0, `corr ≥ 0.998`, `max_abs ≤ 0.25`) 실패 시 `S4`를 즉시 중단하고 보고하며 AWS로 자동 전환하지 않는다.**
> - **`D6` 확정 (`12-02 15:46 KST`):** `P3-C` A2 추가 50칸 채점을 무료 Kaggle `T4×2`에서 병행 (`15:59 KST` 시작)
> - **AWS 코드 동결:** DEV 완료까지 AWS 측 `final_project/{src,scripts,configs,tests}` (`source_fingerprint` `e1b2e85b…`) 절대 무수정 유지

---

## 0. 현재 상태 한눈에 보기 (2026-12-04 12:51 KST)

| 트랙 / 항목 | 현재 상태 | 핵심 수치 · 산출물 | 다음 일정 |
|---|---|---|---|
| **현재 제출 1위 (`P3-B K=100 + A2`)** | 🏆 **신규 1위 · 9위 TOP 10 (`Public 0.81548`!)** | **`P3-B(K=100) + A2_plus_p3c` (200후보, 20특징) + CSLS** (`k=10, λ=0.35, median`, 5/5 fold 만장일치) · DEV Primary Nested **`3,189/4,000 (79.725%)`** (`A2 3,024` 대비 **`+165`**, `P3-B K=100` 단독 `3,119` 대비 R7 **`+70`**, 5/5 fold 전승) · **Kaggle Public `0.81548` (9위 TOP 10, ref `59331000`, `12:49 KST`, `A2 0.78275` 대비 `+0.03273`, 8위 `0.82616`까지 `0.01068`)** · CSV SHA `1bd21fdd…` (`대체 = A2 0.78275`) | **`12-05` `K = 150` 완전체 완료 후 공식 최종 교체** |
| **직전 1위 (`P3-C` A2)** | **완료 · 대체 후보** | **`A2_plus_p3c` (200후보, 17특징) + CSLS** · DEV Primary Nested `3,024/4,000 (75.600%)` · Kaggle Public `0.78275` (ref `59283889`, `12-03 12:34 KST`) · CSV SHA `05e58d24…` | 대체 후보 유지 |
| **`P3-B` `S2` + `S3-1` 회수** | ✅ **`G2`·`G3` 전수 대통과 (`AWS 정지`)** | `12-02 17:20` → `12-03 11:25` 완료·`11:32` 자동 정지 (`exit 0`, `2000/2000` `5.8/s`, `Ep1 0.8302 → Ep2 0.4828`, DEV `29.1/s`, NaN/OOM 0). `S3-1` 단기 회수(`12:21→12:29`, 8분, `280원`)로 `compact.tar.gz` (`560e9745…`)·`weights_only.pt` (`13dd9b45…`)·`dev/scores.npy` (`d5a9d599…`) 회수·SHA 검증 완료. **단독 CE DEV `3,025/4,000 (75.625%)` (`G3 ≥ 2,500` 압승, `P3-A` 단독 `2,786` 대비 `+239건`!)** | 완료 |
| **`P3-B` `S3` 관문 (`R1–R3` · `C1`)** | ✅ **R1·R2·`C1` 대통과 · `R3: K=150` 확정** | **`A_add_triple` (17특징) R2 채택:** 1단 pre-CSLS **`3,121 (78.025%)`** (`+196`, `[+4.025, +5.800]`), **2단 DEV-only nested `3,152 (78.800%)` (`+195`, `+4.875%p [+4.000, +5.750]`, 258W/63L, 5/5 fold 전승)**. **Claude `C1` 독립 재계산 통과** (누출 0, 단순 z-합 `2,932 → 3,080` `+148 [+115, +181]`, 5/5 fold 승, P3-A 상관 `0.82`). **R3 마스킹(`loss ≤ 2`):** K=40/60/80/100 손실 4–16 > 2 → **`K = 150` 확정** | 완료 ([P3_CLAUDE_REVIEW_20261203.md](P3_CLAUDE_REVIEW_20261203.md)) |
| **`P3-B` `S3-6` Kaggle `fp16` probe** | ✅ **전 항목 대통과 (`39.4 pairs/s`!)** | `min536/reviewmatch-p3b-deberta-probe-20261203` (`126.5s`, **`AWS 0원`**): `1,024`쌍(`probe_batch=256`, `token_budget=32768`, `deterministic=false`), **`all_finite: true`**, **`pearson_r = 0.999980 / 0.999960`**, **`max_abs = 0.1484 / 0.1016`**, **`max_memory_allocated = 7.599 GiB`** (`≤ 13.5 GiB`), **`19.7 × 2 = 39.4 pairs/s`** | 완료 |
| **`P3-B` `S4` (Test `K=150` 채점)** | ✅ **Session 1·2 (`0..100`) 완료 · Session 3 대기** | **S1 (`0..50`) `COMPLETE`** (`6h 36m`, `42.6/s`, `e796568e…`) + **S2 (`50..100`) `COMPLETE`** (`6h 44m`, `41.8/s`, GPU0 `20.6/s` `efe27876…` + GPU1 `21.2/s` `7da79630…`, 병합 `f30002ba…`, NaN 0). **합산 `0..100` (`1,985,800`쌍) 분포 Test `mean -4.450 / std 3.800` ≈ DEV `-4.388 / 3.733` G6 일치** | **`12-05 09:00` 리셋 후 Session 3 (`100..150`, `~6.7h`)** → `12-05 ~15:45` `K=150` 완주 → `S5`/`R7` (`P3-B + A2`) |
| **자원 현황 (`12-04 11:08 KST`)** | 정상 (`AWS 정지 중`) | AWS `ku-bda-85` **`57,521원 (57.5%)` · `중지 / 0원`** (95%까지 **`37,479원 ≈ 17.65h`**, 97%까지 `18.59h` @ `2,124원/h`) · Kaggle 이번 주 잔여 추정 `~3.4h` (`12-05 09:00` +30h 리셋; S3 `6.7h` 후 **`23.3h` 잔여**) · LLM API `0/1,000` | 오늘(`12-04`) **`D5` 결정** (AWS `17.65h` 활용) + 내일(`12-05 09:00`) Session 3 착수 |

---

## 1. Phase 0 (비-BERT 패치 9건 & 번들 패키징) — 완료 (2026-12-01)

- **패치 파일:** `src/reviewmatch/{text.py, artifacts.py, neural.py, token_cache.py, cross_encoder.py, ce_queue.py}`, `tests/test_nonbert_ce.py`, `configs/{aws_ce_p3a_roberta_large.json, aws_ce_p3b_deberta_v3_large.json, aws_biencoder_p3c.json, tokens_balanced256.json}`, `scripts/{build_ce_d150_from_u50.py, package_aws_p3_deploy.py, run_aws_p3_ce.sh, run_aws_p3c_biencoder.sh}`, `operations/{biencoder_p3c.py, eval_p3_gate.py, kaggle_p3a_test_session.py, launch_kaggle_p3a_test.py}`
- **테스트 검증:** 기존 124개 + 신규 비-BERT(BERT/RoBERTa/DeBERTa-v2) 테스트 8개 = **132/132 전부 통과** (`S0-1` 후 **135/135 통과**).
- **준비 번들 (로컬 `prepared/`, Git 제외):**
  - `deploy_aws_p3b_deberta_20261201.zip` (`45 MB`, SHA-256 `f519ee4a8c7f8e32b2a5f0ab80fdc1565c07f2276dc8ef7b473f8b1307873098`)
  - `deploy_aws_p3c_overlay_20261201.zip` (`6.6 KB`, SHA-256 `9674f3c75bb8c11369e9a589be5e52beed167f0f8bea24632f1391eb11e2bce3`)

---

## 2. Track P3-A (`FacebookAI/roberta-large`) — 완료 (**Public `0.76664`, 16위 · 신규 최종 후보**)

### 2.1 AWS SageMaker `ku-bda-85` (`ml.g6.2xlarge`, NVIDIA L4 24GB `bf16`) 학습 + DEV 전체 150

- **모델 & 고정 Revision:** `FacebookAI/roberta-large` (`722cf37b1afa9454edce342e7895e588b6ff1d59`), `balanced256` (`256+256`, `double_sep=True`, `pad_id=1`, `structured-pipe-v1`), `epochs=2`, `queries_per_update=16`, `microbatch_queries=2`, `negatives=7`, `lr=1.5e-5`, `LLRD=0.90`, `warmup=0.10`.
- **실행 시각:** `2026-12-01 20:46 KST` (`11:45:56 UTC`) ~ `2026-12-02 01:34:04 KST` (`16:34:04 UTC`), 종료 코드 **`exit 0`**, 체인 `AUTO_STOP=1` 정상 정지 확인.
- **실행 환경 (`operations/preflight.json`):** `PyTorch 2.10.0+cu128`, `transformers 4.51.3`, `numpy 2.2.6`, `scipy 1.15.3`, `NVIDIA L4 (23.66 GB)`, `amp_overflow_retries = 0`.
- **성능 및 속도:**
  - **학습 (`2,000` updates, `256,000` pairs):** `10,501.9s` (**2시간 55분**, `24.4 pairs/s`). Ep1 평균 손실 `0.9987` → Ep2 `0.8322` (후반 500 step `0.7572`).
  - **DEV 전체 150 (`4,000 × 150 = 600,000` pairs):** `6,621.4s` (**1시간 50분**, `90.6 pairs/s`, `token_budget=131072`).
  - **단독 DEV 성능 (`dev_metrics.json`):** **`hits@10 = 2,786 / 4,000 (69.65%)`**, `hits@1 = 1,527`, `hits@5 = 2,421`, `hits@20 = 3,121`, `MRR@10 = 0.4765` (직전 `BERT-large s7` 단독 `2,620` 대비 **`+166 hits / +4.15%p`**).
- **로컬 회수 & 무결성 검증 (`04:25 KST`, 이후 `ku-bda-85` 즉시 `Stopped` 확인):**
  - 압축본: `runs/aws_p3a_roberta_20261201_retrieved/aws_p3a_roberta_20261201_20261201_1633_compact.tar.gz` (`563,189,986 bytes`, SHA-256 `fcfd30ccb4f1209c9a30e6c20349e9b8e5201507f20d3aa4f63179a30ebe5437` 원격 일치).
  - 핵심 산출물: `weights_only.pt` (`bf16`, `710,852,679 bytes`, SHA-256 `9034ff10c6b53c429a245aade0c3d106ff32609b096006208c527034b4b274d0`), `dev/scores.npy` (`4000×150`, SHA-256 `1bf9093de7cb4f22498ac9de26544b1ad90594b80e309822c4f147d23b6297ec`).

### 2.2 사전 등록 2단 DEV 관문 (`operations/eval_p3_gate.py`, 10,000회 paired bootstrap, seed 42) — **통과 (`two_stage_pass: true`)**

- 산출물: `runs/eval_p3a_gate_20261202/gate_summary.json` (실행 `37.6s`).
- 기준선 재현: `M3` pre-CSLS = `2,853 / 4,000`, `M3 + CSLS` (DEV-only 5-fold nested) = `2,876 / 4,000`.

| 변형 (DEV 4,000, 동일 5-fold) | 특징 수 | 1단 pre-CSLS (vs `M3 2,853`) | 2단 post-CSLS nested (vs `M3+CSLS 2,876`) | 승/패 (2단) | 판정 |
|---|---:|---|---|---:|---|
| **`A_add_triple` (`M3 + P3-A`, 전체 150)** | 14 | **2,925** (`+72`, `+1.800%p`, `[+1.025, +2.575]`) | **2,957 (73.925%)** (**`+81`**, **`+2.025%p`**, **`[+1.250, +2.825]`**) | 171 / 90 | **PASS** |
| `B_meanz_large` (대형 CE z-평균) | 11 | 2,912 (`+59`, `+1.475%p`, `[+0.750, +2.200]`) | 2,937 (73.425%) (`+61`, `+1.525%p`, `[+0.825, +2.225]`) | 131 / 70 | **PASS** |
| *(진단)* `diag_A_masked_top60_p3a` (`M3+CSLS top-60` 마스킹) | 14 | 2,935 (`+82`, `+2.050%p`, `[+1.275, +2.825]`) | **2,971 (74.275%)** (`+95`, `+2.375%p`, `[+1.600, +3.125]`) | 166 / 71 | **PASS** *(손실 0, 오히려 +14)* |

- `A_add_triple` outer fold별 (`M3+CSLS` → `M3+P3-A+CSLS`): `564→590`, `579→596`, `591→591`, `584→605`, `558→575` (**5/5 fold 전승·무패**).

### 2.3 무료 Kaggle `T4×2` Test 전체 150 (`2,978,700` pairs) 채점 — **완료 및 검증 통과**

- **커널 / 데이터셋 (모두 Private):** `min536/reviewmatch-p3a-roberta-test-20261202` (`scriptVersionId=376834340`, `NvidiaTeslaT4` × 2) / `min536/reviewmatch-p3a-roberta-test-20261202-data` (~724 MB).
- **실행 시각 & 소요:** `2026-12-02 04:30 KST` 시작 → `~13:45 KST` **`COMPLETE`** (`elapsed_seconds = 33,277.0s` = **9시간 14분 37초**, `exit_codes = [0, 0]`).
- **64쌍 교차정밀도(`AWS bf16 ↔ Kaggle T4 fp16`) DEV 프로브 통과:**
  - GPU 0 (`cols 0..75`): `pearson_r = 0.999966`, `max_abs_error = 0.0762`, `mean_abs_error = 0.0256` (`44.9 pairs/s`, `33,193.7s`, SHA-256 `5091ef651aa842ec2e2d9708585a5b8e162309ae2c5902bb5478adf151c1e17d`)
  - GPU 1 (`cols 75..150`): `pearson_r = 0.999950`, `max_abs_error = 0.1133`, `mean_abs_error = 0.0336` (`49.0 pairs/s`, `30,415.1s`, SHA-256 `b24ecee4c32d7e8044530dc590001ac5b0a8b5c27668507dd2a15923dfff8fbd`)
- **로컬 회수 & 병합 검증 (`runs/kaggle_p3a_roberta_test_20261202_retrieved/`):**
  - 병합 산출물: `test_scores_19858x150.npy` (`(19858, 150) float32`, 결측·NaN 0건, cols 0..75 평균 `-2.9755` vs cols 75..150 `-4.7545`, SHA-256 `0bc1e54b60a3b75546e220a19d24f94885edd2fb8809ced257e93c1d293af0c9`).

### 2.4 `M3 + P3-A + CSLS` Primary(`DEV+Test` bank) 5-fold Nested 검증 & Kaggle Public 제출 (**`0.76664`, 16위 돌파!**)

- **산출물:** `runs/p3a_csls_candidate_20261202/2024320196_final.csv` → `submissions/candidates_20261202/p3a_csls/2024320196_final.csv` (`19,858`행 · 11열 · 질의 순서 일치 · 행당 고유 카탈로그 ID 10개 검증 통과 `valid: true`, SHA-256 `8f17fb445f49d860b24aa0d6aedea8a9c6730c3352e885bc4e8e0cba29ec19c5`).
- **Kaggle 제출 결과 (`2026-12-02 14:09:44 KST` / `05:09:44 UTC`, 사용자 승인 후 CLI 제출, `ref 59238092`, `COMPLETE`):**
  - **Public Recall@10: `0.76664`** (**16위**, 직전 18위에서 2계단 상승; 15위 `0.77147`까지 `0.00483`, 13위 `0.77530`까지 `0.00866`).
  - vs 이전 순수 DEV 검증 `M3 + CSLS` (`0.75073`): **`+0.01591 (+1.591%p)`**.
  - 두 DEV 관문을 통과한 구성은 `M3 + P3-A + CSLS`다.
- **Primary(`DEV fold f + 19,858 Test` bank) 5-fold Nested CSLS 결과 (`runs/p3a_csls_candidate_20261202/summary.json`):**
  - **`M3 + P3-A + CSLS` Primary Nested:** **`2,976 / 4,000 (74.400%)`** — **5/5 fold 만장일치 `k=10, lam=0.5, pad=median`** 선택 (`nested 2,976 == full_dev 2,976`, 과적합 갭 0!).
  - vs `M3 + CSLS` Primary Nested (`2,879`, Public `0.75073`): **`+97 hits (+2.425%p)`**, 95% CI **`[+1.65%p, +3.23%p]`**, **`177W / 80L`**.
  - vs `M3` (`2,853`, Public `0.74005`): **`+123 hits (+3.075%p)`**, 95% CI **`[+2.25%p, +3.93%p]`**, **`210W / 87L`**.
  - Test 허브 통계 개선: `distinct_top1` `15,457 → 16,803` (`max_top1_share` `9 → 5`), `distinct_top10` `45,027 → 48,933`.
  - 기존 `M3 + CSLS` (`0.75073`) 제출본 대비 `top-1` 일치율 `68.30%` (`6,294`건 변동), `top-10` 평균 겹침 `7.5517`개.

---

## 3. 자원 실측 현황 (2026-12-02 확인)

- **과목 AWS 공식 비용 대시보드 (`09:58 KST` 확인):**
  - `ku-bda-85` 누적 사용액 (`P3-A` 5시간 전체 포함): **`15,548원 / 100,000원` (`15.5%`)**.
  - 자동 정지 한도 `97%` (`97,000원`) 기준 잔여 **`81,452원` (`81.5%p` ≈ `ml.g6.2xlarge` 45–48시간)** (`~1,750원/hr`).
  - 목표: `95–97%` 구간 적중 시 과목 공지(`421962`) **+2% Extra Credit** 확보.
- **Google Colab (`W` 계정, `10:05–10:19 KST` 점검):** Pay-As-You-Go `42.93` 유닛 확인, 고아 T4 세션 정리 완료(`활성 세션 없음`). 자동 클릭 시 `reCAPTCHA`·`CreateAssignment` 대기 발생 및 AWS 예산이 45시간 이상 남아 **AWS L4 주력 유지**.

---

## 4. Track P3-C (Bi-Encoder) 완료 및 2단 관문 결과 (`13:08 ~ 13:50 KST`)

- **기동:** `ku-bda-85` 1차 `Failed`(재고 부족, 0원) → 2차 `13:07 KST` **`InService`** (`50GB EBS` 중 23GB 여유).
- **트러블슈팅 & 실행:** 1차 실행에서 `micro=128`이 L4 22.04 GiB를 2 MiB 초과해 OOM → `operations/biencoder_p3c.py`와 `configs/aws_biencoder_p3c.json`에 `gradient_checkpointing: true` 및 OOM 텐서 해제 추가(로컬·AWS 동기화, SHA-256 `746aae55…`) 후 `micro=128` 풀 배치로 재실행.
- **결과 (`exit 0`, 총 `1,352.2s` = 22분 32초, `40.1 q/s`, 손실 `5.522 → 0.494/0.569`):**
  - **전체 50,000상품 DEV Recall@10:** **`2,217 / 4,000 (55.425%)`** (기존 `bert_top2` `1,103 / 27.575%` 대비 **2배 상승**).
  - **기존 150후보 내 단독 Recall@10:** **`2,297 / 4,000 (57.425%)`**.
  - 로컬 회수 & SHA-256 검증 완료 (`runs/aws_p3c_biencoder_20261202_retrieved/p3c_biencoder_compact.tar.gz`, `209,643,331 bytes`, SHA `f31ee7e7a000490e8e53d611fc9e75dced330583329fde1ce5f3662048da7df0`; `dev_cosines.npy` SHA `87df755f…`, `test_cosines.npy` SHA `e3347433…`).
- **2단 DEV 관문 (`runs/eval_p3ac_gate_20261202/gate_summary.json`, 기존 150후보 불변 조건) — 미채택:**
  - `P3C_replace_dense` on `M3`: pre-CSLS `2,857 (+4)`, post-CSLS `2,887 (+11, CI [-0.35, +0.925])` → **FAIL**
  - `P3C_add_dense_triple` on `M3`: pre-CSLS `2,858 (+5)`, post-CSLS `2,883 (+7, CI [-0.45, +0.775])` → **FAIL**
  - `A_plus_P3C_replace_dense` on `M3+P3-A`: pre-CSLS `2,925`, post-CSLS `2,947` (`-10` vs `A_add_triple 2,957`) → **미채택**
  - `A_plus_P3C_add_dense_triple` on `M3+P3-A`: pre-CSLS `2,933`, post-CSLS `2,926` (`-31` vs `2,957`) → **미채택**
  - **결론:** 기존 150후보 내 재정렬에는 `M3+P3-A+CSLS (2,957)` 유지. 단, 50k 단독 `55.43%` 검색기 자산은 후보 밖 누락 정답(352건) 회수 진단에 즉시 투입.

### 4.1 Phase A (`P3-C` 50k 누락 정답 352건 회수 진단 · 로컬 Mac MPS, **AWS 0원**) — **대통과 (`+185 / 352` 회수!!)**

- **실행:** `operations/p3c_extra_recall_diag.py --batch-size 128` (`runs/p3c_extra_diag_20261202/summary.json`, 소요 `1,573.0s` = 26분, **AWS `0원`**).
- **AWS `bf16` 대비 600,000쌍 정밀도 교차검증 통과:** `pearson_r = 0.999965`, `max_abs_error = 0.01105`, `mean_abs_error = 0.00112`, 로컬 50k 단독 `hits@10 = 2,220` (AWS `2,217`).
- **기존 150후보(`3,648 / 4,000 = 91.200%`, 누락 `352`건) 밖 추가 후보 회수 실측:**

| 추가 후보 수 (`P3-C` 50k) | 회수된 누락 정답 (352건 중) | 누락 회수율 | 신규 후보 천장 (4,000건 중) | 천장 상승 |
|---|---:|---:|---:|---:|
| **`+10`칸** (160후보) | **`+96`건** | `27.27%` | `3,744` (`93.600%`) | `+2.400%p` |
| **`+20`칸** (170후보) | **`+118`건** | `33.52%` | `3,766` (`94.150%`) | `+2.950%p` |
| **`+30`칸** (180후보) | **`+142`건** | `40.34%` | `3,790` (`94.750%`) | `+3.550%p` |
| **`+40`칸** (190후보) | **`+167`건** | `47.44%` | `3,815` (`95.375%`) | `+4.175%p` |
| **`+50`칸** (200후보) | **`+185`건** | **`52.56%`** | **`3,833` (`95.825%`)** | **`+4.625%p`** |
| `+100`칸 (250후보) | `+231`건 | `65.62%` | `3,879` (`96.975%`) | `+5.775%p` |
| `+200`칸 (350후보) | `+277`건 | `78.69%` | `3,925` (`98.125%`) | `+6.925%p` |

- **사전 관문 (`+50`칸 회수 `≥ +100건`):** **`+185건`으로 압도적 PASS (`pass_gate_plus50_ge_100: true`)!**
- **캐시 저장:** `runs/p3c_extra_diag_20261202/{catalog_mean.npy, dev_mean.npy, dev_extra50_rows.npy, dev_extra50_cosines.npy}` (50k 카탈로그 캐시 완료 → Test 19,858건 추가 50칸 추출은 로컬 MPS 약 **8.5분**).

---

## 5. Track P3-B (`microsoft/deberta-v3-large`, `epochs=2` 고정) 스모크 진단 (`13:41 KST~`)

- **사전 발견 1 (Protobuf 충돌 해결):** `--system-site-packages` 환경의 구버전 `protobuf 6.33.6`이 신규 `sentencepiece` (`gencode 7.36.1`)와 충돌(`VersionError`) → `runtime/bin/pip install --upgrade --ignore-installed --no-deps protobuf`로 해결(`AutoTokenizer` 정상 로드 확인).
- **사전 발견 2 (L4 22.04 GiB VRAM 실측):**
  - `gc=False, micro=2` 및 `gc=True, micro=4` → 최악 511토큰에서 OOM.
  - `gc=False, micro=1` → 단일 511토큰 벤치마크(`19.54 GiB`)는 통과했으나, 실제 `ce_queue` 학습 2번째 업데이트(`width=512` 패딩 + AdamW 상태 적재 후)에서 **522 MiB 초과 OOM** 확인 → **L4에서 `gradient_checkpointing: true` 필수 확정**.
- **사전 발견 3 (🔥 5.4배 속도 병목 100% 원인 입증 & 최종 L4 실측):**
  - `torch.use_deterministic_algorithms(True, warn_only=True)`: **`1.5 ~ 1.6 pairs/s`** (2 epoch 시 **~45–47시간** 함정 — `DeBERTa-v3` 상대위치 `gather` 역전파의 deterministic 저속 폴백).
  - **`torch.use_deterministic_algorithms(False)` + `gradient_checkpointing=True` (`m.train()` 최종 실측):**
    - `micro=4, w=512`: 피크 `11.01 GiB`, `5.68 pairs/s` (`12.52h`) / `w=456 (실제 평균)`: 피크 `10.32 GiB`, `6.85 pairs/s` (**`10.39h`**).
    - `micro=2, w=512`: 피크 `8.76 GiB`, `5.66 pairs/s` (`12.57h`) / `w=456 (실제 평균)`: 피크 **`8.47 GiB`**, **`6.92 pairs/s`** (**`10.28h`** — 메모리·패딩·속도 모두 최적!).
    - DEV 추론 (`w=456` 실측): **`29.3 pairs/s`** (`DEV full-150` 60만 쌍 **~5.7시간**, `DEV top-60` 24만 쌍 **~2.3시간**).
  - **인스턴스 정지 (`14:11 KST` → `14:16 KST` 공식 대시보드 `중지 / 0원` 확인):** `ku-bda-85` 누적 **`17,804원 / 100,000원` (`17.8%`)**, 97% 한도까지 **`79,196원` (`79.2%p` ≈ 44–45시간)** 잔여. 확장 계획은 [MASTER_PLAN_V52_20261202.md](MASTER_PLAN_V52_20261202.md) 및 [P3_COMPLETION_RUNBOOK_20261202.md](P3_COMPLETION_RUNBOOK_20261202.md)로 이관.

---

## 6. P3 완료 준비 (`S0-1..3`, `S0-7`, `S0-8`) 및 `P3-C A2` 사전 등록 (`S7-1`, `S7-2`) — `2026-12-02 15:57 KST`

> **사전 등록 시점 보증:** 아래 `S0-8` (규칙 R1–R7 및 `S0-2` 설정 확정)과 `S7-2` (`R6`·A2 융합 설계)는 **`P3-B` DEV 점수 생성 전(AWS `Stopped` 상태)** 및 **`S7-3` Kaggle A2 채점 시작 전**에 기록·확정한다 (`2026-12-02 15:57 KST`).

### 6.1 `S0-1 ~ S0-3`, `S0-7` 로컬 준비 및 검증 완료 (`AWS 0원`)

- **`S0-1` (`deterministic` 플래그 추가):**
  - `src/reviewmatch/artifacts.py`: `seed_everything(seed, warn_only=False, deterministic=True)` — `False`일 때 `torch.use_deterministic_algorithms(False)` 호출, 반환 receipt에 `"deterministic": bool(deterministic)` 기록. 기본값 `True` 유지로 기존 config·P3-A 동작 불변.
  - `src/reviewmatch/cross_encoder.py` (`train_cross_encoder`) & `src/reviewmatch/ce_queue.py` (`run`): `trial.get("deterministic", plan.get("deterministic", True))` 전달 및 training receipt 기록.
  - `tests/test_nonbert_ce.py`: 신규 테스트 3건 추가 (`test_seed_everything_default_deterministic_true`, `test_seed_everything_deterministic_false`, `test_train_cross_encoder_records_deterministic_in_receipt`).
  - **전체 테스트 통과:**
    - `PYTHONPATH=src .venv-rerank/bin/python -m unittest discover -s tests`: **`Ran 135 tests — OK (skipped=34)`**
    - `PYTHONPATH=src .venv-neural/bin/python -m unittest discover -s tests`: **`Ran 135 tests — OK (skipped=9)`** (신규 3건 포함 전 neural 테스트 통과)
- **`S0-2` (`P3-B` config & 실행 래퍼):**
  - `configs/aws_ce_p3b_deberta_v3_large.json`: `max_session_seconds: 75600` (`reserve_seconds: 1800`), `checkpoint_seconds: 2700`, `deterministic: false`. (`gradient_checkpointing: true`, `micro_batch_size: 4`, `epochs: 2`, lr, LLRD, negatives=7, 256+256 입력 길이 불변).
  - `configs/aws_ce_p3b_smoke_resume.json` (신규): 동일 본문에서 `max_session_seconds: 500`, `reserve_seconds: 250`, `checkpoint_seconds: 60`만 변경.
  - `scripts/run_aws_p3_ce.sh`: DeBERTa용 `protobuf` 갱신(`--upgrade --ignore-installed --no-deps`) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 추가.
  - **검증 완료:** 두 config 모두 `ce_queue --dry-run` 정상 통과(`gpu_executed: false`, `depth: 150`), `bash -n scripts/run_aws_p3_ce.sh` 구문 통과.
- **`S0-3` (`operations/eval_p3_gate.py` 확장):**
  - `--baseline-ce <name>` 추가 (예: `--baseline-ce p3a` → 기준선을 `M3+P3-A` pre-CSLS `2,925` / DEV-only nested `2,957`로 비교).
  - `diag_B_masked_top{K}_{last_name}` 추가 (`nan_aligned_mean_z`: top-K 내 유한 항목만으로 마스킹된 CE를 표준화한 뒤, 동일 top-K 마스크 위에서 나머지 전체-150 대형 CE z-점수의 평균/표준편차 모멘트에 정합시켜 K/K+1 경계 단차를 제거하고, K=150에서는 정확히 `mean(zscore)`로 환원).
  - `diag_A_masked_top{K}_{last_name}` NaN 전파 버그 수정 (`finite_triple`: 기존 `triple`의 `np.max`가 `gap` 열 전체를 `NaN`으로 만들고 `pool_ranks`가 마스킹 칸에 `K+1..150`을 부여하던 결함을 `finite_ranks` + `np.nanmax`로 수정해 top-K 밖 3열 모두 정확히 `NaN` 유지).
  - **재현 검증 완료:**
    - 기본 모드(`--ce-dev p3a=…`): M3 `2,853 / 2,876`, `A_add_triple` `2,925 / 2,957`, `B_meanz_large` `2,912 / 2,937` **기존 `runs/eval_p3a_gate_20261202/gate_summary.json`과 100% 일치**. (`diag_A_masked_top60_p3a` `2,930 / 2,958`, `diag_B_masked_top60_p3a` `2,915 / 2,943`).
    - `--baseline-ce p3a` 모드: 기준선 **`2,925 / 2,957` 정확 재현**.
- **`S0-7` (`P3-B` AWS overlay 번들):**
  - 경로: `prepared/deploy_aws_p3b_overlay_20261202.zip` (`27,068 bytes`)
  - **SHA-256:** `718e046f6fdc87657966f33965f330dff2597b1106dcdd230b074d72d449a82a`
  - 포함 파일 (기존 `deploy_aws_p3b_deberta_20261201.zip` 대비 binding 대상 `src/scripts/configs/tests` 변경·추가 8건 전체):
    - `final_project/configs/aws_biencoder_p3c.json` (`48060bbd…`)
    - `final_project/configs/aws_ce_p3b_deberta_v3_large.json` (`cc10a155…`)
    - `final_project/configs/aws_ce_p3b_smoke_resume.json` (`6a249b00…`)
    - `final_project/scripts/run_aws_p3_ce.sh` (`23e79827…`)
    - `final_project/src/reviewmatch/artifacts.py` (`02067f98…`)
    - `final_project/src/reviewmatch/ce_queue.py` (`bbe74352…`)
    - `final_project/src/reviewmatch/cross_encoder.py` (`0275a124…`)
    - `final_project/tests/test_nonbert_ce.py` (`1b5d2185…`)
- **`S0-8` (사전 등록 확정 기록 — `2026-12-02 15:57 KST`):**
  - [P3_COMPLETION_RUNBOOK_20261202.md](P3_COMPLETION_RUNBOOK_20261202.md) §4 규칙 **R1–R7** 및 위 **`S0-2` `P3-B` config (`cc10a155…`)** 를 `P3-B` DEV 점수 생성 전에 공식 사전 등록 완료.
  - `S2` 시작 이후 DEV 완료까지 AWS 측 `final_project/{src,scripts,configs,tests}` 변경 금지(동결).

### 6.2 `S7-1` Test 추가 50칸 추출 완료 & `S7-2` A2/R6 융합 설계 사전 등록 (`2026-12-02 15:57 KST`)

- **`S7-1` 실행 (`operations/p3c_extra_recall_diag.py --batch-size 128 --include-test`, 로컬 Mac MPS, `401.3s` = 6분 41초, `49.5 seq/s`, AWS `0원`):**
  - AWS `bf16` 대비 Test 교차검증 (앞 2,000 × 150 = 300,000쌍): **`pearson_r = 0.999967`**, `max_abs_error = 0.01160`, `mean_abs_error = 0.00111`.
  - 정합성 검증 (DEV `4,000 × 50`, Test `19,858 × 50`): 기존 150후보와 겹침 **`0`건**, 행 내 중복 **`0`건**, 코사인 단조성 위반 **`0`건**, 전 항목 유한(`finite`).
  - 산출물 SHA-256 (`runs/p3c_extra_diag_20261202/`):
    - `dev_extra50_rows.npy` `(4000, 50) int32`: `4a20d31d4a5fc8937ad74afa09af1d89a29a8265f48b0e13f1a405e013547093`
    - `dev_extra50_cosines.npy` `(4000, 50) float32`: `968703039c792637f8864c8d42ca079ce177b2b239d6b4b192e0c31e94160a02`
    - `test_extra50_rows.npy` `(19858, 50) int32`: `beff09f93ef7a6fe8ac9c8650ad11afd1ddd80ed0a6d179a6a903611afa0e52c`
    - `test_extra50_cosines.npy` `(19858, 50) float32`: `3e8a17408aeb293c6a901e6fd8539ebb0aade2fe8d421d78b0fa44647acca510`
- **`S7-2` A2 (`200`후보 = 기존 `0..149` + `P3-C` 추가 `150..199`) & `R6` 사전 등록 (`S7-3` Kaggle 채점 전 확정):**
  1. **추가 50칸(`cols 150..199`)의 M3 11특징 처리 (`src/reviewmatch/ce_fusion.py` `union_features` + `pool_lookup` 규칙 확장, DEV/Test 완전 동일):**
     - `ce_score`, `ce_rank`, `ce_gap_to_top` (BERT-base s42 CE): `0..149`만 채점 → `150..199`는 3열 모두 **`NaN`** (`finite_triple`).
     - `rr_score`, `rr_rank` (Stage 5 v2 reranker): `pool_lookup(pool, pool_scores, cand200)` — Stage 1 top-200 풀에 있으면 해당 값, 없으면 **`NaN`**; `rr_rank = finite_ranks(rr)`.
     - `dense_cosine`, `dense_rank` (기존 fine-tuned BERT dense): 로컬 50k 임베딩으로 200후보 전체 정확 계산 (`dense_cosines`, 결측 0), `dense_rank = pool_ranks(dense_200)`.
     - `s5_rank`: `0..99`는 `1..100`, `100..199`는 `pool_lookup(pool, pool_position, ...)` (Stage 1 top-200 밖은 **`NaN`**).
     - `large_s7_score`, `large_s7_rank`, `large_s7_gap` (BERT-large s7 CE): `0..149`만 채점 → `150..199`는 3열 모두 **`NaN`** (`finite_triple`).
  2. **`P3-A` (RoBERTa-large) 3특징 (`p3a_score`, `p3a_rank`, `p3a_gap`):**
     - 동일 가중치(`9034ff10…`)로 `150..199`까지 채점하여 200후보 전체 결측 0 (`triple(p3a_200)`).
  3. **`P3-C` 코사인 특징 포함 여부 — 고정 2변형 사전 등록 (추가 탐색 없음):**
     - **`A2_base` (14특징):** `M3(11, 위 union_features 결측 규칙) + P3-A(3, 전 200후보)`.
     - **`A2_plus_p3c` (17특징):** `A2_base(14) + P3-C triple(3, 전 200후보)`. 단, `0..149`와 `150..199` 간 경계 정밀도 단차를 없애기 위해 200후보 전체의 `P3-C` 코사인은 동일 로컬 임베딩(`catalog_mean.npy @ {dev,test}_mean.npy`, AWS `bf16` 대비 DEV `r=0.999965` / Test `r=0.999967`)으로 일관 산출한다.
     - **변형 선택 규칙 (R1/R2 준용):** R1 2단(1단 pre-CSLS `2,925`, 2단 DEV-only nested `2,957` 대비 모두 paired bootstrap 95% 하한 > 0)을 모두 통과한 변형 중 2단 hits가 높은 쪽(동률이면 특징 수가 적은 `A2_base`)만 R4(`primary nested 2,976` 대비 95% 하한 > 0)로 판정한다.
  4. **후보 200개에서의 CSLS 처리:**
     - 기존 31점 격자(`identity` + `k ∈ {1,3,10} × λ ∈ {0.1,0.2,0.35,0.5,0.75} × pad ∈ {median,p10}`)를 `(N_bank, 200)` 행렬에 그대로 적용(폴드별 전체 `N_fold × 200` std 정규화, primary bank = `DEV fold f (800×200) + Test (19,858×200)`, aux bank = `DEV-only (4,000×200)`).
  5. **`R6` (`P3-B` 결합 시 추가 50칸 처리):**
     - `P3-B`와 A2가 모두 통과해 R7 결합판을 만들 때, 추가 50칸(`cols 150..199`)의 `P3-B` 특징은 DEV/Test 모두 **`NaN`**으로 둔다(변형 A는 `finite_triple`, 변형 B는 `nan_aligned_mean_z`). `P3-B`는 P3 범위 내에서 추가 50칸을 채점하지 않는다.
- **`S7-3` Kaggle `T4×2` A2 추가 50칸 채점 착수 (`2026-12-02 15:59 KST`, 무료 Kaggle `T4×2`, AWS `0원`):**
  - 기존 프라이빗 데이터셋 `min536/reviewmatch-p3a-roberta-test-20261202-data` (`weights_only.pt` SHA `9034ff10…`, `deploy_bundle.bin` SHA `e485394e…`) 재사용 + 경량 4.8 MB 추가 데이터셋 `min536/reviewmatch-p3a-extra50-20261202-data` (`extra_manifest.json` SHA `417efb45…`) 업로드(`status: ready`).
  - 프라이빗 커널 **`min536/reviewmatch-p3a-extra50-20261202`** (`NvidiaTeslaT4`, GPU 0 `cols 0..25` + GPU 1 `cols 25..50`, 64쌍 `bf16↔fp16` probe 게이트 포함, DEV 20만 + Test 99.29만 = 119.29만 쌍) 푸시 및 **`KernelWorkerStatus.RUNNING`** 확인 (`15:59 KST`, 예상 완료 `~19:40 KST`).
  - **AWS 상태:** 변경 없음 (`ku-bda-85` `Stopped` 유지, `17,804원 / 17.8%`). `S1`/`S2`는 `D1+D3` 명시 승인 대기 중.

### 6.3 `S0-4 ~ S0-6` 완료, `S1` (`G1` 전수 통과) 및 `S2` 본 실행 착수 (`2026-12-02 16:46 ~ 17:21 KST`)

- **`S0-4 ~ S0-6` 로컬 완료 (`AWS 0원`, `operations/` 전용 — binding 불변):**
  - `S0-4` (`operations/build_p3b_test_topk.py`): `runs/p3b_test_topk_order_20261202/` 생성 (`reordered_test_candidates_19858x150.npy` SHA `b7cf7060…`, `col_order_19858x150.npy` SHA `8bbbeeb2…`). 상위 10칸이 0.75073 M3+CSLS CSV(`db6f596b…`)와 **19,858/19,858행 100% 일치**.
  - `S0-5` (`operations/launch_p3b_test_topk.py` + `operations/kaggle_p3a_test_session.py` `np.isfinite` NaN 가드 + `seed_everything(..., warn_only=True)` + `probe_batch=256`·`token_budget=32768` 본 채점 동일 배치 probe + GPU별 `torch.cuda.max_memory_allocated()` / `pairs/s` 기록 + `max_vram_gib=13.5` 상한 게이트(초과 시 `--token-budget 16384` 재probe) + `--target kaggle` 기본 2분할 + `--col-start/--col-end` 다세션 분할 + `--reuse-dataset` + `--probe-only` 1,024쌍 `S3-6` 지원): 소형 DeBERTa CPU 드라이런(Kaggle `S3-6` 2-워커 512+512=1,024쌍 probe, `--reuse-dataset` `S4` 2분할, NaN 주입 probe 거부) 전수 통과 (`D4 = Kaggle T4×2` 확정 `18:24 KST` 반영; `S3-6` probe 실패 시 `S4` 중단·보고, AWS 자동 전환 금지).
  - **내일(`12-03`) `S3` AWS 회수 세션 일정 반영:** `S2` 종료·`AUTO_STOP=1` 확인 후, **`S3-1` 단기 AWS 회수 세션**(`ku-bda-85` Start → compact tar(`weights_only.pt` + `dev/scores.npy` + `operations`) 로컬 다운로드 및 `.sha256` 대조 → 즉시 Stop 및 비용 대시보드 `Stopped` 재확인, 약 5–10분)을 수행한 뒤 로컬 `S3` 관문 → `S3-6` Kaggle `fp16` probe로 이어간다.
  - `S0-6` (`operations/build_p3_final_submission.py`): P3-B/A2 미투입 시 P3-A `0.76664` 후보 CSV SHA **`8f17fb445f49d860b24aa0d6aedea8a9c6730c3352e885bc4e8e0cba29ec19c5` 바이트 단위 100% 재현** (`2,925 / 2,957 / 2,976`).
- **`S1` AWS 스모크·재개 시험 (`D1+D3` 승인 `16:46 KST` → `InService 16:51 KST`) — `G1` 전수 통과:**
  - 시작 전 비용 대시보드 확인 (`16:47 KST`): `ku-bda-85` `17,804원 (17.8%)`, `중지 / 0원`.
  - 디스크 점검 & 사용자 승인 정리: 초기 `19G / 49G` → 로컬 SHA 회수 완료된 P3-A `state_00002000_*.pt` (`4.0 GB`) + P3-C `state_00000375_*.pt` (`1.4 GB`) 삭제 승인·적용 후 **`24G` 여유 확보 (`≥ 20 GB` 통과)**.
  - overlay 적용 (`deploy_aws_p3b_overlay_20261202.zip`, SHA `718e046f…`): AWS·로컬 `source_fingerprint()` **`e1b2e85b59c1def621352e2531accf5a657eee8ea5f699f40af6e95a62c572ec` 100% 일치** (이후 DEV 종료까지 AWS binding 폴더 동결).
  - **`S1-4` `SMOKE_ROWS=64 DEV_ONLY=1`:** `EXIT_CODE = 0`, `OOM = 0` (`microbatch_queries = 4`), `NaN = 0`, `amp_overflow_retries = 0`, `deterministic: false`, **피크 VRAM `18,830 MiB` (`18.39 GiB` < `20 GiB`)**, 학습 8스텝 `5.5 pairs/s` (`187.0s`), DEV 64질의(9,600쌍) **`29.3 pairs/s`** (`327.5s`), `weights_only.pt` `870,257,675 bytes` (`bf16`).
    - *`18.39 GiB` 피크 구간 확인:* `smoke64` 모니터 셀은 전체 실행의 단일 최대치만 집계해 구간 분리 로그는 없으나, 동일 설정(`micro=4, gc=True, expandable_segments=True`)의 `S2` 학습 구간(`update 1~100`, 5분 간격 9회 연속 `nvidia-smi`)이 전 회차 `12,830 MiB` (`12.53 GiB`)로 일정하므로 **`18,830 MiB` (`18.39 GiB`) 피크는 DEV 채점 구간(`token_budget=65536`, `pairs_per_batch=512`)에서 발생한 값**이다.
  - **`S1-5` `--smoke 128 --train-only` 재개 시험:** 1차 **`PASS1_EXIT = 75`** (세션 reserve 일시정지) → `--new-session` 2차 **`PASS2_EXIT = 0`**, `complete: true`, **`completed_steps = 16`**, **`loss_len = 16`**, `all_finite: true`, `deterministic: false`, `microbatch_queries = 4`, **`5.7 pairs/s`**. 임시 `smoke64`/`resume128` `state_*.pt` 정리 후 디스크 **`23G` 여유** 확보.
- **`S2` 본 실행 착수 (`2026-12-02 17:20:24 KST`, `ku-bda-85`, `ml.g6.2xlarge` NVIDIA L4):**
  - 명령: `AUTO_STOP=1 DEV_ONLY=1 nohup bash final_project/scripts/run_aws_p3_ce.sh /home/ec2-user/anaconda3/envs/pytorch/bin/python configs/aws_ce_p3b_deberta_v3_large.json runs/aws_p3b_deberta_20261202 > operations/s2_launch.log 2>&1 < /dev/null &` (`PID 56573`).
  - 모니터 노트북 셀(`Untitled.ipynb`, `while pgrep -f '[r]un_aws_p3_ce.sh'`) 가동 확인 (`conda_python3 | Busy`). AWS 측 `final_project/{src,scripts,configs,tests}` (`source_fingerprint` `e1b2e85b…`)는 DEV 완료까지 동결 유지.
  - 초기 실측 (`17:21:32 KST`): **GPU `100%`, VRAM `12,830 MiB` (`12.53 GiB`), `update 1/2000 loss 2.1331 pairs/s 6.0`**.
  - **`G2a` 속도 게이트 통과 (`18:01:32 KST` / `09:01:32 UTC` 관측, `18:02 KST` 확인):**
    - **`update 100` 로그 (`operations/ce_run.log`):** `p3b_deberta_v3_large_q256: update 100/2000 loss 2.0283 pairs/s 5.8` (관측 시각 **`18:01:32 KST`**, `17:56:32` 시점은 `update 50`, `100×128÷5.8 ≈ 36m47s` 경과 기준 `~17:58 KST` 완료). 직전 `update 50/2000` (`17:41:32 KST` 관측)은 `loss 2.0461`, `pairs/s 5.8`.
    - **GPU / VRAM (`nvidia-smi`):** GPU 사용률 **`100%`**, `update 100` 시점 VRAM **`12,830 MiB` (`12.53 GiB`)**, **`S2` 시작~`update 100` 최대 VRAM = `12,830 MiB` (`12.53 GiB`)** (08:21:32~09:01:32 UTC 5분 간격 9회 연속 동일, OOM/NaN 0).
    - **`G2a` 판정:** `5.8 pairs/s ≥ 5.0 pairs/s` → **PASS (계속 진행)**.
    - **실측 속도 기반 완료 예상 재계산:** 학습 `256,000쌍 ÷ 5.8 pairs/s = 44,138s` = **`12.26h`** (`17:21 KST` 시작 → **`12-03 ~05:37 KST` 학습 종료**) + DEV full-150 `600,000쌍 ÷ 29.3 pairs/s = 20,478s` = **`5.69h`** (**`~11:18 KST` DEV 종료**) + 압축·자동정지 ~5분 → **`12-03 ~11:25 KST` 자동 정지** (총 ~18.0h, 가용 20.5h 내 단일 세션 완주).
    - **공식 비용 대시보드 실측 (`18:02 KST` → `18:55 KST`):** `18:02` `20,313원 (20.3%)` → `18:55` **`22,189원 (22.2%)`**, 실시간 단가 **`2,124원/h`**, 97%까지 `35.2h` 잔여. 현 단가(`2,124원/h`) 기준 `S2` 완료 시 누적 약 **`~57.2%` (`~57,200원`)**, 95%까지 잔여 약 **`~17.8h`** (97%까지 `~18.8h`) 예상 → `D4=Kaggle` 확정에 따라 전량 `D5`용으로 보존.
    - **추가 진행·자동 정지 검증 (`19:01 KST` 최종 원격 확인):** `update 150` `loss 0.7580` (`5.8/s`) → `update 200` `loss 0.9736` (`5.8/s`) → **`update 250/2000` `loss 0.7249` (`5.8 pairs/s`, GPU `100%`, VRAM `12,830 MiB` 고정)**, 45분 체크포인트(`state_00000246_*.pt` `4.9 GB`, `keep_checkpoints=1`) 정상 생성 및 디스크 `18 GB` 여유 확인. `/proc/56573/environ`에서 `AUTO_STOP=1`, `DEV_ONLY=1` 및 `aws sagemaker describe-notebook-instance → InService` 권한 검증 완료.

### 6.4 `S7-3` Kaggle A2 회수·검증 완료 & `S7-4` 200후보 관문 전면 대통과 (`2026-12-03 03:03 ~ 04:51 KST`, **AWS `0원`**)

- **`S7-3` Kaggle `T4×2` 채점 완료 & 로컬 회수 (`runs/kaggle_p3a_extra50_20261202_retrieved/`):**
  - 커널: `min536/reviewmatch-p3a-extra50-20261202` — **`KernelWorkerStatus.COMPLETE`**, `elapsed_seconds = 12,375.9s` (**3시간 26분 16초**), `exit_codes = [0, 0]`, **AWS `0원`**.
  - `bf16 ↔ fp16` DEV 교차정밀도 프로브 통과:
    - GPU 0 (`cols 0..25`): `pearson_r = 0.999966`, `max_abs_error = 0.0762`, `mean_abs_error = 0.0256`, DEV/Test `51.4 pairs/s`
    - GPU 1 (`cols 25..50`): `pearson_r = 0.999950`, `max_abs_error = 0.1133`, `mean_abs_error = 0.0336`, DEV `49.1` / Test `48.3 pairs/s`
  - 병합 산출물 SHA-256 일치 검증:
    - `dev_extra50_scores_4000x50.npy` `(4000, 50) float32`, 전 항목 유한, `[-9.1406, +7.0273]`, 평균 `-4.0633`, SHA-256 `e399d3ed803df7d69fae2846427fa82ecff51cc6606f5c7baa44e17a8659d58e`
    - `test_extra50_scores_19858x50.npy` `(19858, 50) float32`, 전 항목 유한, `[-9.2109, +7.3398]`, 평균 `-4.4866`, SHA-256 `a00da266e8710881e32cc84a7b3eaeab5cece29659112a0d32bad6057e8ce3a3`
  - 진단 (`P3-A` 단독 200후보): `150후보 2,786` → `200후보 2,787` (`+1`, `81W / 80L`) — 단독 정렬에서는 추가 50칸의 81건 회수와 80건 위양성이 상쇄됨.
- **`S7-4` 200후보 융합 관문 (`operations/build_p3_final_submission.py`, 사전 등록 `S7-2` 2변형 고정 평가, 10,000회 paired bootstrap, seed 42) — 두 변형 모두 PASS · `A2_plus_p3c` 채택 확정!**
  - 로컬 Mac RAM(스왑 14 GB) 보호를 위해 `operations/build_p3_final_submission.py`에 행-배치 내적(`batched_gather_dots`) 및 폴드별 단일 `Bank` 순회·중간 객체 해제를 적용(수치 100% 동일, AWS binding 미변경) 후 순차 실행.

| 변형 (200후보, 동일 5-fold) | 특징 수 | R1 1단 pre-CSLS (vs `2,925`) | R1 2단 DEV-only nested (vs `2,957`) | R4 Primary nested (vs `2,976`) | 추가 50칸 top-10 진입(Primary) | 판정 |
|---|---:|---|---|---|---|---|
| 기준선 `M3 + P3-A + CSLS` (150후보) | 14 | 2,925 (73.125%) | 2,957 (73.925%) | 2,976 (74.400%) | 0 | 현재 Public `0.76664` |
| `A2_base` (`runs/eval_a2_base_20261203`) | 14 | **2,956** (`+31`, `+0.775%p [+0.150, +1.425]`, 98W/67L) | **2,996 (74.900%)** (`+39`, `+0.975%p [+0.275, +1.700]`, 127W/88L) | **3,014 (75.350%)** (`+38`, `+0.950%p [+0.250, +1.675]`, 125W/87L, 5/5 만장일치 `k=3, λ=0.5, median`, full_dev `3,014`) | `+57` (기존 150 `-19`) | R1·R4 PASS (차순위) |
| **`A2_plus_p3c` (`runs/eval_a2_plus_p3c_20261203`)** | **17** | **2,977 (74.425%)** (**`+52`**, **`+1.300%p [+0.650, +1.975]`**, 121W/69L) | **3,009 (75.225%)** (**`+52`**, **`+1.300%p [+0.575, +2.025]`**, 136W/84L) | **3,024 (75.600%)** (**`+48`**, **`+1.200%p [+0.500, +1.900]`**, 131W/83L, 최종 `k=3, λ=0.5, median`, full_dev `3,028`) | **`+59`** (기존 150 `-11`) | **사전 규칙 채택 (`S7-4` PASS!)** |

- **`A2_plus_p3c` 채택 근거 및 세부 검증:**
  - **사전 등록 `S7-2` 선택 규칙:** R1 1·2단을 모두 통과한 두 변형 중 2단 hits가 높은 **`A2_plus_p3c` (`3,009 > 2,996`)** 선택 → R4 Primary Nested **`3,024 / 4,000 (75.600%)`** (`+48`, 95% CI 하한 `+0.500%p > 0`) 통과!
  - **5/5 Outer Fold 전승 (vs `P3-A` `2,976`):** `595→598 (+3)`, `598→612 (+14)`, `599→603 (+4)`, `605→619 (+14)`, `579→592 (+13)` (**5/5 fold 무패·전승**, `A2_base`는 4/5 fold).
  - **메커니즘 규명 (보고서 핵심 근거):** 150후보 내에서는 미채택이던 `P3-C` 코사인 3특징이 200후보에서 `A2_base` 대비 `+13`(2단) / `+10`(Primary) 추가 이득을 낸 이유는, 추가 50칸(`cols 150..199`)에서 기존 `ce_base`·`large_s7`가 `NaN`인 상황에서 `P3-C`가 200후보 전체를 결측 없이 연속 커버해 LightGBM이 추가 50칸의 진짜 정답(`+59`건)과 위양성(기존 150 손실 `-19 → -11` 축소)을 분리할 수 있었기 때문이다.
  - **Test 허브 통계 개선 (vs `P3-A 0.76664`):** `distinct_top1` `16,803 → 17,629` (`+826`), `distinct_top10` `48,933 → 49,280` (전체 50k의 98.56%), `max_top10_occurrence` `47 → 39`. `P3-A` CSV 대비 `top1_agreement = 84.79%` (`3,021`건 변동), `top10_mean_overlap = 8.0256`.
  - **산출물 (미제출, `C3` 및 `R7` 대기):**
    - `A2_plus_p3c` CSV: `runs/eval_a2_plus_p3c_20261203/2024320196_final.csv` (`19,858`행 · 11열 · `valid: true`, SHA-256 `05e58d245bd9f35e769790df28a99aed9fcf26f87b6d2795ca16500e2f1cebe7`)
    - `A2_base` CSV (대조 기록): `runs/eval_a2_base_20261203/2024320196_final.csv` (`valid: true`, SHA-256 `94f6b655296ef5e19ef882eeb6732ef18450ce3f0785e2f73ec047a7125b758b`)
  - **다음 단계 (런북 `S7-5`·`R7` 준수):** ① `S7-5` **`C3` (Claude 독립 재계산)** 확인, ② `R7` 규칙에 따라 `P3-B`의 관문 기준선은 그대로 `M3+P3-A+CSLS (2,925 / 2,957 / 2,976)`로 유지하고, 오늘 `P3-B` 완료 후 `P3-B` 단독판과 **`P3-B + A2` 결합판 (`R6` NaN 규칙)**을 `A2_plus_p3c (3,024)`과 `R7` paired bootstrap으로 비교해 최종 제출 후보를 확정한다(제출은 사용자 승인 C 후 1회).

### 6.5 `P3-B` `S2` 완료(`G2` 전수 통과) · `S3-1` 회수 · `S3` 2단 관문 대통과 (`2026-12-03 11:25 ~ 12:35 KST`)

- **`S2` 본 실행 완료 & `G2` 전수 통과:**
  - **시각:** `2026-12-02 17:20:24 KST` 착수 → `12-03 05:40 KST` 학습 2,000스텝 완료(`44,188.5s` = **12시간 16분 29초**, `5.8 pairs/s`) → `11:24 KST` DEV 전체 150 완료(`29.1 pairs/s`, 약 `5h 44m`) → `11:25 KST` 압축·`exit 0`·`auto_stop` → `11:32 KST` (`02:32 UTC`) SageMaker **`Stopped`** · 대시보드 **`57,241원 (57.2%) · 중지 / 0원`** 확인 (`S1+S2` 총 `39,437원`).
  - **`G2` 전 항목 PASS (`training.json` / `dev_metrics.json` / `operations/ce_exit_code.txt`):**
    - `completed_steps = 2,000`, `loss_len = 2,000`, `all_finite = true` (NaN 0), `amp_overflow_retries = 0`, `deterministic: false`, `microbatch_queries: 4`
    - **`Ep1` 평균 손실 `0.8302` → `Ep2` 평균 손실 `0.4828`** (`Ep2 < Ep1` PASS, 후반 500 `0.4905`; 참고: `P3-A` `0.9987 → 0.8322`)
    - `dev_metrics.json` 생성, `exit 0`, 대시보드 `Stopped` 확인.
- **`S3-1` 단기 AWS 회수 세션 (`12:13 Start → 12:21 InService → 12:29 Stop`, 실가동 8분, `280원`):**
  - 회수 직후 대시보드 (`12:34 KST`): **`57,521원 (57.5%) · 중지 / 0원`** (95%까지 **`37,479원 ≈ 17.65h`**, 97%까지 `39,479원 ≈ 18.59h` @ `2,124원/h`).
  - 로컬 회수 & SHA-256 일치 검증 (`runs/aws_p3b_deberta_20261202_retrieved/`):
    - `aws_p3b_deberta_20261202_20261203_0224_compact.tar.gz` (`659 MB`): SHA-256 `560e9745f981cc4bda77bf458f4a8a0da798d32fd5e10624e63e392042c0ada1` (원격 `.sha256` 완전 일치)
    - `checkpoint/weights_only.pt` (`870,257,675 bytes`, `bf16`): SHA-256 `13dd9b45d66bdca11cc9013af935b256582fd1144d30f542f75eb120ade2ef42` (`training.json` 일치)
    - `dev/scores.npy` (`(4000, 150) float32`, 전 항목 유한, `[-9.6875, +8.375]`, 평균 `-5.1485`): SHA-256 `d5a9d599b5b648d86b0fdebb2873424f6cfaa00f6fa89c120bed6ccaa3de5164`
- **`G3` 단독 CE 성능 (`≥ 2,500` 기준 압도적 PASS):**
  - **`P3-B` 단독 DEV `hits@10 = 3,025 / 4,000 (75.625%)`**, `hits@1 = 1,755`, `hits@5 = 2,686`, `hits@20 = 3,309`, `MRR@10 = 0.5380`
  - 비교: `BERT-large s7` 단독 `2,620` → `P3-A RoBERTa-large` 단독 `2,786` → **`P3-B DeBERTa-v3-large` 단독 `3,025` (`P3-A` 단독 대비 `+239건 / +5.975%p`!)**
- **`S3` 2단 DEV 관문 (`operations/eval_p3_gate.py --baseline-ce p3a`, `runs/eval_p3b_gate_k{40,60,80,100}_20261203/`, 10,000회 paired bootstrap, seed 42):**

| 변형 (DEV 4,000, 동일 5-fold) | 특징 수 | R1 1단 pre-CSLS (vs `2,925`) | R1 2단 DEV-only nested (vs `2,957`) | Full 대비 손실 (`R3 ≤ 2`) | 판정 |
|---|---:|---|---|---:|---|
| 기준선 `M3 + P3-A` (150후보) | 14 | `2,925` (`73.125%`) | `2,957` (`73.925%`) | — | 현재 Public `0.76664` |
| **`A_add_triple` (`M3 + P3-A + P3-B`, 전체 150)** | **17** | **`3,121` (`78.025%`)** (**`+196`**, `+4.900%p [+4.025, +5.800]`, 268W/72L) | **`3,152` (`78.800%`)** (**`+195`**, **`+4.875%p [+4.000, +5.750]`**, 258W/63L) | **`0`** | **R1·R2·R3 채택 (`K = 150`)** |
| `B_meanz_large` (대형 CE z-평균, 전체 150) | 11 | `3,031` (`+106`, `[+1.950, +3.375]`) | `3,046` (`+89`, `[+1.525, +2.925]`, 150W/61L) | — | R1 PASS (R2 차순위, `-106`) |
| `diag_A_masked_top40_p3b` | 17 | `3,110` (`+185`, PASS) | `3,141` (`+184`, `[+3.775, +5.425]`, PASS) | `-11` (`> 2`) | R3 미달 |
| `diag_A_masked_top60_p3b` | 17 | `3,122` (`+197`, PASS) | `3,141` (`+184`, `[+3.750, +5.475]`, PASS) | `-11` (`> 2`) | R3 미달 |
| `diag_A_masked_top80_p3b` | 17 | `3,118` (`+193`, PASS) | `3,136` (`+179`, `[+3.600, +5.375]`, PASS) | `-16` (`> 2`) | R3 미달 |
| `diag_A_masked_top100_p3b` | 17 | `3,118` (`+193`, PASS) | `3,148` (`+191`, `[+3.900, +5.650]`, PASS) | `-4` (`> 2`) | R3 미달 |

- **사전 등록 `R1–R3` 최종 판정:**
  - **R1:** `A_add_triple`, `B_meanz_large` 모두 1·2단 통과 (`95%` 하한 `+4.000%p > 0`).
  - **R2:** 2단 hits 상위 **`A_add_triple` (`3,152` vs `3,046`, 5/5 fold 전승 `[625 (+35), 627 (+31), 636 (+45), 645 (+40), 619 (+44)]`)** 채택!
  - **R3:** `K = 40/60/80/100` 모두 `A_add_triple` 전체(`3,152`) 대비 손실이 `4~16`건(`> 2`)이므로 사전 규칙에 따라 **`K = 150` (전체 150후보 채점) 확정**.
- **`C1` Claude 독립 재계산 통과 (`2026-12-03 12:41 KST`):**
  - 파일 무결성(`d5a9d599…`, `13dd9b45…`, 5-shard 병합 일치), 누출 없음(train 16,000 vs DEV 4,000 vs test 19,858 질의·정답 상품 0겹침, 4,000행 질의/후보 순서 M3 캐시와 100% 일치), 단독 `3,025 / 1,755 / 2,686 / MRR 0.538` 완전 일치.
  - LightGBM 비사용 독립 검산(leave-one-fold-out z점수 가중합): `M3 + P3-A` **`2,932`** → `M3 + P3-A + P3-B` **`3,080`** (**`+148`**, `214W / 66L`, 95% CI `[+115, +181]`, 5/5 fold 전승). `P3-A` vs `P3-B` 질의별 상관 `0.82`로 높은 상보성 확인.
  - **`K = 150` 확정 제약 반영:** Test 297.9만 쌍 채점은 L4 기준 ~28h이며 Kaggle `T4×2` 속도는 `S3-6`에서 최초 실측 예정(세션 3개 이상, 이번 주 잔여 + `12-05 09:00` 리셋 활용). `DeBERTa 20k`는 20k test까지 150후보(추가 ~28h)를 넣기 어려워 `D5` 및 `S4` 일부 AWS 분담 여부는 `S3-6` `T4×2` 실측 속도·fp16 정밀도 결과를 보고 판단.
- **다음 단계:** **`S3-6` Kaggle `T4×2` `fp16` probe** (`1,024`쌍, `probe_batch=256`, `token_budget=32768`, `VRAM ≤ 13.5 GiB`, `deterministic: false`, `AWS 0원`) 로컬 패키징 완료 → 사용자 승인 즉시 업로드·실행. (실패 시 `S4` 중단·보고, AWS 자동 전환 금지).

### 6.6 `S3-6` Kaggle `T4×2` `fp16` Probe 전 항목 대통과 (`2026-12-03 12:46 ~ 12:51 KST`, **AWS `0원`**)

- **업로드 & 실행:**
  - Private 데이터셋 (`898 MB`, 이후 `S4` 전 세션 `--reuse-dataset` 재사용): `min536/reviewmatch-p3b-deberta-probe-20261203-data` (`manifest_sha256` `6bd2a37e…`, `weights_only.pt` `13dd9b45…`, `deploy_bundle.bin` `f519ee4a…`, `reordered_test_candidates.npy` `19858×150`, `dev_probe_64x150.npy`).
  - Private 커널 (`NvidiaTeslaT4 × 2`): `min536/reviewmatch-p3b-deberta-probe-20261203` — **`KernelWorkerStatus.COMPLETE`**, 총 `126.5s` (**2분 7초**, `exit_codes = [0, 0]`, **AWS `0원`**).
  - 회수 경로: `runs/kaggle_p3b_probe_20261203_retrieved/session_summary.json`.
- **실측 결과 (본 채점 동일 배치 `probe_batch = 256`, `token_budget = 32768`, `deterministic = false`):**

| 워커 (`Tesla T4`, `fp16`) | 검사 쌍 (`64×8`) | `all_finite` | `pearson_r` (`≥ 0.998`) | `max_abs_error` (`≤ 0.25`) | `mean_abs_error` | `max_memory_allocated` (`≤ 13.5 GiB`) | `max_reserved` | 실측 속도 (`pairs/s`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **GPU 0** (`cols 0..75`) | 512 | **`true`** | **`0.999980`** | **`0.1484`** | `0.0207` | **`7.599 GiB`** | `8.768 GiB` | **`19.7`** |
| **GPU 1** (`cols 75..150`) | 512 | **`true`** | **`0.999960`** | **`0.1016`** | `0.0212` | **`7.599 GiB`** | `8.768 GiB` | **`19.7`** |
| **합계 (`T4×2`)** | **1,024** | **NaN/inf 0** | **PASS** | **PASS** | — | **PASS (`16384` 축소 불필요)** | — | **`39.4 pairs/s`** |

- **`S4` (`K = 150`, `2,978,700`쌍) 실측 기반 분할 일정 & `D5` 재계산:**
  - **총 `K = 150` 소요:** `2,978,700 ÷ 39.4 pairs/s = 75,602s` = **`21.00시간`** (AWS L4 단일 `29.1/s` 대비 **1.35배 빠름**, 기존 28h 추정 대비 **7시간 단축!**).
  - **권장 3세션 분할 (`--reuse-dataset`, 세션당 50열 = GPU당 25열, `~7.0h/세션`, 12h 한도 대비 5시간 안전 여유):**
    - **Session 1 (`cols 0..50`):** `~7.0h` (오늘 `12-03` 오후~밤, 이번 주 잔여 `~17h` 내)
    - **Session 2 (`cols 50..100`):** `~7.0h` (오늘 밤~`12-04` 새벽, 이번 주 잔여 내 — 합계 `14.0h ≤ ~17h`)
    - **Session 3 (`cols 100..150`):** `~7.0h` (`12-05 09:00` 리셋 직후 → `12-05` 오후 `K = 150` 완주! 리셋 30h 중 **`23.0h` 잔여**)
  - **`D5` 영향 재계산:** `K=150`이 `28h`가 아니라 **`21.0h`** 로 확인되어, `12-05` 리셋 후 잔여 Kaggle **`23.0h`** 안에 `20k` 모델의 `K=150` Test(`21.0h`)도 물리적으로 다시 수용 가능해짐(AWS 잔여 `17.65h`로 `DeBERTa 20k` 학습 `~15.6h` + `95–97%` 가산점 구간 적중 가능). 단, 2분 probe(512쌍) 기반 추정의 불확실성을 고려해 [P3_CLAUDE_REVIEW_20261203.md](P3_CLAUDE_REVIEW_20261203.md) 권고대로 **Session 1 실측 속도를 확보한 뒤 Session 2 열 수와 `D5`를 결정**한다.
- **`S4` Session 1 (`cols 0..50`) Kaggle `T4×2` 완료·회수·G6 검증 (`2026-12-03 13:45 ~ 20:21 KST`, 회수 `22:22 KST`, `AWS 0원`):**
  - **커널 (Private):** `min536/reviewmatch-p3b-deberta-test-s1-20261203` (`NvidiaTeslaT4 × 2`, `--reuse-dataset min536/reviewmatch-p3b-deberta-probe-20261203-data`, **`KernelWorkerStatus.COMPLETE`**, `exit_codes = [0, 0]`, 총 **`23,759.9s` = 6시간 36분 0초**).
  - **실측 속도 & 내부 Probe (`1,024`쌍):**
    - GPU 0 (`cols 0..25`, `496,450`쌍): **`21.6 pairs/s`** (`23,020.0s`), probe `r = 0.999980`, `max_abs = 0.1484`, VRAM `7.599 GiB`, SHA `c41b5306d8888ac1341c79381a1866984ddb0ba9070cebead41915a1ba793ee0` (로컬 일치)
    - GPU 1 (`cols 25..50`, `496,450`쌍): **`21.0 pairs/s`** (`23,670.7s`), probe `r = 0.999960`, `max_abs = 0.1016`, VRAM `7.599 GiB`, SHA `72f43cdda17c8594ddc144c5c74b177d36288f46396674d36711c271d3981150` (로컬 일치)
    - **합산 Test 실측 속도:** **`42.6 pairs/s`** (느린 GPU 1 기준 `42.0/s` → **전체 `K = 150` 소요 `~19.8h` 확정**, probe 추정 `21.0h`보다 `1.2h` 더 빠름!).
  - **병합 & 분포 검증 (`runs/kaggle_p3b_test_s1_20261203_retrieved/test_scores_cols_0_50.npy`):**
    - shape `(19858, 50) float32`, 전 항목 유한(NaN 0), SHA-256 `e796568e4f0486637ac43b3e1c513ccb7108936a2d94f7a88a00dfa9d7bbd895`.
    - 동일 `M3+CSLS` 정렬 기준 DEV top-50과 분포 일치 확인: `cols 0..25` Test `mean -1.828 / std 3.911` vs DEV `-2.004 / 3.876`; `cols 25..50` Test `-4.194 / 3.582` vs DEV `-4.286 / 3.559`; 전체 `cols 0..50` Test `-3.011 / 3.932` vs DEV `-3.145 / 3.892`.
  - **`S4` Session 2 (`cols 50..100`) Kaggle `T4×2` 완료·회수·G6 검증 (`2026-12-03 23:10 ~ 12-04 05:55 KST`, 회수 `11:07 KST`, `AWS 0원`):**
    - Private 커널: `min536/reviewmatch-p3b-deberta-test-s2-20261203` (`NvidiaTeslaT4 × 2`, `--reuse-dataset`, **`KernelWorkerStatus.COMPLETE`**, `exit_codes = [0, 0]`, 총 **`24,254.6s` = 6시간 44분 15초**).
    - GPU 0 (`cols 50..75`, `496,450`쌍): **`20.6 pairs/s`** (`24,155.2s`), probe `r = 0.999980`, `max_abs = 0.1484`, VRAM `7.599 GiB`, SHA `efe2787670989c2d38ee9426e8e6dc0e2ab3baac799832f96a4d55a225bac46c` (로컬 일치).
    - GPU 1 (`cols 75..100`, `496,450`쌍): **`21.2 pairs/s`** (`23,401.6s`), probe `r = 0.999960`, `max_abs = 0.1016`, VRAM `7.599 GiB`, SHA `7da796302673825e94d90a18e4a83469b0f53ae4987c67e34f441432030555c7` (로컬 일치).
    - 합산 Test 실측 속도 **`41.8 pairs/s`**. 병합 `runs/kaggle_p3b_test_s2_20261203_retrieved/test_scores_cols_50_100.npy` (`(19858, 50) float32`, NaN 0, SHA `f30002ba1cd77b2cb1f9cfeef1b1b64fdc5fd4f6dd26b9fe7ad2927763716dd7`).
    - 분포 검증 (`G6`): `cols 50..75` Test `-5.423 / 3.221` vs DEV `-5.284 / 3.232`; `cols 75..100` Test `-6.354 / 2.783` vs DEV `-5.979 / 2.928`; 누적 `cols 0..100` Test **`-4.450 / 3.800`** vs DEV **`-4.388 / 3.733`** (전 구간 단조 감소·분포 정상 일치).
    - **남은 일정:** 내일 **`12-05 09:00 KST` 리셋 직후 Session 3 (`cols 100..150`, `~6.7h`)** 착수 → **`12-05 ~15:45 KST` `K = 150` 완주** (리셋 30h 중 **`23.3h` 잔여**) → `S5` / `R7` (`P3-B K=150 + A2_plus_p3c`) → `C2` → 공식 최종 교체. 오늘(`12-04`)은 **`D5` (잔여 AWS `17.65h` 활용)** 결정·준비 가능.
- **`P3-B (K=100) + A2_plus_p3c` 중간판 검증 & Kaggle Public `0.81548` (9위 TOP 10!) 제출 (`2026-12-04 12:45 ~ 12:50 KST`):**
  - `runs/p3b_test_k100_20261204/test_scores_cols_0_100.npy` (`(19858, 100)`, SHA `b15ed2cb…`) 병합 및 `restore_150_from_topk` 라운드트립 100% 일치 확인 후, 로컬 CPU(`AWS 0원`)에서 `P3-B(K=100)` 단독(`runs/eval_p3b_k100_standalone_20261204`)과 `P3-B(K=100)+A2_plus_p3c` 결합(`runs/eval_p3b_k100_plus_a2_20261204`) 순차 평가.
  - **`P3-B(K=100)` 단독 (150후보, 17특징):** pre-CSLS `3,118` / DEV-only `3,148` / Primary Nested **`3,119 (77.975%)`** (vs `A2 3,024` `+95 [+1.425, +3.350]`, R4 PASS).
  - **`P3-B(K=100) + A2_plus_p3c` 결합 (200후보, 20특징, `R6` NaN 규칙):** pre-CSLS **`3,152`** / DEV-only **`3,181`** / Primary Nested **`3,189 / 4,000 (79.725%)`** (5/5 fold 만장일치 `k=10, λ=0.35, median`, `nested == full_dev 3,189`, 5/5 fold 전승 `[631, 640, 635, 656, 627]`; vs `A2 3,024` **`+165 / +4.125%p [+3.250, +5.025]`**, vs `P3-B K=100` 단독 `3,119` R7 **`+70 / +1.750%p [+1.150, +2.375]`** — 기존 150 적중 `3,128` + 추가 50칸 적중 **`+61`건**).
  - **Kaggle CLI 제출 (`12:49:28 KST` / `03:49:28 UTC`, 사용자 승인, `ref 59331000`, `COMPLETE`):**
    - 사본: `submissions/candidates_20261204/p3b_k100_plus_a2/2024320196_final.csv` (`19,858`행 `valid: true`, SHA `1bd21fdd2d4154e05c41a4dfd0eb2b7985367a7c42e88e7f0ec4dd5b7578af4e`).
    - **Public Recall@10: `0.81548` — 리더보드 9위 (TOP 10 진입!!, 이전 14위에서 5계단 수직 상승)**
    - 직전 `A2 (0.78275)` 대비 **`+0.03273`**, `P3-A (0.76664)` 대비 **`+0.04884`**, `M3+CSLS (0.75073)` 대비 **`+0.06475`**, 10위(`0.80471`) 대비 `+0.01077`, 8위(`0.82616`)까지 `0.01068`.
    - *(이 중간판 점수로 파라미터를 조정하지 않으며, 사전 등록 `R3` 공식 완전체 `K=150`은 예정대로 `12-05` Session 3 후 완성.)*
- **`A2` (`A2_plus_p3c`) `C3` 독립 검증 & Public `0.78275` 제출 반영 ([P3_CLAUDE_REVIEW_20261203.md](P3_CLAUDE_REVIEW_20261203.md)):**
  - Claude `C3` 전 항목 일치 확인 후 사용자 승인으로 `12:34:54 KST` (`03:34:54 UTC`) CLI 제출 (`ref 59283889`, SHA `05e58d24…`, `submissions/candidates_20261203/a2_plus_p3c/2024320196_final.csv` 사본 보관 일치) → **Public `0.78275` (`P3-A 0.76664` 대비 `+0.01611`, R5 통과)**. 이후 `12-04` `P3-B(K=100)+A2` (`0.81548`)로 교체(대체 후보 유지).

---

## 7. 현재 상황 종합 정리 & `P4` / `D5` 의사결정 자료 (2026-12-04 12:58 KST)

### 7.1 점수 상승 궤적 & 리더보드 위치 (`2026-12-04 12:50 KST` 기준)

| 단계 / 모델 | 후보 / 특징 | DEV Primary Nested (4,000) | Kaggle Public R@10 | 순위 | CSV SHA-256 (앞 8자리) · ref |
|---|---:|---:|---:|---:|---|
| `M3` (`U50 + BERT-large s7`) | 150 / 11 | `2,853` (`71.325%`) | `0.74005` | 21위 | `1a4c8f98` · ref `59084926` |
| `M3 + CSLS` | 150 / 11 | `2,879` (`71.975%`) | `0.75073` | 19위 | `db6f596b` · ref `59093352` |
| `P3-A` (`M3 + RoBERTa-large + CSLS`) | 150 / 14 | `2,976` (`74.400%`) | `0.76664` | 16위 | `8f17fb44` · ref `59238092` |
| `P3-C A2` (`A2_plus_p3c + CSLS`) | 200 / 17 | `3,024` (`75.600%`) | `0.78275` | 14위 | `05e58d24` · ref `59283889` |
| **`P3-B (K=100) + A2_plus_p3c + CSLS`** | **200 / 20** | **`3,189` (`79.725%`)** | **`0.81548`** | **9위 (TOP 10!)** | **`1bd21fdd` · ref `59331000`** |

- **리더보드 간격 (`12-04 12:50 KST`):** 10위 `0.80471` (`+0.01077` 앞섬) · **우리 9위 `0.81548`** · 8위 `0.82616` (`-0.01068`) · 7위 `0.83472` (`-0.01924`) · 6위 `0.83805` (`-0.02257`) · 5위 `0.84902` (`-0.03354`) · 1위 `0.87048`.
- **보유 핵심 산출물 (로컬 SHA 검증 완료):**
  - `P3-A` 가중치 `9034ff10…`, DEV 150 `1bf9093d…`, Test 150 `0bc1e54b…`
  - `P3-C` Bi-Encoder 50k 캐시 `runs/p3c_extra_diag_20261202/`, `A2` `P3-A` extra-50 DEV `e399d3ed…` / Test `a00da266…`
  - `P3-B` (`DeBERTa-v3-large`, 2ep) 가중치 `13dd9b45…` (Private Kaggle 데이터셋 `min536/reviewmatch-p3b-deberta-probe-20261203-data` 업로드 완료), DEV 150 `d5a9d599…`, Test `cols 0..50` `e796568e…`, Test `cols 50..100` `f30002ba…`, 병합 `cols 0..100` `b15ed2cb…`

### 7.2 `K = 150` 실효성 진단 & 남은 DEV 오답 811건 해부 (`12-04 12:53 KST`)

- **`K = 100 + A2` vs `K = 150 + A2` (DEV 4,000 실측, 동일 5-fold):**
  - `M3+CSLS` `cols 100..150` 구간 내 DEV 정답은 **22건뿐**이며, 그중 `P3-B` 단독이 top-10에 올리는 건 **1건**, `A2` 결합판에서는 **`0건`**.
  - `K = 100 + A2_plus_p3c`: pre-CSLS **`3,152`** / DEV-only nested **`3,181`**
  - `K = 150 + A2_plus_p3c`: pre-CSLS **`3,144` (`-8`)** / DEV-only nested **`3,169` (`-12`, 95% CI `[-0.75%p, +0.15%p]`, `37W/49L`, 통계적 무차이)**
  - **시사점:** `S4` Session 3 (`cols 100..150`, Kaggle `~6.7h`)의 기대 Public 상승은 사실상 **`~0.000` (`±0.001`)**. 사전 규칙(`R3`) 준수 목적 외 성능 ROI는 매우 낮으므로, 동일 Kaggle 시간을 아래 `P3-B extra-50`에 쓰는 편이 압도적으로 유리함(변경 시 사용자 결정 필요).
- **현재 1위(`3,189 / 4,000`) 남은 오답 811건 분해:**
  1. **`extra-50` (`cols 150..199`, `P3-B = NaN`):** 총 `185`건 중 `61`건만 적중(`33%`) → **`124건` 누락**. (기존 150칸은 `P3-B` 포함 적중률 `85.7% = 3,128/3,648`.)
  2. **`base-150` (`cols 0..149`) 순위 실패:** **`520건`** — pre-CSLS 순위 분포: `1위 1,853`, `2–5위 977`, `6–10위 322`, **`11–15위 156`, `16–20위 101` (합 `11–20위 = 257건`!)**, `21–50위 266`, `51–100위 109`, `101–200위 49`.
  3. **200후보 밖 (천장 누락):** **`167건`** (`4.18%`, 현재 200후보 천장 `3,833 / 95.825%`).

### 7.3 가용 자원 & 마감 일정 (`2026-12-04 12:58 KST`)

| 자원 / 일정 | 현재 잔여 / 기준 | 비고 |
|---|---|---|
| **AWS `ku-bda-85` (`ml.g6.2xlarge` L4)** | **`57,521원 (57.5%)` · `Stopped / 0원`** | 95%까지 **`37,479원 ≈ 17.65h`**, 97%까지 `18.59h` (`@ 2,124원/h`). **95–97% 구간 적중 시 과목 +2% Extra Credit** |
| **Kaggle `T4×2` (무료)** | 이번 주 잔여 추정 `~3.4h` → **`12-05 09:00` `+30.0h` 리셋** | DeBERTa 실측 `41.8–42.6 pairs/s` (`50열 = ~6.7h`), RoBERTa `~94 pairs/s` |
| **Google Colab (`W` 계정)** | **`42.93` Pay-As-You-Go 유닛** | 비상 예비 또는 보조 채점 가능 (`reCAPTCHA`/세션 끊김 유의) |
| **LLM API** | **`0 / 1,000`회** (보류 유지) | 필요 시 `1,000`회 한도 내 규칙 준수 활용 가능 |
| **일정 마감** | 새 GPU 마감 `12-09 18:00` (5일 남음) | freeze `12-10~12` · 영문 보고서 `12-17~18` |

### 7.4 `D5` / `P4` 핵심 상승 후보 비교 (`12-04 14:00` Claude 적격성 감사 반영 정정)

> **정정 기록 (`12-04 14:00 KST`):** 초안 §7.4에 기재했던 `bge-reranker-*`, `bge-large`, `e5-large`는 [MASTER_PLAN_20261201.md](MASTER_PLAN_20261201.md) §3 영구 배제 및 [LMS_QA_PRETRAINED_MODELS_20261106.md](LMS_QA_PRETRAINED_MODELS_20261106.md) 금지 대상이므로 **전면 삭제**하고, 근거 없는 추정 상승폭 표기도 제거한다. P4 후보·관문·의사결정의 최신 기준 문서는 **[P4_DIRECTION_CLAUDE_20261204.md](P4_DIRECTION_CLAUDE_20261204.md)** 및 **[P4_ANTIGRAVITY_REVIEW_20261204.md](P4_ANTIGRAVITY_REVIEW_20261204.md)** 로 이관한다.

| 우선 후보 (규정 적격만) | 목표 오답 구간 | 첫 관문 / 소요 자원 | 검증 가능성 |
|---|---|---|---|
| **① `P3-B` (`DeBERTa`)로 `extra-50` (`cols 150..199`) 채점** | `extra-50` 누락 `124건` (`P3-B=NaN` 해소) | DEV `200k`쌍 `~1.3h` → 통과 시 Test `993k`쌍 `~6.6h` (Kaggle) | **100% DEV 검증** (기준 `3,189`, 열 100–150 마스킹 동일) |
| **② 리뷰 2번째 창을 `P3-B`로 채점** | `256`토큰 밖 리뷰 | DEV top-30 `~86k`쌍 `~0.6h` → 통과 시 Test `~2.8h` (Kaggle) | **100% DEV 검증** |
| **③ `google/electra-large-discriminator`** (적격성 확인 후) | `rank 11–50` `523건` (이종 백본) | 모델카드·논문 확인 + 64-query 스모크 (주의: `ElectraModel._supports_sdpa = False` → AWS L4 `bf16` 권장) | **100% DEV 검증** (`①` 반영 후 `top-50` 고정 권장) |
| **③-b `FacebookAI/xlm-roberta-large`** (모델카드·등재 후) | `rank 11–50` `523건` (이종 백본, `SDPA=True`) | 모델카드 확인 + 스모크 → AWS L4 `bf16` | **100% DEV 검증** |
| **④ `DeBERTa` 긴 입력판** (`②` 통과 시만, `384+192` 이하) | `256`토큰 밖 리뷰 | 스모크로 학습+DEV `≤ 16.5h` 보장 시만 (`384+256`은 AWS `97%` 초과 위험) | **100% DEV 검증** |
| **⑤ API 상품 보강** | 어휘 불일치 (오답 811건 중 221–300건) | **사용자 결정 (`12-04`): 5순위로 유보 (`12-07` 저녁 재판단)** | DEV 특징·후보 관문 |
| *(스킵 검토)* `S4` Session 3 (`cols 100..150`) | `cols 100..150` `22건` (top-10 진입 `0건`) | Kaggle `~6.7h` (`K=150+A2` `runs/` 아카이브 저장 예정) | `R3` 이탈 사용자 결정 필요 |

- **다음 의사결정 (상세: [P4_FINAL_PLAN_20261204.md](P4_FINAL_PLAN_20261204.md) · [P4_DIRECTION_CLAUDE_20261204.md §10–12](P4_DIRECTION_CLAUDE_20261204.md)):** 아래 §8에 사전 등록 완료.

---

## 8. Track P4 착수 — 사전 등록 규칙 & 사용자 확정 결정 (`2026-12-04 14:35 KST`, 결과 확인 전 등록)

> **기준 계획 문서:** [P4_FINAL_PLAN_20261204.md](P4_FINAL_PLAN_20261204.md) · [P4_DIRECTION_CLAUDE_20261204.md](P4_DIRECTION_CLAUDE_20261204.md) §10–§12.
> **오늘(`12-04`) 승인 범위:** ①·② Kaggle `T4×2` DEV 전용 세션 1회(잔여 `Q` 조건부) + Session 3 스킵 기록 + `K=150+A2` `runs/` 아카이브 + `ELECTRA-large`·`XLM-R-large` 적격성 문서 확인 & CPU 스모크(`ELECTRA` `structured-pipe-v1` 캐시 신규 생성).
> **미승인(별도 승인 필요):** test 채점, AWS 실행, Kaggle 제출, `git commit/push`, LLM API 호출.

### 8.1 사용자 확정 결정 (`12-04`)
1. **Session 3 (`cols 100..150`) 건너뛰기 (`R3` 이탈 공식 기록):**
   - `K=100+A2` 대비 `K=150+A2`의 DEV 실익이 없고(`cols 100..150` DEV 정답 22건 중 `A2` top-10 진입 0건), 동일 Kaggle 시간(`~6.7h`)을 `① P3-B extra-50` 등에 투입하기 위해 사전 규칙 `R3 (K=150)`에서 벗어나 Session 3을 보류한다(사용자 명시 승인).
2. **일정 개정:** GPU 작업 종료 `12-09 → 12-14 밤`, `12-15` 최종 후보 점검, `12-16` 기말고사, `12-17~18` 영문 보고서, `12-19 23:59 KST` 최종 마감. `12-05`·`12-12` 토 `09:00 KST` 각 `30h` Kaggle 리셋 활용.
3. **API 보강:** 5순위 유보 유지(`12-08` 저녁 재판단).
4. **제외 확정:** `④ DeBERTa` 긴 입력판(`384+256`, 학습만 `16.7–18.2h`로 AWS `97%` 초과), `DeBERTa 20k` 처음부터, 검색 특화 백본(`bge/e5/gte` 등).
5. **AWS `P3-B` fp32 체크포인트 보존:** AWS EBS의 `state_00002000_*.pt`는 절대 삭제하지 않는다. 다음 AWS 세션 첫 단계에서 존재·SHA를 확인하고, 있으면 거기서 `4k` 이어 학습을 시작한다(없으면 로컬 `bf16` 가중치 사용).
6. **AWS 단계 운영:** 0단계(`ELECTRA`+`XLM-R` 학습·DEV + `2k` 효과 확인 + 찐막 `P3-B 4k`, `~12–17h`) → 1단계(현 예산 `95–97%` 구간까지 새 CE test 일부, 최종 목표 `95.8%` `95,800원` + `AUTO_STOP=1`) → 2단계(추가 예산이 대시보드에 보인 뒤에만). 현재 한도(`97% = 18.59h`) 초과 작업 시작 금지.

### 8.2 사전 등록 관문 — ①·② DEV 전용 관문 (`결과 보기 전 등록`)
- **Kaggle 잔여 시간 `Q` 분기 규칙 (시작 전 Kaggle 화면 직접 확인):**
  - `Q ≥ 2.5h`: ① → ② 단일 세션 (`max_session_seconds = (Q - 0.5h) × 3600`, ① 결과 저장·flush 완료 확인 후 ② 시작)
  - `1.8h ≤ Q < 2.5h`: ①만 실행, ②는 `12-05 09:00` 리셋 직후
  - `Q < 1.8h`: 둘 다 `12-05 09:00` 리셋 뒤
- **공통 DEV 관문 기준 (`runs/eval_p3b_k100_plus_a2_20261204/`, 같은 5-fold, 10,000회 paired bootstrap, `seed 42`):**
  - **1단 (pre-CSLS):** 기준선 **`3,152 / 4,000`** 대비 `95%` 하한 **`> 0`**
  - **2단 (DEV-only aux nested CSLS):** 기준선 **`3,181 / 4,000`** 대비 `95%` 하한 **`> 0`**
  - **Primary Nested (`3,189 / 4,000`):** Test 점수가 필요하므로 **Test 채점 이후 `R4`에서 별도 검증**.
- **① `P3-B` DEV 추가 50칸 채점:**
  - 입력: `runs/p3c_extra_diag_20261202/dev_extra50_rows.npy` (`4,000×50 = 200k`쌍), `P3-B` 가중치 `13dd9b45…`, `S4` 동일 설정(`fp16`, `probe_batch=256`, `token_budget=32768`, `deterministic=false`, `all_finite`).
  - 마스킹: `P3-B`를 열 `0..100`과 `150..200`에 두고, 열 `100..150`은 test와 동일하게 `NaN` 마스킹.
- **② `P3-B` 리뷰 2번째 창 DEV 채점:**
  - 입력: `DeBERTa-v3-large` 토크나이저로 [build_review_window.py](../scripts/build_review_window.py)를 실행해 `balanced256_w2` 생성(1번째 창 바이트 일치 필수). 2번째 창이 비어 있지 않은(`length > 6`) DEV 질의만 채점.
  - 후보: 현재 최고 스택(`runs/eval_p3b_k100_plus_a2_20261204/scores.npz` `dev_scores`, OOF·CSLS 전) 상위 30개.
  - 특징: `p3b_w2` `(score, rank, gap)` 3특징(미채점 칸·빈 2번째 창은 `NaN`)을 추가해 위 공통 DEV 관문으로 비교.
  - 목적: 기존 `P3-B` 가중치로 `window-2` test(`~2.8h` Kaggle)를 수행할지 여부만 결정.

### 8.3 사전 등록 규칙 — 새 CE 채점용 `top-50` 고정 규칙 (`결과 보기 전 등록`)
- **선정 스택:** ①이 DEV 관문을 통과하면 **①을 넣은 스택**, 실패하면 **현재 스택(`ref 59331000`)**.
- **선정 기준:** DEV는 **OOF 순위(CSLS 전)**, Test는 **fold 평균 순위(CSLS 전)** 상위 50개 고정.
- **시점:** ① 통과 시 Test 상위 50은 **① Test 채점 완료 뒤**에만 정한다.

### 8.4 추후 단계 사전 등록 예정 항목 (해당 단계 실행 전 구체 기준 추가)
- `4k` 추가 학습 실행 조건(`2k` 분할 확인에서 나머지 `2k` 성능 하락 없음 + `16k` 동결 스택 바꿔 끼우기 확인), 제출 전 분포 점검 기준(순위 상관·평균·표준편차 + `S_16k`/`S_4k`/`D_30k` 집단별 이동), 최종 선택(`안전판` vs `4k` 추가판 Public 1회 비교 — `R5` 변경 사용자 결정 필요).

### 8.5 `12-04` 착수 실행 기록 (CPU 완료 + Kaggle ①→② 세션 진행 중)
- **Kaggle 주간 GPU 할당 화면 실측 (`12-04 14:36 KST`, `kaggle.com/settings`):** **`26:03 / 30 hrs`** 사용 → 잔여 **`Q = 3시간 57분 (3.95h) ≥ 2.5h`** → 분기 규칙에 따라 **① → ② 단일 세션 (`max_seconds = 12,420s = 3.45h`, `reserve_seconds = 600s`)** 착수.
- **`K=150+A2` DEV 비교 아카이브 저장 완료 (`runs/eval_p3b_k150_plus_a2_devdiag_20261204/`, `operations/eval_p4_dev_gate.py`, `16.9s`):**
  - 1단 pre-CSLS **`3,144`** (`vs 3,152`: `-8`, `95% CI [-0.60%p, +0.20%p]`, `28W/36L`), 2단 DEV-only nested **`3,169`** (`vs 3,181`: `-12`, `95% CI [-0.75%p, +0.15%p]`, `37W/49L`) — `summary.json`·`scores.npz` 보존 완료.
- **DeBERTa `balanced256_w2` 생성 완료 (`scripts/build_review_window.py`):**
  - 1번째 창 바이트 일치(`window1_reproduced: true`) 확인, 전체 `27,912 / 39,858`, **DEV 활성 `2,811 / 4,000 (70.28%)` (`84,330`쌍)**, Test 활성 `14,068 / 19,858 (70.84%)`. `ref 59331000` pre-CSLS OOF 상위 30개 내 DEV 정답 `3,547 / 4,000` (활성 w2 교집합 `2,530`).
- **Kaggle `T4×2` DEV 전용 세션 푸시 (`12-04 14:41 KST`, `AWS 0원`):**
  - Private 데이터셋 재사용 `min536/reviewmatch-p3b-deberta-probe-20261203-data` (`898 MB`) + 신규 경량 Private 데이터셋 `min536/reviewmatch-p4-dev-gates-20261204-data` (`~5.6 MB`, `ready`) + Private 커널 **`min536/reviewmatch-p4-dev-gates-20261204`** (`NvidiaTeslaT4 × 2`, `p1` `200,000`쌍 저장·flush 후 `p2` `84,330`쌍 실행).
- **신규 이종 백본 적격성 등재 (`src/reviewmatch/token_cache.py` `MODEL_SPECS`) & CPU 스모크 통과 (`136/136` 테스트 PASS):**

| 모델 & 고정 Revision SHA | 형식 / 파라미터 | 적격성 공식 근거 (Amazon QA/검색 다운스트림 0) | `structured-pipe-v1` 캐시 & CPU 스모크 |
|---|---|---|---|
| **`google/electra-large-discriminator`**<br>`c13c3df7efadc2162f42588bd28eb4e187d602a5` | `pytorch_model.bin`, `334.1M`, `pad=0`, `type_vocab_size=2`, `double_sep=False`, **`_supports_sdpa=False`** | HF 공식 모델카드 + Clark et al. (ICLR 2020, `arXiv:2003.10555` §3.1): **XLNet 33B 토큰** (Wikipedia, BookCorpus, Giga5, ClueWeb 2012-B, CommonCrawl), **일반 LM RTD 전용** | `vocab.txt` SHA `07eced37…`(BERT 동일)이나 구형 캐시는 `preserve-punctuation-v1`이므로 **`prepared/tokens_electra_large_20261204` (`cache_identity 0081ac76…`) 신규 생성**. `pooler_dense`·LLRD·재개·`bf16` 로드·실캐시 `(4, 512)` 스모크 PASS (`configs/aws_ce_p4a_electra_large.json`) |
| **`FacebookAI/xlm-roberta-large`**<br>`c23d21b0620b635a76227c604d44e43a9f0ee389` | `model.safetensors`, `558.8M`, `pad=1`, `type_vocab_size=1`, `double_sep=True`, **`_supports_sdpa=True`** | HF 공식 모델카드 + Conneau et al. (ACL 2020, `arXiv:1911.02116` §3): **CC-100 2.5TB** (100개 언어 CommonCrawl), **일반 LM MLM 전용** | **`prepared/tokens_xlm_roberta_large_20261204` (`cache_identity c997bf4e…`) 신규 생성**. `add_pooling_layer=False`·`pooler_dense`·LLRD·`double_sep`·`bf16` 로드·실캐시 `(4, 512)` 스모크 PASS (`configs/aws_ce_p4b_xlm_roberta_large.json`) |

### 8.6 `12-04` Kaggle DEV 전용 세션(① → ②) 회수 · SHA 검증 · 사전 등록 관문 결과 (`16:53 KST`)

- **커널 실행 완료 & 회수 (`runs/kaggle_p4_dev_gates_20261204_retrieved/`):**
  - 커널: `min536/reviewmatch-p4-dev-gates-20261204` (`KernelWorkerStatus.COMPLETE`, `gpus = 2`, 총 **`6,835.3s` = 1시간 53분 55초**, `max_seconds = 12,420s`, `AWS 0원`).
  - **내부 1,024쌍 `bf16 ↔ fp16` DEV 프로브 통과:**
    - GPU 0: `all_finite: true`, `r = 0.999980`, `max_abs = 0.1484`, VRAM `7.599 GiB`, `20.6 pairs/s`
    - GPU 1: `all_finite: true`, `r = 0.999960`, `max_abs = 0.1016`, VRAM `7.599 GiB`, `22.0 pairs/s`
  - **Stage 1 (① `P3-B` DEV `extra-50`, `200,000`쌍):** **`5,027.0s` (`1h 23m 47s`)**, `20.2 + 21.9 = 42.1 pairs/s`, `all_finite: true`, `min -9.7109 / max +7.2539 / mean -5.5798 / std 3.1826`.
    - `p1_dev_extra50_scores_4000x50.npy` SHA-256: **`48fd2e70a588f516948040713b8d148a75140d76c9ce5266ed79f0d78bde4992`** (`g0` `3d621e3c…` + `g1` `2ed4d092…` 로컬 병합·SHA 완전 일치).
  - **Stage 2 (② `P3-B` DEV `window-2` top-30, `84,330`쌍 / 활성 `2,811`질의):** **`1,771.7s` (`29m 32s`)**, `24.1 + 26.4 = 50.5 pairs/s`, `finite 84,330` / `NaN 35,670` / `inf 0`, `min -9.6250 / max +8.2734 / mean -1.2490 / std 3.6699`.
    - `p2_dev_w2_top30_scores_4000x30.npy` SHA-256: **`dddcee9bd2698efd8434bcdfbd4c9d02f2e5b268e82c3eccfb54c970a50c987d`** (`g0` `0ecc569e…` + `g1` `6708cc76…` 로컬 산개·SHA 완전 일치).
    - `dev_w2_top30_cols.npy` SHA-256: `13a02044a1dd2ea06567cba2b1635305fede94fabe272920640a39c53a1fdabf`.
  - **실행 후 Kaggle 주간 GPU 할당 (`16:47 KST`, `kaggle.com/settings` 직접 확인):** **`27:57 / 30 hrs`** 사용 (`+1:54` 소비) → **잔여 `2시간 03분 (2.05h)`** (`12-05 09:00 KST` `30:00` 리셋).

- **사전 등록 DEV 관문 결과 (`operations/eval_p4_dev_gate.py`, 기준선 `3,152 / 3,181`, 5-fold, 10,000 paired bootstrap `seed 42`):**

| 항목 / 실행 폴더 | 특징 수 | 1단 pre-CSLS (`vs 3,152`) | 2단 DEV-only nested (`vs 3,181`) | fold별 2단 증감 | 고정 CSLS `(10, 0.5, med)` | 사전 등록 판정 |
|---|---:|---|---|---|---:|---|
| 기준선 `K=100 + A2` (`ref 59331000`) | 20 | `3,152` (`b150 3,097 / e50 55`) | `3,181` (`b150 3,122 / e50 59`) | — | `3,185` (`0.35`: `3,180`) | 기준선 |
| **① `P3-B` DEV `extra-50`** (`runs/eval_p4_gate1_p3b_extra50_20261204`) | 20 | **`3,173`** (`+21`, `[-0.025, +1.075]%p`, `70W/49L`, `b150 3,088 / e50 85`) — **FAIL** | **`3,184`** (`+3`, `[-0.525, +0.700]%p`, `81W/78L`, `b150 3,097 / e50 87`, `full 3,203`) — **FAIL** | `[+2, -4, -4, +3, +6]` | `3,203` (`0.35`: `3,202`) | **FAIL (미통과)** |
| **② `P3-B` DEV `window-2` top-30** (`runs/eval_p4_gate2_p3b_w2_20261204`) | 23 | **`3,177`** (`+25`, `[+0.050, +1.175]%p`, `79W/54L`, `b150 3,119 / e50 58`) — **PASS** | **`3,196`** (`+15`, `[-0.200, +0.950]%p`, `76W/61L`, `b150 3,135 / e50 61`, `full 3,216`) — **FAIL** | `[+1, +2, +1, +4, +7]` | `3,215` (`0.35`: `3,215`) | **FAIL (2단 미통과)** |
| *(미등록 진단)* `① + ②` 결합 (`runs/eval_p4_diag_gate1_plus_gate2_20261204`) | 23 | `3,197` (`+45`, `[+0.475, +1.800]%p`, `114W/69L`) | `3,228` (`+47`, `[+0.475, +1.875]%p`, `130W/83L`, `full 3,240`) | `[+8, +8, +2, +7, +22]` | `3,238` (`0.35`: `3,225`) | **진단 전용 (아래 대조군 착시 주의!)** |

- **레드팀 진단 & 핵심 방법론 발견 (P4 `ELECTRA`/`XLM-R` `top-50` 설계에 매우 중요!):**
  1. **단독·비LightGBM 순수 신호 확인:**
     - `P3-B` 단독 `150 → 200` (`extra-50` 추가): **`3,025 → 3,066 (+41 hits, 106W/65L, 95% CI [+0.400%p, +1.675%p], e50 106/185)`** — 단독 신호는 뚜렷하나, 20특징 LightGBM 스택에서는 `extra-50` 위양성이 `base-150`을 밀어내고(`3,097→3,088` pre, `3,122→3,097` aux) DEV-only 31격자 CSLS가 fold별로 제각각 선택되어 사전 관문 미통과.
     - `window-2` (활성 `2,811`질의 top-30): `w1` 단독 `2,201 → w1 + 0.3*w2 = 2,270 (+69)`, 선형 결합 `ref_z` `2,270 → ref_z + 0.5*w2_z = 2,288 (+18, 58W/40L)`.
  2. **Claude 독립 대조군 확장(§14) 반영 정정 (`12-04` 밤):**
     - 초기 §8.6의 "정보 0 마스크가 post-CSLS를 `+14~+28` 부풀린다"는 해석은 **고정 CSLS 설정에서 재현되지 않아 정정**한다. Claude의 확장 대조군(상수 0, 난수 seed `12345`·`777`) 결과:
       - 배포 설정 `(10, 0.35, median)` 고정 시 대조군 3종은 기준선(`3,180`) 대비 **`−11 ~ −3`** (`3,171 / 3,169 / 3,177`)으로 부풀림 0.
       - 실제 ②(`window-2`)는 **30개 CSLS 설정 전부에서 기준선 초과(`30/30`)**, 배포 설정 **`3,215` (`+35`, 95% CI `[+0.275, +1.45]%p`, 대조군 대비 `+38 ~ +46`)**.
       - 초기 `DUMMY_w2_const0` (`3,195`)와 `DUMMY_w2_rand(seed 123) + e50` (`3,209`)의 흔들림 원인은 마스크 착시가 아니라 **DEV-only 31격자 nested 선택 분산(`±10~20`건)** 이며, `상수 0`은 `finite_triple` 동점 열순서 누출이 있으므로 대조군은 다중 seed 난수를 사용한다.
     - *(주의: 비LightGBM 선형 결합 탐색값 `w1+0.3*w2`·`ref_z+0.5*w2_z`는 사후 가중치 탐색이므로 독립 근거로 세지 않는다.)*

### 8.7 `12-04 밤` 사용자 결정 & 사전 등록 규칙 (`②` Test 채점 전 등록 · [P4_DIRECTION_CLAUDE_20261204.md §15](P4_DIRECTION_CLAUDE_20261204.md#L397-L405))

1. **① (`P3-B` `extra-50`) 보류 확정:** 1단 pre-CSLS(`3,173`, 하한 `−0.025%p`) 및 배포 설정 고정(`3,202`, 하한 `−0.025%p`) 모두 미달 → 보류 유지.
2. **② (`P3-B` `window-2` top-30) 사전 등록 이탈 기록 & Test 채점(방법 B) · `R4` 채택 규칙 사전 등록:**
   - **이탈 근거(사용자 명시 결정):** DEV 1단 pre-CSLS 통과(`3,177`, `[+0.050, +1.175]%p`), 배포 설정 고정(`3,215`, `[+0.275, +1.45]%p`), 30/30 CSLS 설정 전승, 난수 대조군 대비 `+38 ~ +46` 확인.
   - **방법 B 분할 실행 (총 `14,068` 활성 Test 질의 × `30`열 = `422,040`쌍):**
     - **Kaggle `T4×2` (`cols 0..15`, `211,020`쌍):** GPU 0 `cols 0..8` (`112,544`쌍) + GPU 1 `cols 8..15` (`98,476`쌍), 실시간 잔여 `Q = 2h 2m` 확인(`17:59 KST`) → **`max_seconds = 5,520s` (`Q - 0.5h`), `reserve_seconds = 300s`** 적용 (`~1h 18m` 예상).
     - **Colab `T4` (`cols 15..30`, `211,020`쌍, 사용자 직접 실행):** 1 GPU, `~2h 20m` 소요(샤드별 Google Drive 자동 체크포인트·재개 가능).
   - **Test `top-30` 선정 규칙 (고정):** `runs/eval_p3b_k100_plus_a2_20261204/scores.npz`의 `test_scores.mean(axis=0)` (5-fold 평균, **CSLS 전**) 상위 30열 (`np.argsort(-mean_test, axis=1, kind="stable")[:, :30]`).
   - **최종 채택 기준 (사전 등록 `R4`):** Primary Nested (`DEV fold f + 19,858 Test` 은행, 31격자, 같은 5-fold, 10,000회 paired bootstrap `seed 42`) 기준선 **`3,189`** 대비 **95% 하한 `> 0`** (미통과 시 폐기).
   - **사전 등록 참고값:** 배포 설정 `(10, 0.35, median)` 고정 비교, 난수 대조군 3 seed (`12345`, `777`, `123`).
3. **새 CE (`ELECTRA-large`·`XLM-R-large`) 2단 관문 변경 사전 등록:**
   - **1단:** pre-CSLS, 기준선 대비 95% 하한 `> 0`.
   - **2단:** DEV-only 은행 **배포 설정 `(10, 0.35, median)` 고정**, 기준선 대비 95% 하한 `> 0`.
   - **참고값(사전 병기):** DEV-only nested, 30개 CSLS 설정 중 기준선 초과 수, 난수 대조군 3 seed. Test 채점 후 최종 채택은 기존 `R4` Primary Nested 유지.
   - **채점 대상 `top-50` 확정:** §8.3 규칙대로 **`ref 59331000` (CSLS 전 DEV OOF / Test fold 평균)** 상위 50열 고정 (② 결정과 무관).
   - **스모크 체크 항목:** AWS 64-query 스모크에서 `gradient_checkpointing` `True/False` VRAM·속도를 함께 측정해 `False`가 L4 24GB에 여유 있게 들어가면 `False`로 전환.

### 8.8 `12-04 밤` ② (`P3-B` `window-2` Test) 방법 B 완료 · 병합 · 사전 등록 `R4` 판정 (`21:27 KST`)

- **분할 채점 완료 & 회수 (모두 `AWS 0원`, `12-05 09:00` Kaggle 30h 리셋 미사용):**
  1. **Kaggle `T4×2` (`cols [0, 15)`):** `min536/reviewmatch-p4-w2-test-20261204-cols0-15` (`KernelWorkerStatus.COMPLETE`, `exit_codes = [0, 0]`, **`4,873.0s` = 1시간 21분 13초**, `max_seconds = 5,520`, `reserve_seconds = 300`, `runs/kaggle_p4_w2_test_cols0_15_20261204_retrieved/`).
     - Worker 0 (`cols [0, 8)`, `112,544`쌍): `4,779.6s`, `23.5 pairs/s`, Probe `r = 0.999980`, `max_abs = 0.1484`, VRAM `7.599 GiB`, SHA `c1398388…`
     - Worker 1 (`cols [8, 15)`, `98,476`쌍): `3,805.4s`, `25.9 pairs/s`, Probe `r = 0.999960`, `max_abs = 0.1016`, VRAM `7.599 GiB`, SHA `a7eefb94…`
     - `p2_test_w2_cols_0_15.npy` SHA-256: `6ad25913baf27e3a8f6b803a9b5ab31972a9d8b57986058c6b5e67b61468dda8` (`finite 211,020`, `NaN 86,850`, `mean -0.4704`, `std 3.4566`).
  2. **Colab 무료 `T4` (`cols [15, 30)`):** `p4_w2_test_cols15_30_colab.ipynb` (`Tesla T4 fp16`, `torch 2.14.1+cu130`, `transformers 4.51.3`, 단일 세션 완주 **`7,865.4s` = 2시간 11분 5초**, `26.8 pairs/s`, `runs/colab_p4_w2_test_cols15_30_20261204_retrieved/`).
     - Cell 2: `ALL 14 INPUT SHAs VERIFIED!` (`w2_test_manifest.json` `7f3be348…`, `weights_only.pt` `13dd9b45…`).
     - Cell 3 Probe A (AWS `bf16` 512쌍): `r = 0.999960`, `max_abs = 0.1016`, VRAM `7.598 GiB` PASS.
     - Cell 3 Probe B (Kaggle `T4 fp16` `w2` `cols 15..30` 960쌍): **`r = 0.99999990`, `max_abs = 0.00977`, `mean_abs = 0.000734`** PASS.
     - `p2_test_w2_cols_15_30.npy` SHA-256: `d1f37bac725d319ca7d9bae9f70cf0f1d2017a11371627b68ba1d6061516232b` (`active` SHA `cfa49b46…`, `finite 211,020`, `NaN 86,850`, `mean -1.8085`, `std 3.6295`).
- **병합 및 분포·정렬 검증 (`operations/merge_p4_w2_test.py` → `runs/p4_w2_test_merged_20261204/`):**
  - `p2_test_w2_top30_scores_19858x30.npy` (`(19858, 30) float32`, `finite 422,040`, `NaN 173,700`, `inf 0`), SHA-256: **`22f82dc45e8f3f7753a505b4777cb510b03b82e54afdc8d2546ddfd0105cf446`**.
  - Test vs DEV 분포 일치 & 경계 연속성: 전체 Test `-1.1395 / 3.6067` vs DEV `-1.2490 / 3.6699`; `cols 0..15` `-0.4704 / 3.4566` vs `-0.5994 / 3.5186`; `cols 15..30` `-1.8085 / 3.6295` vs `-1.8986 / 3.7029`; 경계 `col 14→15` Test `-1.3590 → -1.4242` (DEV `-1.4947 → -1.5112`).
  - `w2 ↔ w1` 정렬 상관: Test `0.4672` (`0..15: 0.4635`, `15..30: 0.4147`, 셔플 `0.1167`) vs DEV `0.4867` (`0..15: 0.4663`, `15..30: 0.4509`, 셔플 `0.1400`).
- **사전 등록 `R4` 최종 평가 (`operations/build_p3_final_submission.py` → `runs/eval_p4_w2_r4_20261204/`, `controls_and_diag.json`, CPU `72.2s` + 대조군 `170.5s`, 미제출):**
  - DEV 점수·순위·aux nested (`3,177 / 3,196 / fixed 3,215`)가 `eval_p4_gate2_p3b_w2_20261204`와 비트 단위 일치.
  - **사전 등록 `R4` 판정 (Primary Nested, 기준 `3,189`, 10,000 bootstrap `seed 42`):**
    - **`w2` (23특징):** **`3,209 / 4,000` (`80.225%`)**, 5/5 fold 만장일치 `(10, 0.35, median)` (`nested == full_dev == fixed_deploy 3,209`), fold별 차이 `[-2, +3, +2, +3, +14]`.
    - **vs `ref 59331000 (3,189)`:** **`+20건 (+0.500%p)`**, `78W / 58L`, **95% CI `[-0.075%p, +1.075%p]`** (`P(diff ≤ 0) = 0.0493`) → **하한 `> 0` 미충족 → 사전 등록 `R4` `FAIL` (규칙대로 단독 채택·제출하지 않음, 기준선 `ref 59331000` 유지)**.
    - 후보 CSV 검증(`submitted: false`, 아카이브 전용): `runs/eval_p4_w2_r4_20261204/2024320196_final.csv` (`SHA a563c466…`, `valid: true`, `ref 59331000` 대비 `top1` 일치 `87.11%`, `top10` 겹침 `8.78/10`, `test_post_csls distinct_top1 16,771`, `max_top1_share 6`).
  - **사전 등록 참고값 (§8.7: 배포 설정 고정 비교 + 난수 대조군 3 seed) 및 사후 진단 (§8.7 미등록: Primary 30설정 승수 · 활성/비활성 분해):**
    - *(정정 `12-04 밤`, Claude §16 반영: 아래 표의 "Primary 30설정 승수"와 아래 "활성/비활성 분해"는 §8.7 사전 등록 참고값에 없던 **사후 분석**이며, §8.7 사전 등록 참고값은 배포 설정 `(10, 0.35, median)` 고정 비교와 난수 대조군 3 seed뿐이다.)*

| 변형 (`23`특징, 동일 활성 top-30 마스크) | pre-CSLS | Primary Nested (`vs 3,189`) | Primary 고정 `(10,0.35,med)` *(§8.7)* | Primary 30설정 승수 *(사후)* | `w2(3,209) − 대조군` (`95% CI`) *(§8.7)* |
|---|---:|---:|---:|---:|---|
| 기준선 `ref 59331000` (`20`특징) | `3,152` | `3,189` | `3,189` | — | — |
| **② `window-2` (실제)** | **`3,177`** (`+25`) | **`3,209`** (`+20`, `[-0.075, +1.075]%p`, **FAIL**) | **`3,209`** (`+20`) | **`30 / 30`** (`+14..+46`, med `+27`) | — |
| 난수 대조군 `seed 12345` | `3,156` | `3,160` (`−29`, `[-1.150, -0.300]%p`) | `3,175` (`−14`) | `10 / 30` | **`+49`** (`[+0.600, +1.825]%p`, `103W/54L`) |
| 난수 대조군 `seed 777` | `3,157` | `3,184` (`−5`, `[-0.525, +0.275]%p`) | `3,184` (`−5`) | `8 / 30` | **`+25`** (`[+0.075, +1.175]%p`, `76W/51L`) |
| 난수 대조군 `seed 123` | `3,143` | `3,151` (`−38`, `[-1.400, -0.500]%p`) | `3,165` (`−24`) | `0 / 30` | **`+58`** (`[+0.875, +2.025]%p`, `98W/40L`) |

  - ***(사후 분석 · §8.7 미등록)* 활성 / 비활성 분해 (Primary Nested):** 활성 `2,811`질의 `2,297 → 2,321` (**`+24건`, `+0.854%p`, 95% CI `[+0.107, +1.601]%p`, `69W/45L`, `p=0.014`**) vs 비활성 `1,189`질의 `892 → 888` (**`−4건`, `9W/13L`**). 실제 신호는 뚜렷하나(대조군 3종 대비 전부 유의 우세, 사후 30/30 전승, 활성 구간 유의) 비활성 구간의 재학습 노이즈(`−4건`)가 겹치며 전체 4,000 기준 95% 하한이 `0`에 3건 못 미침.
  - **초기 판정 (`21:28 KST`):** 사전 등록 `R4` 기준 미달(`FAIL`) 확인. 이후 사용자 결정은 아래 §8.9에 기록. 단위 테스트 양쪽 가상환경(`136/136`) 모두 PASS.

### 8.9 `12-04 밤` 사용자 결정(사전 등록 이탈 2번째) — ② (`P3-B` `window-2`) 조건부 채택 & 제출 (`22:20 KST`, Claude §16)

> **사전 등록 이탈 2번째 (사용자 명시 결정 · 제출 전 기록):** `R4` Primary Nested가 사전 등록 기준(`95% 하한 > 0`)에는 3건 차이로 미달(`FAIL`)했으나, 아래 근거와 고정 조건 하에 사용자 결정으로 ② (`P3-B window-2` top-30)를 채택하고 후보 CSV를 Kaggle에 1회 제출한다([P4_DIRECTION_CLAUDE_20261204.md §16](P4_DIRECTION_CLAUDE_20261204.md#L414-L425)).

1. **채택 근거 (기록용):**
   - `R4` `FAIL` (`3,209` vs `3,189`, `+20건`, `78W/58L`, 95% CI `[-0.075%p, +1.075%p]`, 하한 `-3건` 차이)이나 단측 `P(diff ≤ 0) = 0.0493`.
   - 사전 등록 난수 대조군 3종(`seed 12345 / 777 / 123`) 대비 모두 **`+25 ~ +58건`** (95% CI 모두 `> 0`), 사후 Primary 30개 CSLS 설정 전승(`30/30`).
   - Test 창2 정렬 정상 확인(Claude §16 독립 검증: 열 평균 제거 후 같은 쌍 질의 내 상관 DEV `0.334` / Test `0.312`, 셔플 `0.00–0.02`; 창2 최고점과 스택 1위 일치율 DEV `0.275` / Test `0.280`).
   - 기존 기준선 `3,189` 자체가 여러 후보 중 선택된 값인 점 감안.
2. **제출 전 고정 Public 판정 규칙 (Public 확인 전 확정):**
   - **`Public < 0.8115`** (현재 `0.81548` 대비 `-0.004` 이상 하락)이면 **버그 점검만 수행하고 결과를 보고**하며, 임의로 되돌리지 않는다.
   - 그 밖의 등락은 우연 범위로 보고 **② 채택을 유지**한다. Public 점수를 보고 설정·특징을 바꾸지 않는다.
3. **채택 후 기준 변경 (Public 확인 전 확정):**
   - **새 기준선:** **`②` 스택** (`23`특징, DEV Primary Nested **`3,209 / 4,000 = 80.225%`**, 5/5 fold `(10, 0.35, median)`). 이후 새 CE(`ELECTRA-large` · `XLM-R-large`) 관문은 이 스택(`3,209` / pre-CSLS `3,177` / DEV-only 고정 `(10, 0.35, median)` `3,215`)과 비교한다. (직전 `ref 59331000` `3,189` / `0.81548`은 대체 후보로 보존.)
   - **새 CE 채점용 `top-50` 규칙:** §8.3 확정 규칙(**`ref 59331000` 기준** CSLS 전 DEV OOF / Test fold 평균 상위 50열)을 그대로 유지한다.
   - **찐막 `4k` 계획 추가:** 재학습 `P3-B`로 **창2 Test 재채점 (`422,040`쌍, Kaggle 약 `2.5h`)**을 추가한다.
4. **금지 항목:** 활성 질의 전용 변형, 추가 제출(1회 초과), AWS 실행(`ELECTRA` 스모크 포함, 별도 승인 전), `git commit/push`, LLM API 호출.
5. **제출 실행 결과 (`2026-12-04 22:22:22 KST` / `13:22:22.870 UTC`, Kaggle CLI 1회 제출):**
   - **제출 파일:** `runs/eval_p4_w2_r4_20261204/2024320196_final.csv` → 사본 보존 `submissions/candidates_20261204/p4_w2_r4/2024320196_final.csv` (`manifest.json` 포함, 기존 대체 후보 `p3b_k100_plus_a2` 미덮어씀).
   - **제출 전 새 프로세스 독립 검증 PASS:** SHA-256 `a563c4668d193ba6a217769d657f135a68a1721e7113c5df5c41e28cd814d92d` (원본·사본 일치), `19,858`행(`19,859`줄), `11`열 헤더 일치, `test_queries.json` 순서·집합 일치, 중복·누락·NaN `0`, `50,000` 카탈로그 ID 유효성 통과, `ref 59331000` 대비 `top1` 일치 `87.11%` (`2,560`건 변동), `top10` 평균 겹침 `8.7834`.
   - **Kaggle 접수 & Public 점수:** **`ref 59349738`**, 메시지 `"P4 w2 R4 candidate"`, 상태 **`SubmissionStatus.COMPLETE`**, **Public Recall@10 = `0.82374`** (`ref 59331000` `0.81548` 대비 **`+0.00826`**).
   - **판정 & 리더보드:** 고정 규칙 `0.8115` 버그 기준선 미해당(`+0.00826` 상승) → **② 채택 확정**, 새 공식 기준선 `3,209` (`0.82374`) · 대체 후보 `ref 59331000` (`3,189` / `0.81548`). 리더보드 9위 (`10위 0.80471` 대비 `+0.01903`, `8위 0.83079`까지 `0.00705`). *(Public 점수와 최종 Private 채점은 별개.)*

### 8.10 `12-04 밤` `ELECTRA-large` 사전 등록 관문 & 학습 변동 사전 확인 규칙 (`결과 확인 전 고정` · Claude §17)

> **승인 범위 (`12-04 밤` · Claude §17):** ① §8.10 사전 등록 고정, ② 로컬 CPU `안 1` vs `안 3` 학습 변동 사전 확인, ③ AWS `ELECTRA-large` **64-query 스모크** (`gradient_checkpointing` `True/False` VRAM·속도·`all_finite`·손실 하강·예상 본 학습 시간 측정 + `P3-B` `state_00002000_*.pt` 보존 확인 후 **즉시 인스턴스 정지**).
> **미승인:** `ELECTRA-large` 본 학습, Kaggle 실행, 추가 제출, `git commit/push`, LLM API 호출.

1. **모델·입력·채점 대상 고정:**
   - 모델: `google/electra-large-discriminator` (`rev c13c3df7efadc2162f42588bd28eb4e187d602a5`, `structured-pipe-v1` 캐시 `prepared/tokens_electra_large_20261204` `0081ac76a1802ce9`, 설정 `configs/aws_ce_p4a_electra_large.json`, `epochs=2`, `LLRD=0.90`, AWS L4 `bf16`).
   - **채점 대상 `top-50` (§8.3·§8.9 확정 유지):** **`ref 59331000` 스택**의 CSLS 전 DEV OOF 상위 50열(`4,000×50 = 200,000`쌍) / Test fold 평균 상위 50열(`19,858×50 = 992,900`쌍).
   - **후보 특징 (`23 → 26`특징):** `②` 스택의 23특징 + `electra` `(score, rank, gap)` 3특징(`finite_triple`, `top-50` 밖 150칸은 DEV·Test 동일하게 `NaN`).
2. **변동 원인 진단 정정 (Claude §17 반영):**
   - `②` 난수 대조군 3 seed의 단계별 손실은 **pre-CSLS 평균 `0`** (`3,156/3,157/3,143` vs `3,152`), **DEV-only 고정 `−7`**, **Primary 고정 `−14`**, **Primary Nested `−24`**.
   - 잡음 열은 LightGBM 순위 자체보다 **CSLS 단계의 점수 크기 흔들림**과 **nested 설정 선택**에서 손실을 유발하며, 기존 기준선 `3,189`가 여러 후보 중 선택된 값이라는 점도 섞여 있다. 초안의 "희소 잡음 분할 과적합" 설명은 pre-CSLS 손실 `0`과 맞지 않으므로 정정한다.
3. **랭커 선택 사전 규칙 (`안 1` vs `안 3`, 로컬 CPU 사전 확인 전 고정, `2b` 미실행):**
   - **비교 대상:** `23`특징 `②` 기준선 seed 3개(`42 / 43 / 44`) + `ref 59331000` `top-50` 칸 난수 대조군 3개(`12345 / 777 / 123`, `N(0,1)`을 동일 `top-50` 칸에만 삽입, 나머지 150칸 `NaN`). 각각 **단일 모델(`안 3`)** vs **안 1 (`5-way` 안쪽 분할 평균, 하이퍼파라미터 무변경, outer fold별 서로소 5등분 조기종료 + seed `ranker_seed + 10*fold + j`)** 로 적합.
   - **기록 지표:** `pre-CSLS`, `DEV-only 고정 (10,0.35,median)`, `Primary 고정 (10,0.35,median)`, `Primary Nested` 전부.
   - **채택 규칙 (결과 전 고정):**
     - `(i)` 기준선 seed 3개 간 **Primary Nested 표준편차**가 줄고, **AND**
     - `(ii)` 같은 방식 기준선 평균 대비 **난수 대조군 3종 평균 하락폭**이 줄면 → **`안 1`** 확정; 하나라도 아니면 → **`안 3` (현행 단일 모델)** 유지.
     - *(안 1 기준선이 `3,209`보다 높은지 낮은지는 선택에 쓰지 않는다.)*
   - **고정 시점:** 확정된 랭커의 `B_pre / B_dev_deploy / B_dev_nested / B_primary`와 난수 대조군 3종 결과·SHA를 **`ELECTRA` DEV 점수 회수 전**에 이 절 아래에 고정 기록한다.
4. **`ELECTRA-large` DEV 2단 관문 & 최종 `R4` (같은 5-fold, 10,000회 paired bootstrap `seed 42`):**
   - **1단 (pre-CSLS):** **같은 랭커로 학습한 `23`특징 기준선 (`B_pre`)** 대비 **95% 하한 `> 0`**.
   - **2단 (DEV-only 은행, 배포 설정 `(10, 0.35, median)` 고정):** **같은 랭커 기준선 (`B_dev_deploy`)** 대비 **95% 하한 `> 0`**.
   - **통과 조건:** 1단·2단 모두 `95% 하한 > 0` 통과 시에만 Test `top-50` 채점(별도 승인 후) 진행.
   - **사전 등록 참고값 (DEV 결과와 함께 의무 기록):** DEV-only nested (`B_dev_nested` 대비), DEV-only 30설정 기준선 초과 수, 난수 대조군 3 seed (`12345/777/123`, `top-50` 마스크), `ELECTRA` 단독 `top-50` R@10.
   - **Test 채점 후 최종 채택 (`R4`):**
     - **95% CI 판정:** Primary Nested (`DEV fold f + 19,858 Test` 은행, 31격자)에서 **같은 랭커 기준선 (`B_primary`)** 대비 **95% 하한 `> 0`**.
     - **점추정 안전 조건:** 후보 Primary Nested **`> 3,209`** (현 제출본 `ref 59349738` 점추정 초과; CI 비교 대상은 같은 랭커 기준선 `B_primary`).
5. **CPU 사전 확인 결과 (`2026-12-05 00:21 KST`, `operations/eval_p4_ranker_precheck.py` SHA `7a86995f…`, `runs/eval_p4_ranker_precheck_20261205/summary.json` SHA `ef43fea8…`, `1,120.1s`, `AWS 0원`):**
   - 기준선 파일 SHA: `base23_single_seed42.npz` (`2c8030ae…`, `3,177 / 3,215 / 3,196 / 3,209`), `base23_inner5_seed42.npz` (`39f7311d…`, `3,179 / 3,213 / 3,200 / 3,216`).

| 방식 | 항목 (`23`특징 기준선 / `+top50 난수 3특징`) | pre-CSLS | DEV-only 고정 `(10,0.35,med)` | DEV-only nested | Primary 고정 `(10,0.35,med)` | Primary Nested |
|---|---|---:|---:|---:|---:|---:|
| **`single` (안 3)** | 기준선 `seed 42 / 43 / 44` | `3,177 / 3,172 / 3,180` | `3,215 / 3,206 / 3,203` | `3,196 / 3,212 / 3,206` | `3,209 / 3,211 / 3,201` | **`3,209 / 3,211 / 3,195`** (평균 **`3,205.0`**, std **`7.118`** / ddof=1 `8.718`) |
| **`single` (안 3)** | 난수 대조군 `12345 / 777 / 123` | `3,178 / 3,177 / 3,170` | `3,207 / 3,211 / 3,210` | `3,225 / 3,227 / 3,212` | `3,200 / 3,217 / 3,214` | **`3,207 / 3,212 / 3,228`** (평균 **`3,215.7`**, `base−ctrl = −10.667`, `|편향| = 10.667`, std `8.99`) |
| **`inner5` (안 1)** | 기준선 `seed 42 / 43 / 44` | `3,179 / 3,189 / 3,179` | `3,213 / 3,220 / 3,211` | `3,200 / 3,206 / 3,210` | `3,216 / 3,223 / 3,216` | **`3,216 / 3,219 / 3,216`** (평균 **`3,217.0`**, std **`1.414`** / ddof=1 `1.732`) |
| **`inner5` (안 1)** | 난수 대조군 `12345 / 777 / 123` | `3,172 / 3,176 / 3,191` | `3,219 / 3,210 / 3,220` | `3,209 / 3,202 / 3,198` | `3,219 / 3,218 / 3,221` | **`3,218 / 3,212 / 3,221`** (평균 **`3,217.0`**, `base−ctrl = 0.000`, `|편향| = 0.000`, std `3.74`) |

   - **선택 규칙 판정 메모 (Claude·사용자 최종 확인 대기, ELECTRA DEV 점수 생성 전):**
     - `(i)` 기준선 seed 간 Primary Nested 표준편차: `single 7.118 → inner5 1.414` (**5.0× 축소, 충족**).
     - `(ii)` 대조군 평균 편차: `single`은 `ref 59331000` `top-50` 난수에서 하락 대신 **위쪽 `+10.667` 거짓 편향**(`seed 123`이 `3,228`로 `+19` 폭등, DEV-only nested도 `+16.7` 부풀림)이 발생했고, **`inner5`는 `base−ctrl = 0.000` (`|편향| 10.667 → 0.000`, 대조군 std `8.99 → 3.74`)** 으로 무정보 대조군 기대치 `0`에 정확히 수렴했다. 부호 포함 `base−ctrl`을 기계적으로 비교하면 `0.0 < −10.667`이 `False`가 되나, 편향 크기 `|base−ctrl|` 기준이면 `10.667 → 0.000`으로 압도적 충족. ELECTRA 결과 생성 전이므로 Claude·사용자 확인 후 **안 1 (`B_pre 3,179 / B_dev_deploy 3,213 / B_dev_nested 3,200 / B_primary 3,216`, `39f7311d…`)** vs **안 3**을 최종 확정한다.
6. **AWS `ELECTRA-large` 64-query 스모크 완료 (`2026-12-05 00:35 ~ 01:08 KST`, `runs/aws_p4a_electra_smoke_20261205/smoke_summary.json`, 본 학습 미실행):**
   - **배포 패키지:** `prepared/ce_20261205_electra_top50/` (`ref 59331000` 고정 `top-50`, `Recall@50 = 3,675/4,000 = 91.875%`, `extra-50` 비중 DEV `20.19%` / Test `21.17%`, CSV `19,858/19,858` 대조 PASS) + `prepared/deploy_aws_p4a_electra_20261205.zip` (`38.27 MB`, SHA `b6bae9b4…`).
   - **AWS EBS `P3-B` fp32 체크포인트 보존 확인 (읽기 전용):** `state_00002000_1796244034496955914.pt` (`4.9 GB`, `step 2000`, `current.json` SHA `2c1d6e9c0c78cc395060677204acf98b686afabbaf06ebf118c92fa7839d484b`, `weights_only.pt` `830 MB`) 정상 보존. EBS 잔여 용량 `15 GB` (`49 GB` 중 `33 GB` 사용 — 본 학습 전 기존 11월 구형 ZIP 정리로 `≥ 20 GB` 확보 권장, `p3b_deberta_20261201` 절대 무삭제).
   - **L4 (`23.66 GiB`, `bf16`, `torch 2.10.0+cu128`, `transformers 4.51.3`) 실측 비교 (`all_finite: true`, `overflow_retries: 0` 전 항목 통과):**

| 설정 (`deterministic=True`, `LLRD=0.90`, `bf16`) | 최악 511토큰 VRAM | 스모크 학습 VRAM (alloc/res) | 학습 속도 | DEV `top-50` 속도 | 본 학습(2ep)+DEV 예상 | 비고 |
|---|---:|---:|---:|---:|---:|---|
| `gc=True, micro=2, lr=1.5e-5` | — | `7.25 / 7.67 GiB` | `8.7 pairs/s` | `48.9 pairs/s` (`9.23 GiB`) | `8.17 + 1.14 = 9.31h` | 메모리 여유 크나 느림 |
| `gc=False, micro=2, lr=1.5e-5` | `20.63 / 21.03 GiB` | `21.51 / 21.57 GiB` | `12.6 pairs/s` | `48.3 pairs/s` (`9.23 GiB`) | `5.64 + 1.15 = 6.79h` | VRAM 여유 `~2.1 GiB`로 빠듯 |
| **`gc=False, micro=1, lr=1.5e-5`** | **`13.73 / 14.02 GiB`** | **`17.48 / 18.00 GiB`** | **`13.2 pairs/s`** | `48.3–48.9 pairs/s` | **`5.39 + 1.15 = 6.54h`** | **속도 최고·VRAM 6–10 GiB 여유**; 단 8~24 step 손실 거의 정체(`2.11→2.02~2.12`) |
| **`gc=False, micro=1, lr=5e-5`** *(공식 Clark et al.)* | **`13.73 / 14.02 GiB`** | **`17.48 / 18.00 GiB`** | **`13.0 pairs/s`** | `48.3–48.9 pairs/s` | **`5.47 + 1.15 = 6.62h`** | **매 epoch 단조 하강 (`2.0736 → 2.0667 → 2.0357 → 2.0027`, 새 랜덤 오답 기준)**, 기울기 정상(`head 0.30–0.55`, `pool 0.32–0.60`), `52`그룹(`3.59e-6..5e-5`) |

   - **핵심 스모크 발견 & 본 학습 권장 설정:**
     1. **`gc=False, micro=1`** 이 `gc=True` 대비 **`~2.7h` 단축**(`9.31h → 6.6h`)하면서도 `micro=2`보다 빠르고(`13.0–13.2` vs `12.6 pairs/s`) 최악 511토큰 VRAM `13.73 GiB`로 OOM 위험 `0`.
     2. **`lr=1.5e-5` + `LLRD=0.90`** 는 `ELECTRA-large` 하층 LR이 `1.08e-6`까지 떨어져 24 step 동안 손실이 `ln(8)=2.08` 부근에 정체됨. 반면 공식 ELECTRA-large 파인튜닝 기준인 **`lr=5e-5, LLRD=0.90`** (또는 보수 절충 `lr=3e-5~5e-5`)에서는 매 epoch 새 오답 풀에서도 손실이 단조 하강(`2.0736→2.0027`, `overflow_retries=0`)함을 확인 → 본 학습 승인 시 `gc=False, micro=1, lr=5e-5` 반영 제안.
   - **인스턴스 정지 & 비용 확인:** `01:08 KST` 정지 실행(`STOP_ISSUED_OK`) → `01:15 KST` SageMaker 콘솔 **`상태: Stopped`** 및 비용 대시보드 **`58,687원 (58.7%) · 중지 / 0원`** 확인(`+1,166원` 소비; 95%까지 **`36,313원 ≈ 17.10h`**, 97%까지 **`18.04h`** 잔여). 예상 `ELECTRA-large` 2ep+DEV `6.62h`는 잔여 `17.10h` 한도 안에 여유 있게 수용(`XLM-R-large` + `P3-B 4k`까지 합산 가능).
7. **§8.10 랭커 확정 및 본 학습 실행 승인 (`2026-12-05 10:34 KST` · Claude §18 · `ELECTRA` 본 학습 전 고정):**
   - **랭커 확정:** **`안 1 (inner5)`** 확정 (`runs/eval_p4_ranker_precheck_20261205/base23_inner5_seed42.npz`, SHA-256 `39f7311d…`).
     - 고정 기준선 (Claude `c4_precheck.py` 독립 재계산 일치): **`B_pre = 3,179`**, **`B_dev_deploy = 3,213`**, **`B_dev_nested = 3,200`**, **`B_primary = 3,216`**.
     - **사후 해석 명시 (`결과 확인 후 사후 해석`):** (ii) 사전 문구가 하락만 가정해 부호가 모호했으므로, 잡음 열이 만드는 치우침 제거라는 원래 목적에 맞춰 크기(`|−10.667| → 0.000`)로 해석하여 `안 1`을 확정한다. (대조군 표준편차 `8.99 → 3.74`, 기준선 seed 표준편차 `7.118 → 1.414`; 기준선 점수 수준 `3,216 vs 3,209`는 선택에 미사용.)
     - **평가 비교 규칙:** 95% CI 판정은 **`inner5` 기준선**과 비교하며, `3,209`는 최종 점추정 안전 조건(`후보 Primary Nested > 3,209`)으로만 사용한다. `ELECTRA` 후보와 난수 대조군 3종 모두 `inner5` · 같은 `seed=42`로 적합한다.
   - **AWS `ELECTRA-large` 본 학습 설정 확정 (`configs/aws_ce_p4a_electra_large.json`):**
     - `gradient_checkpointing = false`, `microbatch_queries = 1`, **`learning_rate = 1.5e-5` 유지** (`5e-5` 미변경; 근거: `P3-A`/`P3-B`도 동일 `lr=1.5e-5, LLRD=0.90, warmup 10%`에서 update 100까지 손실 `~2.0` 유지 후 update 150에서 `1.07 / 0.76` 급락), `max_session_seconds = 28,800`, `reserve_seconds = 1,800`, `DEV_ONLY=1`, `AUTO_STOP=1`.
   - **중간 점검 규칙 (사전 고정):** `update 200–300` 기록 손실 평균 **`> 1.6`** 이면 중지. NaN·overflow 없이 정체만 했다면 `learning_rate = 5e-5`로 **1회 재시작 허용**(별도 출력 폴더). 발산·NaN이면 즉시 중지 후 보고.
   - **EBS 디스크 규칙:** EBS 파일 삭제 금지. 시작 전 `/home/ec2-user/SageMaker` 여유 공간이 **`12 GB` 미만**이면 즉시 중지 후 보고.
   - **승인 범위:** `ELECTRA-large` 2 epoch 학습 + DEV `top-50` 채점 → 회수·SHA 확인 → `ku-bda-85` 정지(`Stopped`) 확인 → 로컬 CPU에서 §8.10 1단·2단 관문 및 참고값 계산 후 보고. (**미승인:** Test 채점(Kaggle·AWS), 제출, `git commit/push`, API 호출.)
8. **`ELECTRA-large` 2-epoch 본 학습 · DEV `top-50` 채점 · §8.10 1·2단 관문 결과 (`2026-12-05 10:45 ~ 17:35 KST`, **`1·2단 관문 모두 PASS`**):**
   - **AWS 실행 (`ku-bda-85`, `ml.g6.2xlarge` L4 `bf16`, `configs/aws_ce_p4a_electra_large.json` SHA `f02bc307…`, EBS 삭제 `0`건 · 시작 전 여유 `15 GB ≥ 12 GB`):**
     - **중간 점검 (`update 200 / 250 / 300`, 기준 `≤ 1.6`):** 로그 `1.4140 / 1.0161 / 1.1263` (평균 **`1.1855`**; 전체 200..300 101스텝 평균 **`0.9850`**) → **`≤ 1.6` PASS** (`lr=1.5e-5` 유지, 재시작 없음).
     - **학습 완료 (`16:17:22 KST`, `training.json`):** `2,000 / 2,000` updates, `19,387.1s (5.39h)`, `13.2 pairs/s`, **`amp_overflow_retries = 0`**, `deterministic = true`, Epoch 1 평균 `0.9696` / Epoch 2 평균 `0.5690` (`P3-A RoBERTa 0.6769` 대비 `−0.108` 우위, `P3-B DeBERTa 0.4828`에 근접). `weights_only.pt` (`bf16`, `670,416,967` B) SHA `f17bbca3ff463119a08f7ed7323d0138e0f5a8c250b9a882fb2bd1b428f7774e`, `checkpoint` SHA `73ab890376756f31de4d375231ea1b08ec53db4f300e085114ac5ac83aca6a22`.
     - **DEV `top-50` 채점 (`17:24:52 KST`, `dev/manifest.json`):** `4,000×50 = 200,000`쌍, `4,049.1s (1.12h)`, `49.4 pairs/s`, 로컬 회수본 `runs/aws_p4a_electra_20261205_retrieved/.../dev/scores.npy` (`800,128` B, `float32`, `all_finite`) SHA-256 **`14137ee0e0557f25fe18555b4bebafca6fdcc575a9c0db76c4b27976f03ca556`** (`manifest.json` 일치).
     - **자동 정지 & 비용 (`AUTO_STOP=1`):** `17:26 KST` 정지 실행 → `17:27 · 17:35 KST` 비용 대시보드 **`73,053원 (73.1%) · 중지 / 0원`** 확인(이번 실행 `+14,366원`; 95%까지 **`21,947원 ≈ 10.33h`**, 97%까지 **`11.27h`** 잔여).
   - **로컬 CPU §8.10 1·2단 관문 평가 (`operations/eval_p4_electra_dev_gate.py` SHA `610013a7…`, `runs/eval_p4a_electra_dev_gate_20261205/summary.json`, 아카이브 `cand26_electra_inner5_dev_seed42.npz` SHA `acac7053…`, `inner5` · `seed 42` · `base23_inner5_seed42.npz` SHA `39f7311d…` 대비):**

| 항목 (`inner5`, `seed 42`, 10,000회 paired bootstrap) | 기준선 (`23`특징) | `ELECTRA` (`26`특징) | 차이 (`W/L`) | 95% CI (`%p`) | `P(diff ≤ 0)` | 판정 |
|---|---:|---:|---:|---:|---:|---|
| **`ELECTRA` 단독 `top-50`** (`dev_metrics.json`) | — | **`2,966 / 4,000`** (`74.15%`, MRR@10 `0.5091`) | (`hits@1=1,634`, `@5=2,575`, `@20=3,297`, `@50=3,675`) | — | — | 사전 등록 참고 |
| **1단 관문 (pre-CSLS)** | **`3,179`** (`B_pre`) | **`3,205`** (`80.125%`) | **`+26`** (`55W / 29L`) | **`[+0.2000, +1.1000]`** | **`0.00280`** | **PASS** |
| **2단 관문 (DEV-only 고정 `(10,0.35,median)`)** | **`3,213`** (`B_dev_deploy`) | **`3,237`** (`80.925%`) | **`+24`** (`50W / 26L`) | **`[+0.1750, +1.0250]`** | **`0.00380`** | **PASS** |
| 참고: DEV-only nested | `3,200` (`B_dev_nested`) | **`3,234`** (`80.850%`) | **`+34`** (`76W / 42L`) | **`[+0.3250, +1.4000]`** | `0.00100` | 사전 등록 참고 |
| 참고: DEV-only 30설정 비항등 CSLS 격자 | — | **최고 `3,242`** | **`30 / 30` 전승** (`0`무 `0`패, `+7..+36`, 중앙 `+19.5`) | — | — | 사전 등록 참고 |
| 참고: 난수 대조군 3종 (`12345 / 777 / 123`, `inner5`) | — | pre `3,172 / 3,176 / 3,191` · dev_fix `3,219 / 3,210 / 3,220` · dev_nest `3,209 / 3,202 / 3,198` | `ELECTRA` 대비 dev_nest `+25 / +32 / +36` (3종 모두 CI 하한 `> 0`) | dev_fix vs ctrl: `[0.000,+0.925]` / `[+0.250,+1.100]` / `[-0.050,+0.900]` | — | 사전 등록 참고 |

   - **참고 경계선 진단 (사후 분석, 선택 기준 미사용):** `top-50` 질의 내 상관 `corr(ELECTRA, base23) = 0.6679` (중앙 `0.7149`); pre-CSLS 기준 `base23`이 놓치고 `ELECTRA`만 맞힌 질의 `149`건(합집합 `3,328`). 2단 `50W`의 기존 pre-CSLS 정답 순위 중앙값 `14.0` (`43/50`이 11~20위 경계선) → `ELECTRA` 단독 순위 중앙값 `7.0` (`40/50`이 Top-10, `23/50`이 Top-5).
   - **다음 대기 (별도 승인 전 미실행):** 1·2단 관문 **모두 PASS** → `ELECTRA-large` Test `top-50` (`19,858×50 = 992,900`쌍) 채점 실행 승인 및 플랫폼 결정(Kaggle `T4×2` 무료 분할 vs AWS L4 ~5.6h) 대기. (Test 채점·제출·`git commit/push`·API 호출 미실행.)
9. **Claude §19 실행: AWS `weights_only.pt`+`compact` 회수 · EBS 읽기 전용 감사 · Kaggle `T4×2` DEV 프로브 진단 (`2026-12-05 17:45 ~ 18:14 KST`):**
   - **AWS 회수 & 즉시 정지 (`ku-bda-85`, `17:45` 시작 → `18:05` 정지 → `18:13 KST` SageMaker 콘솔 `Stopped` + 대시보드 `73,376원 (73.4%) · 중지 / 0원` 확인, `+323원`, 95%까지 `10.18h` 잔여):**
     - `aws_p4a_electra_20261205_20261205_0824_compact.tar.gz` (`507.2 MB`) 회수 → `shasum -c` **`cfcf9781bf04cb36ce4855a1e57c219eeda8484ceda3ee9c42abacab62128a91` OK**, 압축 해제 후 `weights_only.pt` SHA **`f17bbca3…` 일치**, `dev/scores.npy` SHA **`14137ee0…` 일치**.
     - **EBS 읽기 전용 감사 (삭제 `0`건, `runs/aws_p4a_electra_20261205_retrieved/ebs_audit_20261205.md`):** `/home/ec2-user/SageMaker` `49G` 중 `38G` 사용 / **`9.3G` 여유 (`81%`)**. 11월 구형 5종(`core_20261105` `6.4G`, `aws_core_results_20261105.tar.gz` `3.3G` SHA `51792cc2…` 일치, `ce_20261105` `4.0G`, `ce_20261106` `2.8G`, `aws_core_deploy_20261105_v2.zip` `472M` SHA `6e72c08d…` 일치)은 모두 로컬 사본·영수증 일치하며 별도 삭제 승인 시 **`+17.0 GB → ~26.3 GB` 여유** 확보 가능 (`p3b_deberta_20261201` `9.2G`·`state_00002000_*.pt` 무손상 보존).
     - **소요 추정 핵심 확인:** `P3-B` 기존 `2,000` updates 실측은 **`44,188.5s = 12.27h` (`5.8 pairs/s`)** 이므로 동일 설정 `+2,000` (`4k`)은 잔여 `10.18h` 초과(`3k` 또는 `gc=False` 가속 스모크 필요). 반면 `XLM-R-large` (2ep+DEV `top-50`, SDPA 지원)는 **`~4.5–5.5h`** 추정(스모크 실측 필요).
   - **Kaggle `T4×2` private 커널(`min536/reviewmatch-p4a-electra-test-20261205`, 주간 GPU 쿼터 `30.00h` 초기화 확인, `max_seconds=41,400s`) 프로브 중지·원인 규명 (`runs/kaggle_p4a_electra_probe_20261205/`):**
     - **프로브 실측 (`64×50 = 3,200`쌍, GPU 0 `[0,25)` / GPU 1 `[25,50)`):**
       - `all_finite = True`, **`pearson_r = 0.999937`** (`g0: 0.999937`, `g1: 0.999918`), `mean_abs = 0.0268`, `p50 = 0.0195`, `p95 = 0.0703`, `p99 = 0.1040`, `p99.5 = 0.1290`, VRAM `4.345 / 4.766 GiB`, 속도 **`35.1 / 37.0 pairs/s`** (`992,900`쌍 총 `~3.9h` 예상).
       - 64질의 순위 일치: `top1 98.44%`, `top10 겹침 9.9062/10`, `gold hits@10 bf16=51 vs fp16=51`.
       - 단 `5 / 3,200`쌍(`0.156%`)에서 `|fp16 − bf16| > 0.25` (`g0 max 0.3340`, `g1 max 0.4941`) → **사전 규칙(`max_abs ≤ 0.25`)에 따라 Test 본 채점 전 자동 중지**.
     - **로컬 CPU `fp32` 정밀도 대조 결과 (상위 5쌍 전부):**
       - 최악 쌍: `fp32 = −2.4480` vs **`fp16 = −2.3965` (오차 `+0.0515`)** vs **`bf16 = −2.8906` (오차 `−0.4427`)**
       - 상위 5쌍 오차: `fp16` 대 `fp32` **`+0.0515 / +0.1074 / +0.0255 / −0.0307 / −0.0041`** vs `bf16` 대 `fp32` **`−0.4427 / −0.2266 / −0.3027 / +0.2388 / +0.2596`**
       - **원인 확정:** Kaggle T4 `fp16` 이상·오버플로 없음. 7-bit 가수인 AWS `bf16`이 24층 eager attention에서 드물게(`0.156%`) `0.25–0.44` 반올림 오차를 낸 것이고, 10-bit 가수인 T4 `fp16`이 오히려 `fp32`에 5~10배 더 가깝다.
     - **대기:** Claude §19 규칙("실패하면 본 채점 전에 중지·보고") 준수하여 재실행 보류. 프로브 기준 조정(`pearson ≥ 0.999, p99_abs ≤ 0.15, max_abs ≤ 0.60, all_finite`) 후 Kaggle `T4×2` 본 채점 재푸시 승인 대기.
10. **사전 등록 이탈 #3 (사용자 승인 `12-05 저녁` · Claude §20): Kaggle `fp16` 프로브 기준 조정 & AWS 4건 정리 + `XLM-R-large` 스모크 승인:**
    - **사전 등록 이탈 #3 근거 (Claude `c6_fp32.py` 45쌍 CPU `fp32` 독립 확인):** 차이 최대 5쌍에서 `fp16` 오차 `≤ 0.11` vs `bf16` 오차 `0.23–0.44`, 무작위 40쌍 평균 오차 `fp16 0.0023` vs `bf16 0.0245`. `fp16` 이상이 아니라 AWS `bf16` 7-bit 가수 반올림 차이.
    - **확정 프로브 기준 (GPU별, 향후 `XLM-R` 포함 전 `fp16` 채점 공통):** `all_finite`, `pearson ≥ 0.999`, `p99_abs ≤ 0.15`, `max_abs ≤ 0.60` (`0.25` 초과 쌍 발생 시 상위 5쌍 CPU `fp32` 대조로 `fp16`이 `bf16`보다 가까워야 진행).
    - **회수 후 R4 전 로컬 수용 점검 3종 (하나라도 어긋나면 R4 전 중지·보고):**
      1. 재실행 프로브 vs 1차 `fp16` 프로브 (`runs/kaggle_p4a_electra_probe_20261205/g*/probe/scores.npy`): `pearson ≥ 0.99999`, `mean_abs ≤ 0.005`
      2. Test `(19858, 50)` 전부 유한, 열 = `prepared/ce_20261205_electra_top50/test_top50_cols.npy`
      3. Test vs DEV 분포: `|평균 차| ≤ 0.25 × DEV std`, `std 비 0.85–1.15`
    - **AWS 1세션 승인:** 정확히 4건만 삭제(`core_20261105/`, `aws_core_results_20261105.tar.gz`, `ce_20261105/`, `ce_20261106/`, 합 `16.5G`; `aws_core_deploy_20261105_v2.zip`·12월 폴더 3개·배포 ZIP 3개 보존) + `XLM-R-large` 64-query 스모크(`gc=False/micro=1` 우선, OOM 또는 worst-511 > 20 GiB 시 `gc=True/micro=2`) → 즉시 정지 & `Stopped` 확인.
    - **정정 (`4k` 계획):** `§11·§12`의 `4k`는 `P3-B`를 DEV `4k` 질의로 이어 학습하는 것(`2k` 분할 확인 `1.8–4.4h` + 마지막 `4k` `1.5–3h`)이며 `+2,000` update(`12.27h`)가 아니다. AWS 배분안: `XLM-R (4–5.5h) → 2k 분할 확인 → 마지막 4k (95.8% 목표)`.
    - **미승인:** `XLM-R` 본 학습, `P3-B 2k/4k` 작업, 4건 외 삭제, 제출, `git commit/push`, API 호출.
11. **Claude §20 실행 (AWS 1세션: EBS 4건 정리 + `XLM-R-large` 64-query 스모크 → 즉시 정지, `2026-12-05 18:39 ~ 19:01 KST`):**
    - **EBS 4건 삭제 (삭제 직전 감사표 크기 일치 확인 후 실행, `runs/aws_p4b_xlmr_smoke_20261205/ebs_cleanup_and_disk.txt`):**
      - 삭제 4건(합 `16.5G` 확인): `core_20261105/` (`6.4G`), `aws_core_results_20261105.tar.gz` (`3.3G`), `ce_20261105/` (`4.0G`), `ce_20261106/` (`2.8G`).
      - `df -h /home/ec2-user/SageMaker`: **`38G 사용 / 9.3G 여유 (81%) → 21G 사용 / 26G 여유 (45%)`** (스모크·모델 `2.24G` 스테이징 후 **`24G 사용 / 24G 여유 (51%)`**).
      - 보존 확인: `aws_core_deploy_20261105_v2.zip` (`472M`), 12월 폴더 3개(`p3a_roberta_20261201` `4.7G`, `p3b_deberta_20261201` `9.2G` + `state_00002000_1796244034496955914.pt` `5.22 GB` 무손상, `p4a_electra_20261205` `6.5G`), 12월 배포 ZIP 3개 전부 보존.
    - **`XLM-R-large` 64-query AWS L4 스모크 (`FacebookAI/xlm-roberta-large` rev `c23d21b0…`, `deploy_aws_p4b_xlmr_20261205.zip` SHA `486c2504…`, `runs/aws_p4b_xlmr_smoke_20261205/smoke_report.json`):**
      - **`gc=False, micro=1` 1차 시도 통과 (폴백 불필요, `fallback_triggered=false`, `attn=sdpa`, `bf16`, `deterministic=True`):**
        - **VRAM:** `worst512` **`9.364 GiB` alloc / `10.561 GiB` reserved** (`<= 20 GiB` 통과), `train` **`13.106 GiB` alloc / `13.160 GiB` reserved**, `dev` **`8.802 GiB` alloc / `14.900 GiB` reserved**.
        - **수치 안정성:** `nan_count = 0`, `amp_overflow_retries = 0`, `all_finite_loss = True`, `all_finite_dev_scores = True`, `worst512.all_finite = True`. (8-update 스모크 손실 `2.0890..2.1818`, `ep1 2.1074 / ep2 2.1635`, `dev_score mean=-0.2109 std=0.0715` — 초기 8스텝이라 본격 수렴 전.)
        - **속도 & 본 실행 소요 추정:** `train_pairs_per_second = 25.1 pairs/s` (연산 기준 2ep `256,000`쌍 **`2.83h`**; `train_wall = 105.8s`는 스모크 에폭당 `6.7 GB` AdamW 체크포인트 2회 저장 `~65s` 포함이며, 본 실행 15분 주기 ~12회 저장 I/O는 `+0.11h`), `dev_pairs_per_second = 98.2 pairs/s` (`200,000`쌍 **`0.57h`**) → **연산+I/O 합계 `~3.51h`** (전체 코퍼스 10~15% 보수 여유 반영 시 **`~3.5–4.1h`**).
        - **제안 `max_session_seconds` 상한:** **`19,800s (5.5h)`** (`reserve 1,800s` 제외 실작업 `5.0h`, `<= 6.5h = 23,400s` 준수, config의 `36,000` 미사용; 스모크 스크립트 자동 산출값은 `16,200s = 4.5h`).
      - **참고 디스크 여유 확인:** `XLM-R-large` (`558.8M` params) 본 학습 시 임시 2중 체크포인트(`keep=1`, `2 × ~6.7 GB = ~13.4 GB`) + `weights_only.pt` (`1.12 GB`) + `compact` (`~1.0 GB`) 피크 `~15.5 GB`가 현재 여유 `24G` 내에 안전 수용됨.
    - **즉시 정지 & 비용 확인 (`18:57:44` 중지 클릭 → `19:30 KST` 최종 확인):**
      - SageMaker 콘솔(`ku-bda-85`): **`Stopped`** (`시작` 버튼 활성화) 확인.
      - 수업 비용 대시보드: **`73,856원 (73.9%) · 중지 / 0원`** (이번 세션 `+480원`; 95%까지 `21,144원 ≈ 9.95h`, 97%까지 `23,144원 ≈ 10.90h` 잔여).
    - **Kaggle `ELECTRA` Test `top-50` 재채점 v2 (`min536/reviewmatch-p4a-electra-test-20261205`):** `18:35 KST` 푸시 완료(`Private · GPU T4 x2 · max_seconds=41,400`), `19:30 KST` 기준 Kaggle 주말 `T4×2` 대기열 `QUEUED` (55분 경과, 활성 이벤트 1건만 존재). 로컬 수용 점검 ①②③ + R4 스크립트(`operations/eval_p4a_electra_r4.py`) 준비 완료.
12. **Claude §21 실행 (`XLM-R-large` 본 학습 + DEV `top-50` AWS 1세션 승인, `2026-12-05 20:32 KST` 시작):**
    - **Plan 3줄 수정 검증 (`configs/aws_ce_p4b_xlm_roberta_large.json`):**
      - 기존 SHA: `f87aabee84caf07be21319a12d3e991898f190251f7e76adf7497bd9b660ad65`
      - 수정 SHA: **`af43bc1266fddcf89ee01318ebea086578b78f86544cf0b5933ddd7c3d2fa40b`**
      - 정확히 3줄 diff: `max_session_seconds: 36000 → 19800`, `microbatch_queries: 2 → 1`, `gradient_checkpointing: true → false` (나머지 전부 불변; `--dry-run` 통과).
    - **세션 시작 전 기준 (`20:32 KST`):** `ku-bda-85` `Stopped → 시작`, 비용 대시보드 `73,856원 (73.9%) · 중지 / 0원` 확인.
    - **시작 직후 `session.json` 확인 (`20:48 KST`, 전부 일치):** `deadline − started = 19800.0`, `gradient_checkpointing = False`, `microbatch_queries = 1`, `lr = 1.5e-05`, `layer_decay = 0.9`, `reserve = 1800`. `update 1/2000` (`loss 2.0431`) → `step 4` (`loss 2.0894`, `17.9 pairs/s` 가속 중, `nvidia-smi 13,772 / 23,034 MiB`, GPU `99%`). `update 200/250/300` 손실 게이트(`≤ 1.6`) 점검을 `~21:15 KST`로 예약.
    - **사전 고정 중간 점검 PASS (`21:16 KST`):** `update 50: 2.1941`, `100: 2.1218`, `150: 1.6043`, **`200: 1.9146`**, **`250: 1.2039`**, **`300: 1.0752`** → `200/250/300` 평균 **`1.3979 ≤ 1.6000` (PASS)**, `NaN/overflow 0`, 속도 **`23.9 pairs/s`** 안정 유지(학습 완료 `~23:54 KST`, DEV `top-50`+`compact`+`AUTO_STOP` `~00:30 KST` 예상).
    - **본 학습 + DEV `top-50` 완료 & `AUTO_STOP=1` `Stopped` 확인 (`2026-12-06 00:38 KST`):**
      - 학습 완료: **`2,000 / 2,000` updates**, **`23.9 pairs/s`** (`23.8641` in `status.json`), 최종 `update 2000` loss **`1.1671`** (`1850: 0.4463 · 1900: 0.6698 · 1950: 0.9653 · 2000: 1.1671`), `NaN/overflow` 관측 없음.
      - DEV `top-50` 완료 (`00:27:40 KST`): **`4,000 / 4,000` 질의**, **`91.1 pairs/s`**, **단독 DEV `Hits@10 = 2,817 / 4,000` (`70.425%`, candidate order `3,152`)** — `P3-A RoBERTa (2,786)` 대비 `+31`, `P4-A ELECTRA (2,966)` 대비 `-149`, `P3-B DeBERTa (3,025)` 대비 `-208`.
      - 세션 시각·정지·비용: 시작 `2026-12-05 20:32 KST` (`InService 20:37`) → `AUTO_STOP=1` 정지 개시 `~00:31 KST` (`compact` 패키징 직후 15초 대기 후 자동 정지) → `00:38 KST` SageMaker 콘솔 **`Stopped`** 확인.
      - 비용 대시보드: `73,856원 (73.9%)` → **`82,142원 (82.1%) · 중지 / 0원`** (**`+8,286원`**, 실가동 `~3.90h` × `2,124원/h` 일치 → 직전 `+480원` 집계 지연 없음 확인). 잔여 예산 95%까지 `12,858원 (≈ 6.05h)`, 97%까지 `14,858원 (≈ 7.00h)`.
      - **회수 대기 (`AWS 1세션` 준수):** `AUTO_STOP=1`이 `compact` 패키징 15초 후 인스턴스를 즉시 정지시켜 `compact.tar.gz`(~1.0 GB) 로컬 다운로드 전 안전 종료됨. 사용자/Claude 승인 시 약 5분 회수 세션으로 `compact.tar.gz`·`p4b_vram_20261205.csv` 회수·SHA/DEV 배열(`4000×50` 유한) 검증·`df -h` 확인 후 즉시 `Stopped` 예정.
    - **사용자 승인 회수 세션 & 전체 로컬 검증 완료 (`2026-12-06 01:10 ~ 01:26 KST`, 삭제 `0`건):**
      - `aws_p4b_xlmr_20261205_20261205_1527_compact.tar.gz` (`874,777,891 B = 834.25 MB`) 로컬 회수 (`runs/aws_p4b_xlmr_20261205_retrieved/`) → SHA-256 **`7e1fbe24280b990d2fa2f6819855c437f6cdd3c83c2117696a403b8a789fb1c3`** 정확 일치, 압축 해제 완료.
      - **`training.json` 검증:** `complete = True`, `completed_steps = 2000 / 2000`, `training_seconds = 10,727.4s (2.98h)`, `pairs_per_second = 23.9`, `microbatch_queries = 1`, `amp_overflow_retries = 0`, `deterministic = True`, `all_finite_loss = True`; 손실 `ep1 1.1052` / `ep2 0.6842` (`u200/250/300 = 1.9146 / 1.2039 / 1.0752`, 로그 평균 `1.3979`, `u201..300` 평균 `1.2114`, `u1901..2000` 평균 `0.6322`, 최종 `u2000 = 1.1671`); `weights_only.pt` (`1,119,914,055 B`, `bf16`) SHA **`069b34897f2ea835f5c93c74ab5b08bd498c7fce362ce017917055a26bad5e9b`** 일치.
      - **`dev/scores.npy` 검증:** shape `(4000, 50)`, `float32`, **`all_finite = True`**, `mean = -0.2756`, `std = 3.0801`, `min = -7.8438`, `max = 9.0625`, SHA **`a8eff2e4620b74035e15df5391bc856d761f9c8b3129d485eb96e722967ca4cd`** (`dev/manifest.json` 일치); `dev_seconds = 2,202.1s (0.61h)`, `scoring_pairs_per_second = 90.8`, `session_seconds = 13,225.9s (3.67h)`; 단독 DEV `Hits@1/5/10/20/50 = 1,511 / 2,401 / 2,817 / 3,205 / 3,675`, `MRR@10 = 0.474318`.
      - **피크 VRAM (`p4b_vram_20261205.csv`, 30초 간격 464샘플):** 학습 피크 **`13,772 MiB (13.449 GiB)`**, DEV 채점 피크 **`15,036 MiB (14.684 GiB)`** (`2026/12/05 14:51:13 UTC`).
      - **회수 후 `df -h /home/ec2-user/SageMaker` (`p4b_retrieve_meta_20261206.txt`):** `49G` 중 `32G` 사용 / **`15G` 여유 (`68%`)** (`p4b_xlmr_20261205/` 총 `11G`; `operations/disk_after.txt` 기준 tar 전은 `31G 사용 / 16G 여유 67%`).
      - **비용 & `Stopped` 최종 확인 (`01:34 KST`):** SageMaker 콘솔(`ku-bda-85`) **`Stopped`** (`시작` 버튼 활성화) 확인, 비용 대시보드 `82,142원` → **`82,574원 (82.6%) · 중지 / 0원`** (회수 세션 `+432원`; 95%까지 `12,426원 ≈ 5.85h`, 97%까지 `14,426원 ≈ 6.79h` 잔여).
    - **Kaggle `ELECTRA` v2 (`00:38 KST`):** 계속 `QUEUED` (약 6시간 경과, 취소·재푸시 미실행, `12-06 09:00 KST` 기준 모니터링 지속).
    - **Kaggle `ELECTRA` v2 취소 → v3 재푸시 (`2026-12-06 01:39 KST`, 사용자 승인):** 7시간 이상 `QUEUED` 고착으로 사용자 지시에 따라 v2 `Stop Session` (`CANCEL_ACKNOWLEDGED`) 후 동일 코드(SHA `51fdbd17…`)·동일 private 데이터셋으로 Version 3 (`GPU T4×2`) 재푸시.
    - **Claude §22·§23 반영 & Kaggle `ELECTRA` v3 실행 확인 (`2026-12-06 08:54 KST`):**
      - Claude §22·§23 독립 검증 확정: `XLM-R-large`는 23·26 기준선 추가 및 P3-A 교체 모두 1·2단 FAIL → `XLM-R` 추가·교체 종료(Test 채점 미실행). 128개 조합 탐색 결과 26특징(`3,237`, 4위) 유지(특징 구성 변경 없음).
      - **Kaggle `ELECTRA` v3 (`run/378580940`, `GPU T4×2`) `RUNNING` 확인 (`07:43 KST` 기동, `4,253s` 경과):**
        - GPU 0/1 프로브 **모두 통과** (`g0: pearson 0.999937, p99 0.1035, max 0.3340, 37.5 pairs/s` / `g1: pearson 0.999918, p99 0.1041, max 0.4941, 37.0 pairs/s`, v1과 비트 일치 수준).
        - Test `top-50` 본 채점 진행 중: `g0 5,632/19,858 (33.9 pairs/s, ETA 10,499s)` · `g1 5,120/19,858 (33.2 pairs/s, ETA 11,094s)` → **`~12:00–12:05 KST` 완료 예정**. 완료 즉시 회수 → 수용 점검 ①②③ → R4 → 후보 CSV(미제출) 실행 예정.
    - **사전 고정 중간 점검 규칙:** 시작 직후 `session.json`에서 `deadline − started = 19800`, `gc=False/micro=1` 불일치 시 즉시 중지; update `200/250/300` 로그 손실 평균 `> 1.6` 또는 `NaN/overflow/발산` 시 즉시 중지(lr 변경 재시작 미허용). EBS 삭제 `0`건.
    - **Kaggle `ELECTRA` v2:** 취소·재푸시 금지, 계속 대기(`12-06 09:00 KST`까지 `QUEUED` 시 상태 보고; 이전 완료 시 ①②③ 수용 점검 → R4 → 후보 CSV 진행).
13. **Claude §28–§30 CPU-only 준비 완료 (`2026-12-06 10:11 ~ 10:26 KST`, AWS 0원 · API 0회 · Kaggle 푸시/제출 0건):**
    - **보너스 사전 버그 수정 (`operations/eval_p4a_electra_r4.py`, SHA `d48f8ffe…`):** 73행 `from reviewmatch.data import validate_prediction_file, write_predictions` → `reviewmatch.predictions` 수정(`--help` 임포트 정상 확인; `ELECTRA` v3 완료 시 즉시 실행 가능).
    - **A. `P3-B 2k` 분할 시험 준비 (CPU, §25/§28/§30):**
      - **H1/H2 분할·음성·H2 채점 입력 (`scripts/prepare_p3b_2k_inputs.py` SHA `ddf748fd…` → `prepared/ce_20261206_p3b_2k/`):**
        - `split_h1_h2_seed20261206.json` SHA **`a6c26b0028d4386f44e432959727dd4437eb04c6cdf06c3cceb3fc3b2c7d98fc`** (`400/400 × 5 fold`, 단일 `default_rng(20261206).permutation`, 겹침 0).
        - `preparation_manifest.json` SHA **`867d3605ef92812ba4057d1925c5965320a60f9abb7b2b427389468c2c97c72c`**.
        - H1 학습(`train_query_rows` `[2000]` SHA `c3685268…`, `train_gold_rows` `[2000]` SHA `fd88930b…`, `train_negative_pool` `[2000, 99]` SHA `68b0c302…`): `runs/stage1_lexical_v3_20261104/candidates_top200_validation.npy[:, :100]`에서 정답 제거 99개(`min_valid=99`, 정답 혼입 0, 중복 0).
        - H2 채점(`dev_query_rows` `[2000]` SHA `97376ba4…`, `dev_candidate_rows` `[2000, 100]` SHA `1fac4522…`, `h2_p3b_top100_cols` `[2000, 100]` SHA `dea9e03e…`): 기존 `P3-B` DEV 블록과 동일한 `M3+CSLS(3, 0.35, median)` top-100 마스크(`gold@100 = 1,797/2,000 = 0.8985`, `M3+CSLS@10 = 1,459/2,000`).
      - **세션 설정 (`configs/aws_ce_p3b_deberta_2k.json` SHA `e3311e8a…`, diff `runs/prep_20261206_s30/config_2k_vs_p3b.diff` SHA `545caa56…`):** `lr=7.5e-6`, `layer_decay=0.9`, `epochs=2` (`250` updates), `warmup=0.1` (25), `max_session_seconds=15600`, `reserve_seconds=1800`, `checkpoint_seconds=1800`, `keep_checkpoints=1`, `save_final_optimizer=false`, `weights_only_dtype="bf16"`, `continue_from` (fp32 `state_00002000_*.pt` SHA `2c1d6e9c…`, 폴백 `weights_only.pt` SHA `13dd9b45…`, `split_sha256` `a6c26b00…`). `--dry-run` 통과.
      - **추가 방식 코드 확장 (`runs/prep_20261206_s30/code_diff_s30.patch` 230줄, SHA `01aa9dd2…`; 기존 미커밋 변경 무손상):**
        - `src/reviewmatch/cross_encoder.py`: `save_final_optimizer` 옵션(기본 `True` 유지; `False` 시 epoch 1 끝 step 125 전체 저장 유지, 최종 step 250 전체 저장 생략 후 `weights_only.pt` 저장 및 `checkpoint_sha256` 연결, 완료 후 재개 시 `weights_only.pt` 바인딩 검증으로 재학습 방지) + 선택적 `on_step_debug=None` 훅.
        - `src/reviewmatch/ce_queue.py`: `resolve_continue_checkpoint` / `load_continue_model`(fp32 `model`만 로드, 옵티마이저·스케줄러·RNG 미로드; `weights_only.pt` 폴백), `binding`에 `parent_sha256`·`split_sha256` 명시 기록, H2 채점 직전 `weights_only.pt` 존재·SHA 검증.
        - `scripts/run_aws_p3_ce.sh`: `TRAIN_ONLY`/`CHECKPOINT_ROOT` 환경 변수 전달 2줄 추가.
      - **CPU 단위 시험 (`tests/test_p3b_2k_continue.py` SHA `1ce2971f…` + `tests/test_nonbert_ce.py`):** **`14/14 OK` (`3.12s`)** — 실제 `continue_from`+`train_cross_encoder` 경로에서 소형 `DebertaV2Model` 250 update 실행 검증: 생성 직후 `len(optimizer.state)==0`·`initial_lr == 7.5e-6 × 0.9^depth`(옛 `1.5e-5` 미혼입), update `1(1/25)·25(1.0)·250(1/225)` 그룹별 lr 정확 일치, 가중치 변화 `> 0`, step 125 전체 저장 존재 / step 250 전체 저장 부재 / `checkpoint_sha256 == weights_only.pt SHA`, `weights_only.pt` 폴백 검증, 전체 `ce_queue.run(--dev-only)` H2 채점·재개·변조 거부 검증 완료.
      - **H2 보정 평가 스크립트 (`operations/eval_p3b_2k_h2.py` SHA `33da0139…`):** 26특징·23특징 양쪽 `--self-check` 통과 — 26특징(`full 3,205/3,237`, H2 기준 `pre 1,602 / h2_csls 1,607`, 옛 B 단독 H2 마스크 `hits@1=889, hits@10=1,515, MRR@10=0.543549`) 및 23특징(`full 3,179/3,213`, H2 기준 `pre 1,588 / h2_csls 1,599`) 모두 원본 OOF 비트 일치(`a=1.0, b=0.0, delta=0/0, spearman=1.0`), 아핀 변형 `2.5x−3`에서 비보정은 `-20/-14` (26) · `-25/-29` (23) 훼손되나 보정본은 `a=0.4, b=1.2 → delta=0/0` 정확 복원 확인.
    - **B. API 상품 보강 준비 (CPU, API 0회, `sending.enabled=false` 유지, `llm_calls/calls.jsonl` 미존재):**
      - `operations/api_enrichment.py`: `self-test` 통과, `status` (`calls=0/980, sending_enabled=false`), 전체 250건 재생성·`verify` (`runs/api_enrichment_prep_20261206/full/requests.jsonl` SHA **`1d3dc562eb107dc92c9cfa78e73b058f670b0d8d8e08e5e339d2fd158d242014`** — 11-11 드라이런과 비트 일치).
      - **비중첩 1,800개 시험 12회 (`operations/build_api_pilot12.py` SHA `f21c2629…` → `runs/api_enrichment_prep_20261206/pilot_12/requests.jsonl` SHA `1e912eb5…`):** `6×200 (1,200) + 6×100 (600) = 1,800` 고유 상품(겹침 0), `verify_requests` `12/12` 통과, `--done` 재사용 시 잔여 48,200개 → 200묶음 `241`회(합 253) 또는 100묶음 `482`회(합 494).
      - **200후보·Test 특징 생성기 (`operations/build_api_enrichment_features_200.py` SHA `00fff1cc…`):** `--self-test` 통과(`api_enrichment.build_features`와 `20×200` 실제 DEV 후보에서 정확 일치).
      - **2단 관문 + R4 스크립트 (`operations/eval_api_enrichment_gate.py` SHA `24d9e3ed…`):** 26·23 기준선 양쪽 지원, `--self-check` 통과(31-격자 `dev_nested_csls` 및 임포트 검증).
      - **후보 끌어오기 사전 등록 진단 (`experiments/api_pullin_bm25f_config.json` SHA `e2ccc490…` + `operations/check_api_bm25f_pullin.py` SHA `792b0059…`):** Stage 1 v3 우승 BM25F(`field, k1=9, b=1, binary, t=5/s=3/f=0.5/d=0.25`) + 단일 고정 `enrichment=2.0`(비어 있지 않은 보강 상품 평균 길이 정규화) 1개 설정만 사전 등록. `--self-check` 통과(빈 보강어 시 Stage 1 v3 `candidates_top200_validation.npy` 4,000×200 **비트 일치**, 후보 200 밖 DEV 정답 `167`건 정확 확인, 합성 5건 시험 `5/5` 끌어오기 확인).
      - **2차 사용 상황 검색어 초안 (`experiments/api_enrichment_v2_usecase_draft.json` SHA `9445fb17…`):** `sending.enabled=false`, `max_terms=5`, `batch_size=200`, 최대 270회(`pilot_v2 6 + products_v2 250 + recovery_v2 14`, 1차 100묶음 시에도 총합 `≤ 802 ≤ 980`). `api_enrichment.py status` 정상 파싱 확인.
    - **최우선 대기:** Kaggle `ELECTRA` v3 (`task-5114`, `~12:05 KST` 알람) 완료 시 즉시 회수 → 수용 점검 ①②③ → R4 → 후보 CSV(미제출) 진행 예정. AWS `ku-bda-85` `Stopped` 유지(`82,574원 / 82.6%`).
14. **Claude §31 독립 검증 피드백 3건 반영 완료 (`2026-12-06 10:43 ~ 10:48 KST`, AWS 0원 · API 0회):**
    - **① (수정 필수) `weights_only.pt` 재개 시 `training.json` / `loss_history` 보존·복구:**
      - `src/reviewmatch/cross_encoder.py` (SHA `cab04e52…`): `save_final_optimizer=False` 완료 시 `weights_only.pt`의 `extra`에 `loss_history`·`training_seconds`·`pairs_per_second`·`amp_overflow_retries`를 함께 저장하고, 재개 시 복원. (기본 `save_final_optimizer=True` 경로는 완전 무변경.)
      - `src/reviewmatch/ce_queue.py` (SHA `d4e40690…`): `resumed_from_weights_only=True`일 때 기존 `training.json`이 `complete=True`이고 `checkpoint_sha256`가 일치하면 이전 완료 영수증을 그대로 보존·병합(`{**prev_receipt, "resumed_from_weights_only": True}`).
      - `tests/test_p3b_2k_continue.py` (SHA `7b346168…`): H2 채점 중 중단(shard 2 삭제) → `--new-session --dev-only` 재개 후 남은 shard 완료 + `loss_history`(len 4)·`training_seconds`·`pairs_per_second` 보존 assert, 및 `training.json` 삭제 후 재개 시에도 `weights_only.pt`에서 `loss_history` 복원 assert 추가. **`14/14 OK` (`4.46s`)**.
      - 갱신 패치: `runs/prep_20261206_s30/code_diff_s30.patch` (SHA `0dc3b134…`).
    - **② (권고 반영) `configs/aws_ce_p3b_deberta_2k.json` `reserve_seconds: 1800 → 900`:**
      - 활성 작업 한도 `14,700s (4.08h)`로 확대(추정 3.44h 대비 여유 `~38분`). 새 SHA **`cadde80c…`**, diff `runs/prep_20261206_s30/config_2k_vs_p3b.diff` (SHA `00be201f…`), `ce_queue --dry-run` 통과(`max_session_seconds=15600, reserve_seconds=900, depth=100`).
    - **③ (API 관문 사전 강화) `operations/eval_api_enrichment_gate.py --self-check` (SHA `a62dff75…`):**
      - 실제 기준 스택 OOF 재현 검사 추가 및 양쪽 통과: `base_stack=26` (`86.7s`, `pre=3205, dev_fixed=3237, dev_nested=3234`) · `base_stack=23` (`80.7s`, `pre=3179, dev_fixed=3213, dev_nested=3200, bit_equal_23=True`).
    - **④ (운영 메모 확인):** AWS 2k 실행 시 `CHECKPOINT_ROOT` = P3-B 체크포인트 EBS 폴더, `DEV_ONLY=1`, 첫 로그 `continue_from state_00002000… fallback=False` 및 SHA 앞자리 확인 예정(사용자 승인 후 실행).
15. **Kaggle `ELECTRA` v3 회수 · 수용 점검 ①②③ PASS · §8.10 R4 `FAIL` (미제출) + AWS `P3-B 2k` 가동 (`2026-12-06 11:21 ~ 12:40 KST`):**
    - **A. 최우선 Kaggle `ELECTRA-large` Test `top-50` v3 (`min536/reviewmatch-p4a-electra-test-20261205`, `COMPLETE` `11:58 KST`, 소요 `15,260s` = `4.24h`, T4×2):**
      - 회수 경로: `runs/kaggle_p4a_electra_test_20261205_retrieved/` (`electra_test_top50_scores_19858x50.npy` SHA **`aed3f06641d373868ad5af2fd896bb0322c6c64b6dbf9e3b86a63751e36bd252`**).
      - **사전 수용 점검 ①②③ (전부 PASS, `runs/eval_p4a_electra_r4_20261206_final/acceptance_checks.json`):**
        - **① 프로브 재현 (v3 vs 1차 프로브):** `g0 (64, 25)` `pearson=1.0, mean_abs=0.0, max_abs=0.0` (SHA `d1f46bcf…` 비트 동일), `g1 (64, 25)` `pearson=1.0, mean_abs=0.0, max_abs=0.0` (SHA `b78db210…` 비트 동일) → **PASS**.
        - **② Test 무결성·열 정렬:** `complete=True`, shape `(19858, 50)`, `float32`, `all_finite=True`, `session_summary` SHA 일치, `dataset/manifest.json` (`6db0a091…`)·`deploy_bundle.bin` (`b6bae9b4…`)·`weights_sha256` (`f17bbca3…`) 체인 일치, `test_top50_cols.npy` (`81311e23…`) 일치, `g0 (900fce11…)` + `g1 (3c9f73b9…)` 워커 원본 및 결합 배열 비트 일치 → **PASS**.
        - **③ Test vs DEV 분포 (`DEV 14137ee0…`):** DEV `mean -1.51297, std 3.24660` vs Test `mean -1.48454, std 3.20387`, `|dmean|/std_dev = 0.00876 (≤ 0.25)`, `std_ratio = 0.98684 (0.85–1.15)` → **PASS**. (추가 정렬 확인: `corr(ELECTRA, P3-A)` DEV `0.81629` vs Test `0.80316`, `col0` DEV `3.4895` vs Test `3.4787`.)
      - **§8.10 R4 결과 (`operations/eval_p4a_electra_r4.py` SHA `70b85a08…` → `runs/eval_p4a_electra_r4_20261206_final/summary.json`, `cand26_electra_inner5_r4_seed42.npz` SHA `9f08b1eb…`):**
        - **주 관문 (Primary Nested vs `B_primary = 3,216`):** `3,216 → 3,223` (**`+7`**, `+0.175%p`, `51W/44L`, **`95% CI [-0.3000, +0.6500]%p`**, `P(diff≤0)=0.2505`), 점추정 `> 3,209` (`True`)이나 **95% CI 하한 `> 0` 미달 → `FAIL`**.
        - fold별 선택: fold `0–3` `csls(10, 0.5, median)` (`635, 649, 642, 664`), fold `4` `csls(10, 0.2, median)` (`633`). 전체 fold Primary 최댓값: `csls(10, 0.5, median)` = `3,231` (기준 `3,221`, `+10`).
        - 참고 Primary 고정 `(10, 0.35, median)`: `3,216 → 3,223` (`+7`, `48W/41L`, `95% CI [-0.2750, +0.6500]%p`).
        - 참고 단계·격자·대조군: 사전 CSLS `3,179 → 3,205 (+26)`, DEV-only 고정 `3,213 → 3,237 (+24)`, DEV-only nested `3,200 → 3,234 (+34)`, Primary 30-설정 격자 `30/30` 승 (`min +5, median +23.0, max +29`), inner5 무작위 대조군 3종 Primary Nested `3,218 / 3,212 / 3,221` (ELECTRA 대비 `+5 / +11 / +2`, 모두 CI 하한 `≤ 0`).
      - **후보 CSV (미제출 보관):** `runs/eval_p4a_electra_r4_20261206_final/2024320196_final.csv` (SHA **`93b92b08f3a73cb30d16baa2886a20fc5146a346ccf3b2631b01eb8f0ba48e1b`**, `19,858`행, `valid=True`, `ref 59349738` 대비 `top1_agreement 0.8540`, `top10_mean_overlap 8.4702`). R4 `FAIL` 및 사전 승인 전 제출 금지 원칙에 따라 **미제출**. 채택 기준선은 **23특징 (`ref 59349738`, `B_primary = 3,216`)** 유지.
    - **B. 승인된 AWS `P3-B 2k` 세션 가동 중 (`ku-bda-85`, `11:21:31 KST` 시작, 세션 전 비용 `82,574원 / 82.6%`):**
      - 승인 단건 삭제: XLM-R `state_00002000_1796482226036564913.pt` (`6.3 GiB`)만 삭제(`df -h` `15G → 22G` 여유; P3-B `2c1d6e9c`/`13dd9b45` 무손상).
      - `aws_ce_p3b_deberta_2k.json` (`cadde80c`), `DEV_ONLY=1`, `CHECKPOINT_ROOT` 지정 기동(`11:38:22 KST` 재기동, `11:54:54 KST` 학습 시작, `stop_at = 15:59:54 KST`): `continue_from state_00002000… (sha 2c1d6e9c0c78, step 2000, fallback=False)`, `update 1/250 loss 0.5184 pairs/s 4.1`, `update 50/250 loss 0.5471 pairs/s 5.7`, `step 57/250 pairs/s 5.70` (VRAM `12,830 MiB`, GPU `100%`, 경보선 `5.2` 이상). 학습 종료 `~13:30 KST`, H2 채점 종료 `~15:20–15:25 KST` 예상 (`13:40 KST` 중간 점검 타이머 예약).
16. **Claude §33 후속: `P3-B 4k` CPU 준비 완료 + API 래퍼 오류 문구 `read -rs` 통일 (`2026-12-06 13:21 ~ 13:27 KST`, AWS 0원 · API 0회):**
    - **A. `P3-B 4k` 전량 DEV 이어학습 준비 (실행은 2k H2 `--stack 23` 판정·비용 ≤ `91,690원`·사용자 승인 후):**
      - 입력 생성 (`scripts/prepare_p3b_4k_inputs.py` SHA `bc90cfc7…` → `prepared/ce_20261206_p3b_4k/`, `preparation_manifest.json` SHA **`77d6f45f…`**):
        - 학습: DEV 전체 `4,000`질의 (`train_query_rows` `[4000]` `2e4db734…`, `train_gold_rows` `[4000]` `cd497331…`, `train_negative_pool` `[4000, 99]` `224cb4d8…`, `min_valid=99`, H1 구간 2k와 비트 일치).
        - DEV parity probe: `H2[:64]` `64 × 100 = 6,400`쌍 (`dev_query_rows` `ca3e2483…`, `dev_candidate_rows` `f683deaf…`, `probe_dev_indices` `5ddc2413…`, `probe_p3b_top100_cols` `47857b4d…`, 2k `H2[:64]`와 비트 일치, `gold@100 = 56/64`, AWS L4 bf16 약 3.7분).
      - 설정 (`configs/aws_ce_p3b_deberta_4k.json` SHA **`423f1f6c…`**): 시작점 `2c1d6e9c` (폴백 `13dd9b45`), `epochs=1` (`250` updates), `lr=7.5e-6`, `warmup=0.1` (25), `layer_decay=0.9`, `save_final_optimizer=false`, `weights_only_dtype="bf16"`, 잠정 `max_session_seconds=9000 / reserve_seconds=600` (2k 정산 후 승인 시 실제 잔액 기준 재고정). `ce_queue --dry-run` 통과.
      - 단일 명령 원격 기동 스크립트 (`scripts/launch_aws_p3b_4k_remote.sh` SHA `46956da7…`) + 오버레이 ZIP (`scripts/build_aws_p3b_4k_overlay.py` SHA `25622b9e…` → `prepared/deploy_aws_p3b_4k_overlay_20261206.zip`, `41`파일, `6.14 MiB`, SHA **`f939dff3…`**): `final_project/pyproject.toml`, `preflight_aws.py`, `run_aws_p3_ce.sh`, `ce_inputs/*` 포함 검증 완료; 완료 시 `weights_only.pt` (`830 MiB`) 무복사 하드링크(`~/SageMaker/p3b_4k_weights_only.pt`) 및 `p3b_4k_lite_20261206.tar.gz` 생성, `300s` 가드 자동 정지(`/tmp/no_autostop` 제어).
      - 단위 시험 (`tests/test_p3b_4k_continue.py` SHA `a32b08e4…` + `test_p3b_2k_continue.py` + `test_nonbert_ce.py`): **`17/17 OK` (`1.433s`)**.
    - **B. API 래퍼 오류 문구 보완:** `operations/run_api_pilot12_safe.sh` (새 SHA **`0a929057…`**, `bash -n` OK) 키 미설정 오류 메시지도 `read -rs` 서브셸 안내로 통일(호출 0회 유지).
17. **AWS `P3-B 2k` 완료 · 회수 · 즉시 정지 · `--stack 23` H2 판정 `STOP_SAFE_ONLY (4k NO-GO)` (`2026-12-06 15:23 ~ 15:31 KST`):**
    - **실행 완료 & 회수 (`runs/aws_p3b_2k_20261206_retrieved/`):**
      - `EXIT_CODE=0` (`15:23 KST` 채점 종료, `15:24:32 KST` 패키징 완료), `p3b_2k_lite_20261206.tar.gz` (`343 KB`, SHA **`9e80d649…`**) 로컬 다운로드·SHA 일치 검증 완료.
      - `training.json` (SHA **`67993b97…`**): `complete=true`, `250/250` updates (`5,581.8s`, `5.7 pairs/s`, `amp_overflow_retries=0`), `continue_from state_00002000…` (`2c1d6e9c…`, `fallback=false`), `checkpoint_sha256` = `weights_only.pt` (`870,260,107 B`, `bf16`, SHA **`ef7ee96fa58495b699be26da305b16c54db2fcc6b0e9210682c63926e4159f95`**), 250개 손실 전부 유한, 50 update 구간 평균 5개 **`[0.55259, 0.49774, 0.50524, 0.51931, 0.47660]`**.
      - `dev/scores.npy` (`2000×100`, `800,128 B`, `all_finite=true`, SHA **`93ada33d…`**), `dev/manifest.json` (`fa356d50…`, `200,000`쌍 `6,861.0s`, `29.2 pairs/s`), `dev/binding.json` (`7a87a670…`, `identity = fdd6fcc7…:dev`가 `checkpoint ef7ee96f…`와 정확 일치 검증), `dev_metrics.json` (`ab14097b…`).
      - 종료 후 `df -h /home/ec2-user/SageMaker`: `32G/49G` 사용, 여유 `15G` (`69%`, `compact.tar.gz` `658 MB` 생성 포함, 추가 삭제 0건, 11:33 1차 실패 잔여물 0건).
    - **인스턴스 정지 & 실비용 확정:**
      - `15:28:32 KST` `ku-bda-85` 정지 (`15:28:48`·`15:30` 대시보드 이중 확인: **`91,210원 (91.2%) · 중지 · 0원`**, `page 169` 연결 끊김 확인).
      - 이번 2k 세션 실과금: `82,574원 → 91,210원` (**`+8,636원`**, 약 **`4.07h`**, `11:21:31 → 15:28:32`).
    - **사전 등록 H2 평가 (`operations/eval_p3b_2k_h2.py --stack 23`, `runs/eval_p3b_2k_h2_20261206_stack23/summary.json`):**
      - 보정 계수: `a = 1.03139383`, `b = 0.86207634` (`old -4.4188 ± 3.7244` → `raw -5.1201 ± 3.6111`, `raw - old mean = -0.7013`, `std ratio = 0.9696`).
      - **주 판정 (보정본, 고정 23특징 스택 B 3특징 교체):**
        - **1단 (`pre-CSLS`)**: `1,588 → 1,584` (**`-4`**, `-0.20%p`, `11W/15L`, `95% CI [-0.700, +0.300]%p`, fold별 `[0, +3, -3, -3, -1]`)
        - **2단 (`H2-CSLS 10/0.35/median`)**: `1,599 → 1,597` (**`-2`**, `-0.10%p`, `11W/13L`, `95% CI [-0.600, +0.400]%p`, fold별 `[0, +2, -4, -1, +1]`)
      - 참고 (비보정 원점수): 1단 `1,588 → 1,588 (+0, 15W/15L, CI [-0.550, +0.550]%p)`, 2단 `1,599 → 1,596 (-3, 11W/14L, CI [-0.650, +0.350]%p)`.
      - 참고 (B 단독 H2 마스크 `1,797`정답): `hits@1 889 → 908 (+19)`, `hits@10 1,515 → 1,528 (+13)`, `MRR@10 0.543549 → 0.551123 (+0.007574)`, 질의 안 Spearman `mean 0.9886 / median 0.9907 / min 0.9187`.
      - **최종 판정:** **`STOP_SAFE_ONLY` (`proceed_to_4k = false`)** — 사전 등록 규칙(`보정 1단 ≥ 0 AND 보정 2단 ≥ 0`) 미달로 **4k 미진행**, AWS `ku-bda-85` `Stopped` 유지(`91,210원 / 91.2%`), `ref 59349738` (23특징, Public `0.82374`) 유지.
      - **Claude `c22` 독립 검산 일치 확정 (`15:36 KST`):** `summary.json` 전 수치·회수 SHA 5개·`binding identity fdd6fcc7`·23특징 `inner5` 비트 일치 확인. `2k` 점수는 스택·제출에 미사용, `4k` 설정·준비물 및 EBS `2k` 파일(`state_00000206`, `weights_only.pt`)은 무삭제 보관, AWS 잔여 여유(`95%`까지 `~1.78h`, `97%`까지 `~2.73h`)는 API pull-in 결과(`≥ 20` 시 CE 채점 비용 사전 추정)까지 보류.
18. **① `base23 inner5` CSV 생성 · Claude `c24` 독립 검증 PASS · 1회 제출 완료 (`2026-12-06 16:12 ~ 16:21 KST`):**
    - 생성: `operations/build_base23_inner5_csv.py` (SHA `7cbeb99f…`) → `runs/sub_base23_inner5_20261206/2024320196_final.csv` (SHA **`1470bd68e33e49bee0f2ad98c9902f21065963c64211f1654070eaa3fbc769c0`**, `19,858`행, `11`열, `valid=True`, `csls(10, 0.5, median)` `full_dev_primary=3,221`, DEV Primary Nested `3,216`).
    - Claude `c24` 독립 검증: `19,858/19,858` 질의 top-10 순서까지 완전 일치·형식 통과. (② ELECTRA 26은 R4 FAIL로 미제출 유지.)
    - 제출 영수증: **`Submission ref: 59428530`** (`2026-12-06 16:20:45 KST`), **`Public 0.82374`** (기존 `ref 59349738` `0.82374`와 소수 5자리 동점, 현재 리더보드 **10위** `korea-dt-85`; 9위 `0.83472`, 11위 `0.82284`). 사전 고정 규칙에 따라 DEV 기준(`3,216`, 시드 분산 `7.1 → 1.4` 축소)인 **`ref 59428530`을 최종 선택으로 유지**.
