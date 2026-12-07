# P3 완료 실행 문서 (P3-A·P3-B·P3-C 마무리) — 2026-12-02

> **상태:** S0(코드·설정·overlay)과 S7-1~3(A2 Kaggle 채점, 15:59 시작)은 Antigravity가 진행했다(P3 기록 §6). D1+D3는 16:46에 승인되어 S1 통과, S2 진행 중이다(P3 기록 §6.3). **D4는 Kaggle로 확정했다(사용자 결정, 12-02 18:24).** D5는 12-03 DEV 관문 뒤 정한다. 작성 2026-12-02 15:30 KST, 15:45·16:16·16:20·18:05·18:24 갱신. 작성자는 Claude(coordinator)다. **§4(R1–R7)는 15:57 사전 등록 이후 바꾸지 않았다.**
> **기준 문서:** [P3 실행 기록](P3_EXECUTION_LOG_20261202.md), [Plan v5.2](MASTER_PLAN_V52_20261202.md).
> - P3 범위(v5.2의 Phase A·Phase C)는 이 문서를 따른다.
> - v5.2의 Phase B·D는 범위 밖이다(§9 인계).
>
> **프라이버시:** 집계 수치, 경로, SHA만 적는다. 리뷰 원문, 개별 ID, CSV 행은 넣지 않는다.
> **불변 원칙:**
> - `epochs = 2`를 줄이지 않는다.
> - LLM API는 0/1,000회 보류를 유지한다.
> - Kaggle 제출, AWS 실행, 커밋·push는 매번 명시 승인 후에만 한다.
> - FP-12(추가 Public 튜닝)는 하지 않는다.
> - freeze는 12-10~12, 최종 마감은 12-19 23:59 KST다.

---

## 0. 완료 정의 (P3가 끝났다고 말할 조건)

1. **P3-B 판정:** 학습(2 epoch)과 DEV full-150 채점을 마치고, §4 사전 등록 관문의 채택/미채택 판정을 기록했다.
2. **채택 시 후보 검증:** test top-K 채점과 최종 후보 CSV 검증을 마쳤다.
   - CSV 조건: 19,858행, 11열, 질의 순서 일치, 행마다 서로 다른 카탈로그 ID 10개
   - Claude 독립 재계산과 일치해야 한다.
3. **P3-C 판정:** 추가 후보 진단 관문은 통과했다(§1). A2(추가 50칸 채점과 융합 관문, S7)와 P3-B와의 결합(R7) 판정을 기록했다.
4. **최종 확정:** 최종 P3 후보 1개와 대체 1개를 확정했다. 제출(사용자 승인)과 Public 점수를 기록했다.
5. **회수:** 모든 산출물을 로컬에 회수하고 SHA-256을 기록했다. AWS가 `Stopped`인지 대시보드에서 확인했다.
6. **문서 갱신:** P3 실행 기록, `experiments/results_log.md`, `submissions/README.md`를 갱신했다.

## 1. 현재 상태 (12-02 15:45 KST, 파일·기록 기준)

### P3-A (RoBERTa-large): 완료
- DEV 단독 hits@10: 2,786
- `M3+P3-A`: pre-CSLS 2,925, DEV-only nested 2,957
- primary nested: **2,976** (k=10, λ=0.5, median, 5/5 fold)
- **Public 0.76664** (ref 59238092, 16위). CSV SHA `8f17fb44…`
- 근거: P3 기록 §2

### P3-C (bi-encoder): 150개 안 재정렬은 미채택, 추가 후보 진단은 통과
- 추가 후보 회수 진단(`operations/p3c_extra_recall_diag.py`, 로컬 MPS, AWS 0원)이 끝났다. 출력은 `runs/p3c_extra_diag_20261202/summary.json`, 기록은 P3 기록 §4.1이다.
- 관문(추가 50칸이 후보 밖 정답 352건 중 100건 이상 회수)을 **185건으로 통과**했다.

  | 추가 칸 | +10 | +20 | +30 | +40 | +50 |
  |---|---:|---:|---:|---:|---:|
  | 회수 (352건 중) | 96 | 118 | 142 | 167 | 185 |

- **Claude 독립 재계산이 일치한다:** 추가 후보가 각 질의의 150개와 겹치는 행 0, 중복 0, 다섯 칸 수 모두 같다.
- 이것은 후보 천장이 3,648에서 3,833으로 오른다는 뜻이다. top-10 적중이 실제로 늘어나는지는 A2 관문으로만 판정한다.
- A2(S7)는 Antigravity가 15:59 Kaggle T4×2에서 시작했다(예상 완료 약 19:40, P3 기록 §6.2).

### P3-B (DeBERTa-v3-large): 스모크 진단까지 완료
학습은 아직 시작하지 않았다. L4 실측 결과:

| 조건 | 속도 / 메모리 |
|---|---|
| deterministic 켬 | 1.5–1.6 pairs/s |
| deterministic 끔 + gc 켬 + 학습 모드 (micro=4) | 5.68–6.85 pairs/s, 피크 10.3–11.0 GiB |
| deterministic 끔 + gc 켬 + 학습 모드 (micro=2) | 5.66–6.92 pairs/s, 피크 8.5–8.8 GiB |
| gc 끔 + micro=1 (실제 큐 학습) | 522 MiB 초과로 OOM |
| DEV 추론 | 29.3 pairs/s |

AWS runtime venv의 protobuf 충돌은 이미 해결했다. 근거: P3 기록 §5.

### 자원
- **AWS:** 14:11 정지, 14:16 대시보드에서 17,804원(17.8%) 확인.
  - 95%까지 남은 시간: **41.1h**(가이드 단가 1,880원/h) ~ 44.1h(관측 단가 약 1,750원/h)
  - 중지 중에도 디스크 비용이 붙는다(AWS 안내).
- **Kaggle T4×2:** 12-05 09:00 KST까지 약 20.5h(A2가 약 3.7h를 쓰면 약 16.8h), 이후 매주 +30h.
  - 세션 상한 12h(P3-A test가 9h14m 돌았다). 대화형 세션은 유휴 상태여도 할당량을 쓴다.
- **Colab:** 42.93 유닛. reCAPTCHA 때문에 자동 조작이 불가하고, 사람만 쓸 수 있다.

## 2. 재검토에서 바꾼 점 (보완 14건)

| # | 항목 | 이전 | 변경 | 근거 |
|---|---|---|---|---|
| 1 | P3-B 착수 시점 | v5.2: API 판단 뒤 최종판으로 12-08까지 착수 | **지금 착수 (D1)** | (a) 1사이클이 연속 25–31h다. 12-08에 착수하면 freeze 전에 재시도할 여유가 없다. (b) API 시점은 정해지지 않았다. (c) AWS 시간은 95% 가산점을 받으려면 어차피 써야 한다. |
| 2 | 세션 상한 | `max_session_seconds` 39,600: 학습 10.5h에서 멈추고 `AUTO_STOP`이 인스턴스를 끈다. 사람이 다시 켜야 한다. | **75,600** (reserve 1,800) | 학습과 DEV를 한 세션에서 끝낸다. 12.6 + 5.7 + 0.2 = 18.5h이고, 5.0 pairs/s로 느려져도 20.1h다. |
| 3 | DEV 채점 깊이 | v5.2: top-60 (2.3h) | **full-150 (5.7h)** | config에 사전 등록한 test 깊이 규칙이 full-150 대비 마스킹 손실을 요구한다. test 드라이버의 probe 기준값도 full-150 DEV에서 나온다. 또 지금 DEV 입력의 열 순서는 M3+CSLS 순위가 아니다(앞 60열 중 M3+CSLS top-60은 59.3%, 정답 3,355건 vs 3,554건). top-60만 채점하려면 입력을 다시 정렬해야 하고, 그러면 binding이 바뀐다. |
| 4 | test K 규칙 | 사전 등록: 손실 ≤ 2면 top-60, 아니면 full-150 | **K ∈ {40, 60, 80, 100} 중 손실 ≤ 2인 최소 K, 없으면 150** (§4 R3) | full-150 test는 28.2h라 AWS 단독으로는 못 한다. P3-B 점수를 보기 전에 고치므로 사전 등록 성격은 유지된다. |
| 5 | 관문 기준선 | `eval_p3_gate.py`는 M3(2,853)와 M3+CSLS(2,876) 대비로만 비교 | **M3+P3-A 대비** (pre 2,925 / DEV-only nested 2,957) | P3-B config의 adoption 문구("current post-CSLS baseline")를 구현에 맞춘다. |
| 6 | test 채점 장비 | 직전 답변: Kaggle | ~~AWS L4가 기본, Kaggle은 비상용~~ → **Kaggle T4×2 확정** (D4, 사용자 결정 12-02 18:24: 나중의 AWS 학습, 특히 DeBERTa 20k 여지를 남긴다. 실측 단가 2,124원/h로 S2 뒤 95%까지 약 17.7h뿐이다). 처음 판단의 근거는 오른쪽에 남긴다 | (a) Kaggle 할당량은 이미 A2(3.7h)와 Phase B(약 18–20h)로 병목이다. (b) AWS는 써야 가산점을 받는다. (c) DEV와 같은 bf16이다. (d) 체크포인트를 외부에 올릴 필요가 없다. |
| 7 | gc 끔 옵션 | 직전 답변: 벤치 후 검토(약 3h 단축) | **폐기. gc=True, micro=4 고정** | 실제 큐 학습에서 gc 끔·micro=1이 OOM 났다(P3 기록 §5). |
| 8 | AWS 코드 동결 | 없음 | 본 실행부터 DEV가 끝날 때까지 AWS 쪽 `final_project/{src,scripts,configs,tests}`를 바꾸지 않는다. 새 스크립트는 `operations/`에만 둔다. | `source_fingerprint()`가 이 폴더들을 해시해 세션 binding에 넣는다. 바뀌면 재개가 거부된다. |
| 9 | 디스크 | 없음 | 착수 전 여유 공간 **20 GB 이상** 확인 | `checkpoint_write`는 새 파일을 쓴 뒤 옛 파일을 지운다. 그 사이 상태 파일(약 7GB)이 잠시 2개가 된다. |
| 10 | 자동 중지 대비 | 터미널에서 직접 실행 | 본 실행은 터미널에서 하고, **모니터는 노트북 셀에서 실행**한다(5분마다 출력, 큐가 끝나면 셀도 끝남) | 과목 안내 기준으로 자동 중지는 "실행 중인 셀과 입력이 없는 상태가 60분"일 때 작동한다. 터미널만으로 버틴다는 근거는 P3-A 약 5h 실측뿐이다. 노트북 인스턴스용 자동 중지 스크립트가 터미널을 보는지는 확인하지 못했다(터미널을 유휴 판정에 넣는 것은 Studio 문서다). DEV full-150의 shard 출력 간격은 43.7분이다. |
| 11 | test top-K 실행 경로 | config에 문구만 있고 구현 없음 | **재정렬 빌더 + test 전용 드라이버** (기존 Kaggle 커널 재사용) | `ce_queue`는 test 전에 DEV를 다시 채점한다. 준비 폴더를 바꾸면 binding이 어긋난다. |
| 12 | 융합 방식 | A(score·rank·gap 추가) / B(z-평균) | **변경 없음** | 점수 척도가 다른 재정렬기는 순위 기반 결합이 견고하다는 보고가 있다. A에는 rank 특징이 이미 들어 있다. |
| 13 | 가속 라이브러리 | — | **이번 학습에는 쓰지 않는다** | DeBERTa-v2는 SDPA 경로를 확인하지 못했다(eager). FlashDeBERTa는 출처가 엇갈린다: 저장소 README는 역전파를 향후 과제로 적었고, 2026-11 논문은 역전파 커널과 L4 실측(DeBERTa-v3-base, 512토큰 1.6배)을 보고한다(§10). 그래도 쓰지 않는 이유는 셋이다. (a) 논문 배율을 그대로 적용해도 줄어드는 학습 시간은 최대 약 4.7h인데, 새 의존성 설치·정합 검증·스모크에 드는 달력 시간이 그와 비슷하거나 더 길다. AWS 시간은 가산점 때문에 오히려 써야 한다. (b) 모델 코드 경로가 바뀐다. (c) 수치가 base 모델 단일 구성이다. test가 K ≥ 100일 때만 추론용 선택지로 두고, 점수 일치 probe를 필수로 한다. |
| 14 | P3-C와 P3-B의 진행 순서 | v5.2: A1 통과 시 A2를 별도 진행 | **A2를 Kaggle에서 P3-B와 병행하고, 결합 규칙 R7을 사전 등록** | A1이 통과했다(§1). 두 트랙은 끝나는 시점이 다르다. 무엇을 기준선으로 쓸지 미리 정하지 않으면 결과를 본 뒤 순서를 고르게 된다. |

**top-K 커버리지 (Claude 재계산, 관문의 마스킹 기준과 같은 계산):**
- M3+CSLS 순위 기준으로 top-40/60/80/100 안에 든 DEV 정답은 **3,464 / 3,554 / 3,610 / 3,626**이다(풀 안 정답 3,648).
- 따라서 K별 마스킹 손실 상한은 184 / 94 / 38 / 22다.
- P3-A에서 top-60 마스킹은 손실이 없었다. 처음 기록된 +14(2,971)는 NaN 전파 버그가 있던 진단 코드의 값이고, S0-3에서 고친 코드로는 2,958 vs 2,957(+1)이다.

## 3. 사용자 결정 (실행 전)

| ID | 결정 | 선택지 (권장 먼저) |
|---|---|---|
| **D1** | P3-B 착수 시점 | **지금(12-02 밤)** / v5.2 원안 유지. 원안을 유지해도 재시도 여유를 위해 늦어도 12-06에는 착수하길 권한다. |
| **D2** | 코드·설정 변경 승인 묶음 (S0) | **승인** / 거절. 거절하면 남는 길은 둘이다. (a) 실행 래퍼에서 `torch.use_deterministic_algorithms`를 무력화한다. 코드는 그대로지만 receipt가 실제 설정과 달라지므로 비권장이다. (b) deterministic을 켠 채 학습한다. 학습만 약 45–47h라 freeze 전에 끝나지 않는다. |
| **D3** | AWS 실행 승인 A: S1 스모크·재개 시험 + S2 본 실행 | **승인** (약 17–19h, 누적 약 47–54%) / 보류 |
| **D4** | test 채점 장비 | **Kaggle T4×2로 확정** (사용자 결정 12-02 18:24). Kaggle GPU 세션 시작은 관문 통과 뒤 승인 B로 따로 받는다. S3-6 fp16 probe가 실패하면 Kaggle 채점을 하지 않고 보고한다. 그때 AWS로 바꿀지는 사용자가 정하며 자동 전환은 없다. 계산은 §7 |
| D5 | 남는 AWS·Kaggle 자원의 용도 | **12-03 DEV 관문 직후 D4와 함께** 정한다(§7·§9). 아낀 AWS는 나중에 실제로 써야 95% 가산점 조건을 채운다 |
| D6 | Kaggle A2 세션 (S7, 약 3.7h, AWS 0원) | 15:59 시작됨(P3 기록 §6.2) |

## 4. 사전 등록 규칙 (P3-B DEV 점수가 생기기 전에 확정·기록)

- **R1 관문**
  - 비교 대상: 통합 변형 A(`A_add_triple`, 17특징)와 B(`B_meanz_large`, 11특징). B는 BERT-large s7, P3-A, P3-B의 z-평균이다.
  - 조건: DEV 4,000건, 고정 5 fold, paired bootstrap 10,000회, seed 42
  - 1단: M3+P3-A pre-CSLS **2,925** 대비 95% 하한 > 0
  - 2단: DEV-only nested CSLS 후 M3+P3-A+CSLS **2,957** 대비 95% 하한 > 0
- **R2 배포 변형**
  - 두 단을 모두 통과한 변형 중 2단 hits가 높은 쪽을 쓴다(동률이면 A).
  - 둘 다 실패하면 P3-B를 미채택하고, P3 최종은 0.76664 후보로 유지한다.
- **R3 test 깊이**
  - 마스킹 순위 기준은 M3+CSLS(k=3, λ=0.35, median, 사전 등록 그대로)다.
  - K = 40, 60, 80, 100 순서로 확인해, 아래 두 조건을 모두 만족하는 첫 K를 쓴다.
    - (배포 변형의 2단 hits) − (같은 변형에서 P3-B 특징을 top-K 밖은 NaN으로 둔 2단 hits) ≤ 2
    - 마스킹판도 R1의 두 단을 통과
  - 만족하는 K가 없으면 K = 150이다.
  - K < 150이면 DEV와 test 모두 마스킹판을 배포한다(같은 절차).
- **R4 최종 채택**
  - test 채점 후 primary bank(DEV fold f + test 19,858)에서 5-fold nested CSLS(기존 31점 격자)를 계산한다.
  - 이 hits가 M3+P3-A+CSLS primary nested **2,976** 대비 paired bootstrap 95% 하한 > 0이면 최종 후보를 교체한다.
  - 아니면 0.76664 후보를 유지한다.
- **R5 Public 확인**
  - R4를 통과한 후보만 사용자 승인 후 1회 제출한다.
  - Public이 **0.76664 − 0.005 미만**이면 파이프라인 오류를 의심하고, 원인을 확인하기 전까지 최종 교체를 보류한다.
  - 그 외에는 R4 결과를 따른다(최종 = 새 후보, 대체 = P3-A 후보). Public으로 추가 조정하지 않는다.
- **R6 P3-C 추가 후보의 특징**
  - 추가 후보(+50)의 P3-B 특징은 NaN이다(DEV와 test 동일). P3-B는 추가 후보를 채점하지 않는다(§9의 선택지는 별도).
  - 추가 후보의 M3 특징 처리는 A2 채점 전에 Antigravity가 등록한다(S7-2).
  - P3-B의 test 깊이는 R3대로 150개 안에서 정한다.
- **R7 P3-B와 A2의 결합**
  - P3-B와 A2는 각각 R1(2단)과 R4(primary nested 2,976 대비)를 통과해야 채택된다. 기준선은 둘 다 M3+P3-A+CSLS이고, 먼저 끝난 쪽이 다른 쪽의 기준선을 바꾸지 않는다.
  - 둘 다 통과하면 결합판(P3-B 특징 + 추가 50칸)을 만든다. 결합판은 두 단독판 중 primary nested hits가 높은 쪽 대비 paired bootstrap 95% 하한 > 0일 때만 최종이 된다.
  - 결합판이 못 넘으면 두 단독판 중 primary nested hits가 높은 쪽이 최종이다. 동률이면 후보 150개를 유지하는 P3-B 단독판으로 한다.
  - 하나만 통과하면 그 단독판이 최종이다.

## 5. 실행 단계

### S0 사전 준비 — 로컬 CPU, GPU 0 (승인 D2). 담당 Antigravity, 검토 Claude

S0-1~3과 S0-7은 S1보다 먼저 끝내야 한다. S0-4~6은 S2가 도는 동안 해도 된다(`operations/`는 binding에 포함되지 않음).

| 단계 | 내용 | 통과 조건 |
|---|---|---|
| S0-1 | **deterministic 플래그.** `seed_everything(seed, warn_only=False, deterministic=True)`로 바꾼다. `False`면 `torch.use_deterministic_algorithms(False)`를 호출하고, 반환 receipt에 `"deterministic"`을 기록한다. `train_cross_encoder`(`cross_encoder.py:208`)와 `ce_queue.run`(`ce_queue.py:206`)은 trial 값(없으면 plan 값)을 넘긴다. 기본값은 True라 기존 config와 P3-A 동작은 그대로다. | 신규 테스트 3개(기본 경로, False 경로, receipt 기록) 추가 후 전체 테스트 통과: `PYTHONPATH=src .venv-rerank/bin/python -m unittest discover -s tests` (torch가 필요한 테스트는 `.venv-neural`) |
| S0-2 | **config.** `configs/aws_ce_p3b_deberta_v3_large.json`에서 `max_session_seconds: 75600`, trial `checkpoint_seconds: 2700`, trial `deterministic: false`만 바꾼다. gc, micro=4, epochs=2, lr, LLRD, 음성 수, 입력 길이는 그대로 둔다. 신규 `configs/aws_ce_p3b_smoke_resume.json`은 같은 내용에서 `max_session_seconds: 500`, `reserve_seconds: 250`, `checkpoint_seconds: 60`만 다르다. `scripts/run_aws_p3_ce.sh`의 의존성 설치(41–44행)에 protobuf 갱신(`--upgrade --ignore-installed --no-deps`)을 넣는다. 현재 AWS runtime venv에는 이미 수동으로 적용돼 있으므로, venv를 다시 만들 때를 위한 것이다. | `--dry-run` 출력 확인. 이후 AWS 쪽 binding 대상 폴더는 동결한다. |
| S0-3 | **관문 확장.** `operations/eval_p3_gate.py`에 `--baseline-ce p3a`(기준선을 M3+P3-A로)와 B 변형용 마스킹 진단(가용 CE끼리 NaN을 고려한 z-평균)을 추가한다. `--mask-top-k`는 40/60/80/100으로 각각 실행한다. | `--ce-dev p3a=…`만 넣으면 기존 `runs/eval_p3a_gate_20261202/gate_summary.json` 수치를 재현하고, 기준선 2,925 / 2,957도 재현한다. |
| S0-4 | **test top-K 빌더** `operations/build_p3b_test_topk.py`(신규). `runs/hubness_rerank_20261129/scores.npz`의 test 5-fold 평균을 std로 나누고 CSLS(k=3, λ=0.35)를 적용한 순위로 test 후보를 재정렬해, 앞 K열이 top-K가 되게 한다. 출력은 재정렬 후보, 원래 열 인덱스 맵, SHA다. 라벨은 쓰지 않는다. | 이 순위의 top-10이 0.75073 제출 CSV(`db6f596b…`)와 19,858행 일치 |
| S0-5 | **test 채점 launcher** `operations/launch_p3b_test_topk.py`(신규, `operations/launch_kaggle_p3a_test.py` 기반). 커널 `operations/kaggle_p3a_test_session.py`는 모델에 무관한 구조이고 `--input-root`·`--work`·`--unpacked` 인자와 GPU 수 감지(202행)가 있어 그대로 쓴다. 단, probe 조건식(116행)에 `np.isfinite` 검사를 더한다. 지금 식은 NaN이 나오면 두 비교가 모두 거짓이 되어 통과한다(`kaggle_p3a_extra50_session.py:125`에는 이 검사가 있다). AWS 배포 묶음에는 `final_project/operations/`가 없으므로 커널 스크립트를 세션 묶음에 넣는다. DeBERTa 값을 주입한다: 토크나이저의 sep_id·pad_id, `double_sep: false`, 재정렬 test 후보 번들, P3-B DEV 앞 4 query로 만든 `dev_probe_4x150.npy`. parts는 AWS면 `[(0,K)]`, Kaggle이면 2분할이다. | 적은 행으로 CPU 드라이런 통과, NaN을 넣은 probe는 실패 |
| S0-6 | **최종 빌더** `operations/build_p3_final_submission.py`(신규, `operations/build_p3a_submission.py` 기반). 특징은 M3 + P3-A triple + P3-B triple(R3 마스킹 동일 적용)이고, A2가 채택되면 추가 50칸 열도 받는다(R6·R7). primary·aux nested CSLS(31점 격자), R4 bootstrap, CSV 작성·검증을 포함한다. | P3-B 없이 돌리면 P3-A 후보 CSV(`8f17fb44…`)를 재현 |
| S0-7 | **overlay 묶음과 SHA** (P3-C overlay와 같은 방식) | SHA 기록 |
| S0-8 | **사전 등록 기록.** §4와 S0-2 config의 확정 시각을 P3 기록에 남긴다. P3-B DEV 점수가 생기기 전이어야 한다. | 기록 시각 < S2 DEV 시작 |

**S0 검토 결과 (Claude, 16:16):** Antigravity가 15:57에 S0-1~3·S0-7·S0-8을 마쳤다(P3 기록 §6.1).
- P3-B 스모크를 실측한 12-01 배포본과 비교하면, 바뀐 것은 deterministic 플래그(diff 기준 `cross_encoder.py` 6줄, `ce_queue.py` 5줄, `artifacts.py` 18줄)와 실행 스크립트 4줄뿐이다. 기본값 True는 예전과 동작이 같다.
- overlay 8개 파일의 SHA가 작업 트리와 같다(`prepared/deploy_aws_p3b_overlay_20261202.zip`, `718e046f…`). config 값도 S0-2와 같고, 스모크용 config는 세 키만 다르다.
- 단위 테스트 135개가 두 환경에서 통과했다(skip 34 / 9).
- 런북에 없던 추가가 하나 있다: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. 메모리 조각화를 줄이는 설정이고, S1에서 이 설정으로 속도와 메모리를 다시 잰다.

### S1 AWS 스모크·재개 시험 (승인 A, 약 0.5h)

1. **시작:** 대시보드에서 `Stopped`와 누적 %를 확인한다. Start → `InService` → JupyterLab Terminal을 연다.
2. **디스크:** `df -h /home/ec2-user/SageMaker`로 여유 20 GB 이상을 확인한다.
   - 부족하면 삭제 후보를 사용자에게 보고하고, 확인을 받은 뒤에만 지운다.
   - 후보: 이미 로컬에 회수해 SHA가 일치한 P3-A `checkpoint/state_*.pt`
3. **overlay:** 적용한 뒤 배포 폴더 해시를 기록한다.
4. **실데이터 스모크 (기능 확인):**
   ```bash
   SMOKE_ROWS=64 DEV_ONLY=1 bash final_project/scripts/run_aws_p3_ce.sh <BASE_PYTHON> configs/aws_ce_p3b_deberta_v3_large.json runs/p3b_smoke64_20261202
   ```
   `<BASE_PYTHON>`은 P3-A 때 쓴 conda_pytorch 파이썬이다.
5. **재개 시험:** run script 46–60행의 export(`PYTHONPATH`, `HF_HOME`, `PYTHONHASHSEED=42`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TOKENIZERS_PARALLELISM=false`, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)를 똑같이 설정한 뒤 직접 호출한다. `--smoke`는 도움말과 달리 CUDA가 있으면 GPU에서 돈다(`src/reviewmatch/ce_queue.py:179`).
   ```bash
   cd final_project
   ../runtime/bin/python -m reviewmatch.ce_queue --plan configs/aws_ce_p3b_smoke_resume.json \
     --prepared ../ce_inputs --tokens ../tokens --model-dir ../model_staged \
     --output runs/p3b_resume_20261202 --smoke 128 --train-only        # 기대: 종료코드 75 (일시정지)
   # 같은 명령 + --new-session                                         # 기대: train_complete.json
   ```
   두 번째에서도 75가 나오면 `--new-session`을 한 번 더 실행한다. 여러 번 재개되는 것도 정상으로 본다.

**G1 통과 조건:**
- OOM 0, NaN 0
- receipt에 `deterministic: false`
- 모니터에서 본 피크 VRAM < 20 GiB
- 재개 후 `completed_steps = 16`, `loss_history` 16개

실패하면 본 실행을 하지 않는다. 인스턴스를 Stop하고 원인을 보고한다.

### S2 본 실행: 학습 2 epoch + DEV full-150 (승인 A 범위, 약 16.3–18.6h)

**본 실행 명령** (Jupyter Terminal에서 배포 루트로 가서 실행한다. `nohup`으로 띄워 터미널이 닫혀도 계속 돈다):
```bash
mkdir -p operations
AUTO_STOP=1 DEV_ONLY=1 nohup bash final_project/scripts/run_aws_p3_ce.sh <BASE_PYTHON> configs/aws_ce_p3b_deberta_v3_large.json runs/aws_p3b_deberta_20261202 > operations/s2_launch.log 2>&1 < /dev/null &
tail -f operations/s2_launch.log   # 보기 전용. Ctrl-C로 tail만 끝나고 실행은 계속된다
```
- tmux는 설치 여부가 확인되지 않았고 sudo를 쓰지 않는 규정이 있어 `nohup`을 기본으로 한다.
- JupyterLab 터미널은 서버 쪽에서 돌아서, 브라우저를 닫는 것만으로는 보통 끊기지 않는다(P3-A가 약 5h 버팀). `nohup`은 터미널을 닫거나 Jupyter가 터미널을 정리하는 경우를 막는다. 인스턴스 정지는 막지 못한다.

**모니터 노트북 셀** (아무 노트북에서 실행하고 셀을 실행 상태로 둔다. 실행 스크립트가 끝나면 셀도 끝난다):
```bash
%%bash
cd <배포 루트>
while pgrep -f '[r]un_aws_p3_ce.sh' >/dev/null; do date; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; tail -n 1 operations/ce_run.log; sleep 300; done
```
- `<배포 루트>`는 본 실행 명령을 실행한 폴더다. `operations/ce_run.log`가 그 아래에 생긴다.
- 실행 중인 셀이 있으면 과목 안내 기준의 유휴 상태가 아니다. 실행 스크립트가 어떤 이유로든 끝나면 셀도 끝나고, 60분 뒤 자동 중지가 안전장치로 작동한다. 정상 종료 때는 `AUTO_STOP`이 먼저 인스턴스를 끈다.
- 찾는 대상은 `reviewmatch.ce_queue`가 아니라 실행 스크립트다(16:16 수정). 스크립트가 의존성 설치·preflight를 먼저 하므로, 처음 몇 분은 `ce_queue` 프로세스가 없어 셀이 바로 끝나 버린다.
- 진행 출력은 update 1과 이후 50 update마다(약 19분), DEV는 shard마다(약 44분) 찍힌다. 모두 `flush=True`라 `tee`를 거쳐도 바로 보인다.

**G2a (속도):** update 100 로그(약 40분 뒤)에서 **5.0 pairs/s 이상**이어야 한다. 미만이면 실행을 중단하고 보고한다.

**진행 점검** (2–3시간마다 원격 화면으로): update 진행, loss, 체크포인트 시각, 누적 비용(실행 시간 × 단가).

**예상 흐름:** 학습 10.3–12.6h → DEV 5.7h → 압축 → 자동 정지.

**G2 통과 조건:**
- `completed_steps = 2,000`, NaN 0
- Ep2 평균 손실 < Ep1 평균 손실
- `dev_metrics.json` 생성, exit 0
- 대시보드 `Stopped`

**중단되었을 때:** 같은 코드와 output으로 `NEW_SESSION=1 AUTO_STOP=1 DEV_ONLY=1 nohup …`을 실행한다. 잃는 양은 학습 중이면 최대 45분(체크포인트 간격), DEV 채점 중이면 최대 shard 하나(약 44분)다. 끝난 shard는 SHA를 확인하고 건너뛴다(`src/reviewmatch/cross_encoder.py:348-357`).

### S3 회수·관문 (로컬 CPU)

1. **회수:** compact tar를 원격 `.sha256`과 대조해 회수한다 → `runs/aws_p3b_deberta_20261202_retrieved/`. `weights_only.pt`와 `dev/scores.npy`의 SHA를 기록한다.
2. **G3 (오류 탐지용, 채택 기준 아님):** P3-B 단독 DEV hits@10이 **2,500 이상**이어야 한다(참고: P3-A 2,786, BERT-large 2,620). 미만이면 입력 정렬과 sep/pad 설정을 점검한다.
3. **관문 실행:** R1–R3을 K = 40/60/80/100 각각 실행한다.
   ```bash
   PYTHONPATH=src .venv-rerank/bin/python operations/eval_p3_gate.py \
     --ce-dev p3a=runs/aws_p3a_roberta_20261201_retrieved/final_project/runs/aws_p3a_roberta_20261201/results/p3a_roberta_large_q256/dev/scores.npy \
     --ce-dev p3b=runs/aws_p3b_deberta_20261202_retrieved/<…>/dev/scores.npy \
     --baseline-ce p3a --mask-top-k 60 --output runs/eval_p3b_gate_k60_20261203
   ```
   이 결과로 배포 변형과 K를 정한다.
4. **C1 (Claude 독립 재계산):** 정렬, 단독 hits, 간단한 z-융합의 leave-one-fold-out 가중치, DEV-bank CSLS 결과가 관문 결과와 같은 방향인지 확인한다.
5. **미채택이면:** 기록만 하고 S4–S6을 건너뛴다. S4용 Kaggle 할당을 쓰지 않고 §9로 넘어간다.
6. **통과하면 S4 준비 (S3-6):** Kaggle fp16 probe를 돌린다. P3-B 가중치로 DEV 512쌍 이상을 채점해 NaN/inf 0, corr ≥ 0.998, max_abs ≤ 0.25를 본다. T4×2 속도도 함께 재서 K별 Kaggle 시간과 세션 수를 확정한다(DeBERTa의 T4 속도는 아직 재지 않았다. RoBERTa는 L4의 1.04배였다). 업로드 포함 약 30분 추정, AWS 0원이다. probe가 통과하면 S4를 Kaggle로 진행한다. 실패하면 S4를 멈추고 보고한다(D4 참조).

### S4 test top-K 채점 (승인 B, Kaggle T4×2 확정)

1. **준비:**
   - S2 산출물에서 가중치 `weights_only.pt`(약 870 MB, bf16)를 로컬로 회수해 SHA를 확인한다.
   - S0-4로 K에 맞는 재정렬 후보를, S0-5(`operations/launch_p3b_test_topk.py`)로 Kaggle용 세션 묶음(2 GPU 분할)을 만든다.
   - 가중치와 묶음은 private 데이터셋으로만 올린다.
2. **실행 (Kaggle T4×2):**
   - S0-5 launcher로 private 커널을 push한다.
   - 세션 한도는 12h다. S3-6에서 잰 속도로 계산한 시간이 11h를 넘으면 열 구간을 나눠 세션 여러 개로 돌린다.
   - 이번 주 Kaggle 잔여(A2 뒤 약 16.8h, S3-6 probe 포함)를 넘는 부분은 12-05 09:00 리셋 뒤에 돌린다.
   - 진행 중에는 `kernels status`로 상태를 보고, 끝나면 출력을 회수해 G6을 판정한다.

   **AWS 대체 경로** (S3-6 probe가 실패하고 사용자가 AWS 전환을 정했을 때만): AWS를 Start한 뒤 아래를 실행한다.
   ```bash
   nohup bash -c 'runtime/bin/python <묶음 폴더>/kaggle_p3a_test_session.py --input-root <묶음 폴더> --work <출력 폴더> --unpacked /home/ec2-user/SageMaker/p3b_unpacked; \
     aws sagemaker stop-notebook-instance --notebook-instance-name ku-bda-85 --region us-east-1' > operations/s4_launch.log 2>&1 < /dev/null &
   ```
   모니터 셀은 S2와 같고, pgrep 대상만 `'[k]aggle_p3a_test_session'`으로 바꾼다.
3. **probe:** 앞 4 DEV query × 8열에서 NaN/inf 0, corr ≥ 0.998, max_abs ≤ 0.25. 수치 기준은 P3-A와 같고 NaN 검사만 더했다(S0-5). Kaggle에서는 T4 fp16과 AWS bf16의 비교이며, S3-6에서 미리 확인한 값과 비슷해야 한다.
4. **G6:**
   - shape (19,858, K), NaN 0
   - 열 맵으로 150열을 복원한다(top-K 밖은 NaN).
   - 점수 분포가 DEV의 같은 top-K 구간과 비슷해야 한다.
5. **예상 시간 (L4 실측 기준. Kaggle T4×2는 S3-6에서 잰 속도로 다시 계산한다):**

   | K | 40 | 60 | 80 | 100 |
   |---|---|---|---|---|
   | 시간 | 7.5h | 11.3h | 15.1h | 18.8h |

   K ≥ 100이면 Kaggle 세션 여러 개와 12-05 리셋 뒤 할당까지 쓴다(§8).

### S5 최종 후보 (로컬 CPU)

1. `operations/build_p3_final_submission.py`로 R4를 판정하고 CSV를 검증한다.
2. **C2 (Claude 독립 재계산):** 저장된 점수에서 top-10을 다시 만들어 19,858행이 일치하는지 확인한다. 허브 통계도 비교한다.

### S6 제출·기록 (승인 C)

1. 제출한 뒤 R5를 적용한다.
2. `submissions/README.md` 맨 위, `experiments/results_log.md`, P3 기록에 ref·시각·SHA·Public을 남긴다.

### S7 P3-C A2: 추가 50칸 채점과 융합 관문 (Kaggle, 승인 D6). 담당 Antigravity, 검토 Claude

A1은 185건으로 통과했다(§1, Claude 재계산 일치). P3-B(AWS)와 장비가 겹치지 않아 병행한다.

1. **test 추가 50칸 추출:** 로컬 MPS로 약 8.5분(P3 기록 §4.1). DEV와 같은 규칙(각 질의의 150개 제외, 중복 없음)으로 만들고 SHA를 기록한다.
2. **사전 등록 (채점 전):** R6과 A2 융합 설계를 P3 기록에 남긴다.
   - 추가 후보의 M3 특징 처리. 기존 `src/reviewmatch/ce_fusion.py`의 `union_features` 규칙을 기본안으로 검토한다.
   - P3-C 코사인을 특징으로 쓸지
   - 후보 200개에서의 CSLS 처리
3. **Kaggle 채점:** P3-A 가중치(SHA `9034ff10…`)로 DEV 200,000쌍 + test 992,900쌍을 채점한다.
   - T4×2 실측 93.9 pairs/s 기준 순수 3.5h, 준비 포함 약 3.7h(v5.2)
   - probe는 P3-A 때와 같다(corr ≥ 0.998, max_abs ≤ 0.25).
4. **관문:** R1(2단: pre-CSLS 2,925 / DEV-only nested 2,957 대비)과 R4(primary nested 2,976 대비)를 모두 통과해야 한다.
5. **C3 (Claude 독립 재계산):** 추가 후보 정렬, 회수 수, 융합 결과의 방향을 확인한다.
6. **통과하면** R7로 P3-B와의 결합을 판정한다. 최종이 바뀌면 S5와 같은 점검을 거쳐 제출 승인(승인 C)을 받는다.

### S8 마감 정리

- AWS `Stopped`와 대시보드 %를 기록한다.
- 산출물 SHA 목록을 만든다.
- 보고서용 메모를 남긴다:
  - deterministic을 꺼서 비트 단위 재현성이 없다. 대신 가중치와 점수 파일을 보존했다.
  - 사전 등록 규칙 R1–R6과 수정 시각

## 6. 일정 (KST. D1·D3 승인 시각을 T라 한다. 괄호 안 시각은 T = 12-02 17:00일 때의 예시이고, T가 늦어지면 그 뒤 행도 함께 밀린다)

| 시점 | 작업 | 장비 |
|---|---|---|
| 12-02 15:57 | S0-1~3, S0-7, S0-8, S7-1~2 완료 (Antigravity) | 로컬 |
| 12-02 15:59–약 19:40 | S7-3 A2 채점 (진행 중) | Kaggle |
| T ~ T+0.5h (17:00–17:30) | S1 | AWS |
| T+0.5h (17:30) | S2 시작. 같은 밤 S0-4~6을 로컬에서 진행 | AWS / 로컬 |
| 12-02 밤~12-03 오전 | S7-4~5 (A2 관문, C3) | 로컬 |
| T+10.8–13.3h (12-03 03:45–06:15) | 학습 종료 | AWS |
| T+16.5–18.9h (12-03 09:30–11:55) | DEV 종료, 자동 정지 | AWS |
| 12-03 오후 | S3 (관문, K 결정, C1), Kaggle fp16 probe(S3-6), **D5 결정** | 로컬 / Kaggle |
| 12-03 약 16:00 | S4 시작 (승인 B, 가중치 회수·업로드 포함) | Kaggle |
| 12-04 새벽~오전 (K=40 기준, T4 속도에 따라 달라짐) | test 종료, 출력 회수 | Kaggle |
| 12-04 오전 | S5, R7 결합 판정, S6 | 로컬 |
| 12-05 09:00 | Kaggle 주간 할당 리셋. D5에서 Kaggle에 배정한 작업을 이때부터 돌릴 수 있다 | — |
| 12-09 18:00 | 새 GPU 작업 시작 마감 | — |
| 12-10~12 | freeze (백업, 재현 스크립트) | — |

A2(S7)는 Kaggle에서 P3-B와 병행한다. 장비가 겹치지 않는다.

## 7. 자원 예산 (Claude 재계산)

| 구간 | AWS 시간 | 누적, 가이드 단가 1,880원/h | 누적, 관측 단가 약 1,750원/h |
|---|---:|---:|---:|
| 현재 | 0 | 17.8% | 17.8% |
| S1 + S2 + S4 (K=40) | 24.6–26.9h | 64.0–68.3% | 60.8–64.8% |
| S1 + S2 + S4 (K=60) | 28.4–30.6h | 71.1–75.4% | 67.4–71.4% |
| S1 + S2 + S4 (K=100) | 35.9–38.2h | 85.3–89.6% | 80.6–84.6% |

- **계산 근거:**
  - 학습 256,000쌍 ÷ 5.66–6.92 pairs/s = 10.3–12.6h
  - DEV 600,000쌍 ÷ 29.3 pairs/s = 5.7h
  - test 19,858 × K쌍 ÷ 29.3 pairs/s
  - 시작·설정 오버헤드는 회당 0.3h로 잡았다.
- **K ≤ 60이면** 95%까지 **10.4–19.5h**가 남는다(§9). K = 100이면 2.9–8.2h만 남으므로 test를 Kaggle과 분할한다.
- **D4·D5 판단용 (Claude 재계산):**
  - **18:05 갱신 (실측 반영):** 대시보드 단가가 **2,124원/h**(가정 1,750–1,880보다 13–21% 높음), 학습 속도 5.8쌍/s다. S2가 끝나면 누적 약 57%이고 95%까지 **약 17.7–18.0h**만 남는다.
    - D4를 Kaggle로 확정했으므로 S2 뒤 약 17.7h가 그대로 D5 용도로 남는다. 참고로 S4를 AWS에서 했다면 K=40은 약 10h, K=60은 약 6h가 남았을 것이다.
    - DeBERTa 20k 재학습은 학습만 약 15.6h(5.8쌍/s)라, 16k·20k test를 모두 Kaggle로 보낼 때만 들어간다(여유 약 2h).
    - RoBERTa-large 20k(학습 약 3.9h)는 어느 경우든 들어간다.
  - (아래는 처음 가정 1,750–1,880원/h, 5.66–6.92쌍/s로 계산한 값) S1+S2만 끝난 시점에 95%까지 남는 시간: **22.0–27.3h**(97%까지는 약 1.1h 더)
  - DeBERTa 20k 재학습(320,000쌍, 12.8–15.7h) + test top-K: K=40이면 21.0–23.8h, K=60이면 24.7–27.6h(준비 0.6h 포함). 16k test를 Kaggle로 보내도 AWS에 다 들어가는 것은 유리한 경우뿐이다. 안전하게 넣으려면 20k test도 Kaggle(fp16)로 보내야 하고, 그러면 AWS는 13.1–16.0h다.
  - RoBERTa-large 20k 재학습(3.6h) + full-150 test(AWS 9.1h)는 약 13.4h다. test를 Kaggle로 보내면 AWS는 약 3.9h다.
  - 결론 (18:24 사용자 결정): D4는 Kaggle이다. 남는 AWS 약 17.7h는 D5에서 학습(RoBERTa 20k 약 3.9h, DeBERTa 20k 약 15.6h 중 선택)에 쓴다. 95% 가산점 조건을 채우려면 실제로 써야 한다. 위 표의 'S1 + S2 + S4' 행은 AWS 대체 경로일 때의 값이다.
- **Kaggle:** P3-B 0h(기본), A2 약 3.7h. 이번 주 잔여는 약 16.8h가 된다.
- **비용 관리:** 대시보드가 늦게 반영되므로 실행 시간 × 단가로 직접 추적한다. 대시보드가 93% 이상이면 새 GPU 작업을 시작하지 않는다(97%에서 자동 정지).

## 8. 실패 대응표

| 상황 | 대응 |
|---|---|
| update 100 속도 < 5.0 pairs/s | 중단. receipt의 deterministic 값과 gc·micro 설정을 확인한 뒤 보고 |
| OOM | 코드가 micro를 4→2→1로 자동 축소한다. micro=1에서도 OOM이면 정지하고 보고(gc 켬 피크가 11 GiB라 가능성은 낮음) |
| NaN 손실 | 정지하고 보고 (bf16, scaler 없음) |
| 인스턴스·세션 중단 | 같은 코드와 output으로 `NEW_SESSION=1` 재개. AWS 쪽 binding 대상 폴더를 바꾸지 않았는지 먼저 확인 |
| 실행 터미널이 닫힘, Jupyter가 터미널을 정리함 | `nohup`으로 띄웠으면 영향이 없다. 아니면 위와 같이 재개한다(최대 45분 손실) |
| 학습이 14.8h 넘게 걸림 (속도 < 4.8) | 세션 상한에 걸려 exit 75 → 자동 정지 → 다시 켠 뒤 `NEW_SESSION=1` |
| P3-B 관문 실패 | 미채택으로 기록하고 S4–S6을 건너뜀. 0.76664 후보 유지 |
| A2 관문 실패 | 미채택으로 기록하고 P3-C를 종료한다. P3-B 경로에는 영향이 없다 |
| K = 100 | Kaggle 세션 2개 이상으로 나눠 채점하고, 이번 주 할당을 넘는 부분은 12-05 리셋 뒤에 돌린다 |
| K = 150 (28.2h, L4 기준) | Kaggle 세션 3개 이상과 12-05 리셋 뒤 할당이 필요하다. D5의 AWS 학습과 Kaggle 일정이 겹치는지 보고, 사용자에게 보고한다 |
| Kaggle fp16 경로 | probe를 키운다: DEV 64 query × 8열 이상(512쌍 이상), NaN/inf 0, corr ≥ 0.998, max_abs ≤ 0.25. 실패하면 AWS만 쓰거나 P3-B를 보류 |
| Kaggle DeBERTa 속도 | 측정한 적 없다(RoBERTa는 T4×2가 L4의 1.04배). 첫 진행률로 ETA를 다시 계산하고, 12h를 넘으면 2세션으로 나눔 |
| 12-09 18:00 이후 | 새 GPU 작업을 시작하지 않고, 진행 중인 것만 마무리 |

## 9. P3 이후 인계 (범위 밖, D5)

- **남는 자원:**
  - AWS 10.4–19.5h (단가와 K에 따라)
  - Kaggle: 이번 주 약 16.8h (A2 후), 12-05부터 +30h
- **후보 (v5.2 Phase B·D):**
  - 제3 백본: ELECTRA-large 등. 모델카드 적격성 확인이 먼저다.
  - 20k 재학습: DEV 점수가 없다. 그래서 스택이 학습한 16k CE 특징과 20k CE 특징의 분포가 어긋나는지 점검할 절차를 먼저 등록해야 한다(`docs/plan/04_experiments.md`, `docs/plan/08_decisions_and_handoff.md`의 원래 계획). 비용은 §7의 D4·D5 판단용 계산을 따른다. DeBERTa 20k는 test를 Kaggle로 보낼 때만 AWS에 안전하게 들어간다.
  - API 증강판: 0/1,000 보류 중
  - (신규) P3-B로 추가 50칸 채점: A2와 P3-B가 모두 채택됐을 때만 의미가 있다. DEV 1.9h + test 9.4h, 준비 포함 약 11.9h다. K=60이고 가이드 단가 최악이면 누적 97.7%로 자동 정지 한도(97%)를 넘으므로 대시보드 잔여를 보고 정한다.
- **별도 결정:** 최종 후보 위에 S 가산점을 다시 적용할지는 사용자가 정한다.

## 10. 근거

**내부**
- P3 기록 §2–5, v5.2 §1–3
- P3-B config의 `evaluation`·`candidates` 문구
- 코드:
  - `src/reviewmatch/ce_queue.py`: binding, deadline, 종료코드 75
  - `src/reviewmatch/artifacts.py`: `source_fingerprint`, `seed_everything`
  - `src/reviewmatch/cross_encoder.py`: OOM 시 micro 축소, `checkpoint_seconds`
  - `src/reviewmatch/neural.py`: `checkpoint_write`
  - `scripts/run_aws_p3_ce.sh`: 유휴 자동 중지 주석, `AUTO_STOP`
  - `operations/eval_p3_gate.py`, `operations/kaggle_p3a_test_session.py`
- `../AWS_과제작업_안내.md`: 60분 유휴 자동 중지, 중지 중 디스크 비용
- Claude 재계산(scratchpad, 집계만): top-K 커버리지, 시간·예산, P3-C 추가 후보 회수 수

**외부** (12-02 재검색. 검색 요약 기준이고 원문 표는 직접 읽지 않음)
- [PyTorch `use_deterministic_algorithms`](https://pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms): grad가 필요한 CUDA 텐서의 `torch.gather`가 목록에 있고, 결정적 연산은 대체로 느리다고 적혀 있다. 배율은 문서에 없고 우리 실측(1.5–1.6 → 5.7–6.9 pairs/s)이다.
- HF DeBERTa-v2 문서와 구현 사본: SDPA 경로를 확인하지 못했다(이전 검색).
- FlashDeBERTa: [PyPI](https://pypi.org/project/flashDeBERTa/) README는 역전파 커널을 향후 과제로 적고, 추론은 512토큰부터 50% 이상 빨라진다고 한다. [ModernELECTRA 논문](https://arxiv.org/pdf/2611.31495) 7절은 역전파 커널과 L4 실측(DeBERTa-v3-base, bf16, batch 4: 512토큰 1.6배, 2048토큰 9.8배, 메모리 54%/75% 절감)을 보고한다. 두 출처가 엇갈린다.
- Kaggle 할당량(공식 문서 아님, 계정 화면이 기준): 주 약 30h(동적이라 30–41h 보고도 있음), 세션 12h(일부 자료는 GPU 9h라 하나 P3-A test가 9h14m 돌았다), 토요일 00:00 UTC 리셋, 대화형 세션은 유휴여도 차감. 예: [ND 강의 안내](https://www3.nd.edu/~dchiang/teaching/nlp/2023/kaggle.html), [Kaggle 피드백 글](https://kaggle.com/product-feedback/159602)
- SageMaker 자동 중지: [Studio 유휴 종료 문서](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-updated-idle-shutdown.md)는 터미널 세션을 유휴 판정에 넣는다. 노트북 인스턴스용 autostop 스크립트([예시 해설](https://leehanchung.github.io/blogs/2021/06/14/sagemaker-auto-terminate))가 터미널을 보는지는 확인하지 못했다. 그래서 과목 안내의 "실행 중인 셀" 조건을 기준으로 삼는다.
- [BIT.UA at BioASQ 14B](https://arxiv.org/pdf/2609.04999): 구조가 다른 재정렬기를 결합할 때 RRF가 가중합보다 나았다고 보고한다(점수 분포 차이에 강함).
- DeBERTa fp16 NaN 사례: 주로 학습 쪽 보고(이전 검색, URL 미보존)
