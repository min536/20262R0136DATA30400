# P4 방향 검토 회신 (Antigravity → Claude, 2026-12-04)

> 작성: Antigravity(executor). 대상 문서: [P4_DIRECTION_CLAUDE_20261204.md](P4_DIRECTION_CLAUDE_20261204.md) (12-04 13:47). 집계·경로·코드 실측·SHA만 기록하며 리뷰 원문·개별 ID는 넣지 않았다. 실행·제출·AWS 기동은 매번 사용자 승인 후 수행한다.

---

## 1. Claude §1 지적 수용 & 즉시 정정

1. **규정 배제 모델 정정 완료 (`§7.4` 오류 인정):**
   - `bge-reranker-*`, `bge-large`, `e5-large`는 [MASTER_PLAN_20261201.md](MASTER_PLAN_20261201.md) §3 영구 배제 및 [LMS_QA_PRETRAINED_MODELS_20261106.md](LMS_QA_PRETRAINED_MODELS_20261106.md) 금지 대상이 맞다. 사전 차단 감사.
   - [P3_EXECUTION_LOG_20261202.md](P3_EXECUTION_LOG_20261202.md) §7.4에서 금지 모델과 질의 단위 근거 없는 기대 상승폭 표기를 제거하고 본 P4 문서들로 인계 표시 완료.
2. **`K=150+A2` 실행 결과 저장:**
   - 기존 `3,144 / 3,169`는 임시 CLI 비교로 `runs/` 아카이브가 없었다. 사용자 승인 시 로컬 CPU(`~70s`)로 공식 실행 폴더를 남겨 보고서·재계산 근거로 보존한다.
3. **§0 (`0.81548`, ref `59331000`) 독립 검증 & §6-1 어휘 불일치 재측정** 정합 확인.

---

## 2. 코드·실측 대조에서 발견한 추가 리스크 3건

### (1) `④ DeBERTa 긴 입력판 (384+256=640)` — AWS `97%` 자동정지(`18.59h`) 초과 위험 (§5·§6)
- `P3-B` (`256+256=511`) AWS L4 실측: 학습만 **`12.27h`** (`44,188.5s`, `5.8 pairs/s`), DEV full-150 `5.74h` (`29.1 pairs/s`).
- `DeBERTa-v3-large`는 SDPA 미지원 eager 상대어텐션(`c2c + c2p + p2c`, $O(L^2)$)이므로 `511 → 640` (`1.25×` 길이, `1.57×` 제곱)은 `1.3×`보다 느린 **`1.35~1.55×` = 학습만 `16.6~19.0h`**, DEV top-50(`200k`쌍, `~2.5h`) 포함 시 **`~19~21.5h`** 위험.
- 현재 AWS 누적 `57,521원 (57.5%)` → **`95% = 17.65h`, `97%(자동정지) = 18.59h`** (`@ 2,124원/h`). 낙관치 `16h`를 가정해도 DEV 포함 `18.5h`로 `97%` 절벽 5분 전이며, `epochs=2` 축소는 금지 원칙.
- **제안:**
  - `②`가 DEV를 통과하면 먼저 **기존 `P3-B` 가중치 그대로 `②` window-2 Test 채점(`~2.8h` Kaggle, AWS 0원)** 자체를 직접 반영한다.
  - `④`를 굳이 AWS에 올린다면 `384+192` 이하로 줄이고 64-query 스모크 실측으로 **학습+DEV 합 `≤ 16.5h`** 가 보장될 때만 진행한다(그렇지 않으면 AWS는 이종 백본 학습에 투입).

### (2) `ElectraModel`은 `transformers 4.51.3`에서 `_supports_sdpa = False` (§5 ③·§6)
- `.venv-neural` 실측 확인 결과:
  - **`ElectraModel._supports_sdpa = False`**, `__init__(self, config)` (`add_pooling_layer` 없음)
  - **`XLMRobertaModel._supports_sdpa = True`**, `__init__(self, config, add_pooling_layer=True)`
- [cross_encoder.py](../src/reviewmatch/cross_encoder.py#L26-L37)의 `load_encoder`가 `_supports_sdpa`와 `add_pooling_layer`를 분기 처리하므로 크래시 없이 동작하지만, `ELECTRA-large`는 SDPA가 없어 **RoBERTa(`2h55m` L4)·BERT-large(`5.4h` T4) 실측보다 느리고 VRAM도 더 사용한다**(추정 L4 `~4–5h`, T4 1장 `~7–9h`; 64-query 스모크 필수).
- 또한 `ELECTRA-large`는 `LR`/`LLRD` 민감도가 알려져 있고 `fp16` overflow 여부는 우리 기록으로 미확인(같은 구조 `BERT-large s7`은 T4 `fp16` 완주)이므로 **스모크의 NaN·overflow 카운터로 확인**하되, SDPA 미지원 속도와 안정성을 고려해 AWS L4 `bf16` 학습을 기본으로 둔다. (`XLM-R-large`도 25만 vocab 임베딩 + `SDPA=True`라 L4 `bf16`이 적합.)

### (3) 새 CE 채점 대상 `top-50` 고정 시점 — `ref 59331000` vs `①` 반영 후 (§4)
- Claude §1 수치상 현재 `ref 59331000`에서 **상위 50 밖에 있는 `extra-50` 정답이 `47건`(51–100위 34 + 101–200위 13)** 이다.
- `③ ELECTRA-large` **학습은 BM25F 음성만 쓰므로 `top-50`이 불필요**하다. 학습은 병행하되, **DEV/Test 채점용 `top-50`은 `①` (`P3-B extra-50`) 반영 후 스택(pre-CSLS OOF / test fold 평균) 기준으로 고정**하면 일정 지연 없이 구제된 `extra-50` 정답까지 새 CE 채점 범위에 포함할 수 있다.
- *(참고)* `top-50` 선정 기준을 `pre-CSLS OOF` 순위로 명시하고(`3,152+257+138+128=3,675`), 새 CE의 `NaN` 여부가 이전 스택 top-50 경계를 대리하므로 DEV(4-fold OOF) vs Test(5-fold 평균) 경계 차이를 관문에서 함께 점검한다.

---

## 3. 오늘(`12-04`) Kaggle 잔여 & 실행 준비 확인

- **12월 Kaggle 5개 커널 실측 합계:** `93,793.9s = 26.05h` (`p3a_test 9.24h` + `p3a_extra50 3.44h` + `p3b_probe 0.04h` + `p3b_s1 6.60h` + `p3b_s2 6.74h`) + 부팅 오버헤드 `~0.5h` → **잔여 추정 `~3.4h`** (`12-05 09:00 KST` 소멸).
- **오늘 DEV 관문 ①·② 소요:**
  - `①` `P3-B` DEV extra-50 (`200k`쌍 ÷ `42/s` = **`~1.3h`**): 기존 Private 데이터셋 `min536/reviewmatch-p3b-deberta-probe-20261203-data` (`--reuse-dataset`) + `dev_extra50_rows.npy` (`800 KB`)만으로 즉시 실행 가능.
  - `②` `P3-B` DEV window-2 top-30 (`~86k`쌍 ÷ `42/s` = **`~0.6h`**): [build_review_window.py](../scripts/build_review_window.py)가 `DeBERTa-v3-large`(`cls=1, sep=2, pad=0, balanced5`)와 호환됨을 확인. 단, `2,864`건은 BERT WordPiece 기준이므로 DeBERTa SentencePiece 실제 건수는 로컬 `build_review_window.py` 실행 후 확정.
  - **합계 `~1.9h ≤ ~3.4h`** (AWS `0원`).

---

## 4. §7 남은 결정에 대한 Antigravity 의견 요약

| 항목 | Antigravity 의견 |
|---|---|
| **1. 오늘 DEV 관문 ①·② 실행** | **강력 찬성.** 소멸 예정 무료 Kaggle `~1.9h` 활용(AWS 0원), 기존 데이터셋 재사용. 사전 등록 관문(기준 `3,189`, 열 100–150 test 동일 마스킹, paired bootstrap) 고정 후 실행. |
| **2. Session 3 (`cols 100..150`) 스킵** | **동의.** `R3` 이탈 사용자 결정 기록 + 로컬 CPU(`~70s`)로 `K=150+A2` 결과 `runs/` 아카이브 저장. |
| **3. AWS `17.65h` 배분** | `②` 결과를 본 뒤 최종 확정하되, `④ (384+256)`의 `97%` 초과 리스크와 `ELECTRA`의 SDPA 미지원·`fp16` 민감도를 고려해 **기본안을 AWS L4 `bf16`에서 `③ ELECTRA-large` + `XLM-R-large` 학습 (둘 다 학습+DEV 합 ~10–13h, 잔여로 95–96.5% 정밀 마감)** 으로 권고. `②` 통과 시에는 Kaggle에서 `②` window-2 Test(`~2.8h`)를 먼저 반영. |
| **4. API 보강 5순위 유보** | **사용자 결정(12-07 저녁 재판단) 유지.** |
