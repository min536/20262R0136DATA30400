# DATA304 기말 프로젝트 마스터 실행 계획 (Plan v5.1 · 2026-12-01 정공법 본선 확정)

> **AI 사용 금지.** 리더보드 점수로 숨은 test 정답이나 그 분포를 알아내는 제출을 금지한다. 해당 실험의 기록과 파생 내용은 AI가 열람·인용하거나 계산·판단에 사용할 수 없다.

> 비API 실험의 CPU 검증, GPU 학습과 DEV 비교 계획을 정리했다.
> - **사용자 확정 전제 (12-01):** ① **LLM API 호출 0/1,000회 보류 유지**(상위 AI 모델 출시 후 전략 결정), ② **보고서는 마감 직전(12-17~18) 집중 작성**, ③ **비API 성능 극대화 집중**, ④ **외부 전송·제출·AWS 실행·대형 모델 다운로드·git push는 단계별 승인 후 진행**.
> AWS L4에서 이종 cross-encoder와 bi-encoder를 평가하고 CSLS를 적용한다.
> - **일정 기준:** 파이프라인 하드 프리즈 **12-10 ~ 12-12** → 기말고사 **12-16(수)** → 최종 마감 **12-19 23:59 KST**(AWS 종료 포함).
> - **프라이버시·규정:** 본 문서는 집계 수치·구조·경로·해시만 기록하며 리뷰 원문·개별 ID는 일절 포함하지 않는다.

---

## 1. 기준선과 CPU 검증

### 1.1 기존 제출 기록

| 구분 | 구성 | DEV R@10 (4,000) | Kaggle Public | 순위 / 비고 |
|---|---|---:|---:|---|
| 기준선 | `M3 + CSLS (k=3, λ=0.35, median)` | **2,879 (71.975%, nested)** | **0.75073** | 19위 (ref `59093352`). DEV 검증 결과 ([P1](HUBNESS_RERANK_20261129.md)) |
| 이전 후보 | `M3` (`U50 + BERT-large seed 7`) | 2,853 (71.325%) | 0.74005 | 21위 (ref `59084926`, [기록](BERT_LARGE_SEED7_20261125.md)) |

### 1.2 실험 설계 근거

1. **저장 점수 재조합·어휘 대조·시각·카탈로그 분류기 한계 확인 (`FP-10` · 12-01 CPU 실측):**
   - `M3+CSLS` 오답 1,121건 중 **후보 내 11–150위 정답 769건**(11–20위 321건) vs 후보 밖 352건(BM25F 200위 추가 여지 +29건). 저장된 점수 기반 stack 4변형은 nested `2,895`(`[−2, +33]`)로 미통과([FP-10](STACK_CEILING_20261201.md)).
   - 추가 CPU 실측 결과: **완전 일치 리뷰 0건**, **리뷰 작성 시각 무효**(같은 상품 38일 vs 다른 후보 1.7일), **TF-IDF 리뷰 직접 대조(`R0`) 모든 가중치에서 DEV 하락(2,887→2,866↓)**, **카탈로그 분류기**는 DEV 착시(+32) 제외 시 순이득 +5뿐.
   - → **가벼운 CPU 휴리스틱은 모두 소진**되었고, 본선 순위 모델(이종 대형 CE + Bi-Encoder)을 올리는 것이 유일한 큰 도약 경로다.
3. **AWS L4(`bf16`, 24GB) 주력 전환 시 성능과 +2% Extra Credit 동시 확보:**
   - 과목 공지(`421962 AWS Usage Guide`)상 **AWS 크레딧 ≥95% 사용 시 기말 프로젝트 +2% 가산점**이 부여된다(LB 50% 환산 시 +4%p 상당). 기록된 L4 사용은 약 1시간(`356s` core + `3,222s` CE)에 불과해, L4를 주력(`95–97%` 목표, 100% 직전 즉시 정지)으로 쓰면서 Kaggle T4×2(~50–60h)를 예비 병렬 전력으로 둔다.
4. **현재 입력 절단·필드 소실 및 비-BERT 코드 크래시 지점 9곳 사전 확인:**
   - 카탈로그 중앙값 **269토큰**(p90=519), 리뷰 5개 평균 **~461토큰**(70.9%가 250토큰 상한 도달), [text.py](../src/reviewmatch/text.py#L30-L41) `combine_metadata`가 `\n`만 넣어 WordPiece에서 필드 경계가 소실된다.
   - [cross_encoder.py](../src/reviewmatch/cross_encoder.py), [ce_queue.py](../src/reviewmatch/ce_queue.py), [token_cache.py](../src/reviewmatch/token_cache.py), [neural.py](../src/reviewmatch/neural.py), [artifacts.py](../src/reviewmatch/artifacts.py)의 **비-BERT 호환 이슈 9건**(DeBERTa `add_pooling_layer`/`sdpa` 미지원·`pytorch_model.bin`, RoBERTa `pad_id=1`/`type_vocab_size=1`/이중 `</s>` 등)을 Phase 0에서 전부 패치·단위테스트한다.

---

## 2. 마스터 아키텍처 및 실행 순서 (Plan v5.1 — 정공법 본선)

```mermaid
flowchart TD
    G0["Phase 0 (CPU, 완료 진행 중): 비BERT 패치 9건 및 단위테스트 + AWS/Kaggle 잔량 확인 + private 토큰 캐시"] --> P3C["Track P3-C (AWS L4 bf16, ~45m): 12층 Bi-Encoder (BM25F 음성, mb 128+) → 기존 150 내 dense 특징 검증"]
    G0 --> P3A["Track P3-A 선행 (AWS L4 bf16, ~4h): RoBERTa-large 메타데이터 CE (512tok, 이중 SEP, 2ep, LLRD) + DEV 전체 150"]
    P3A -->|"DEV 2단 통과 (M3 및 M3+CSLS)"| TESTA["Phase 2a (AWS L4 bf16, ~6h): RoBERTa-large Test 전체 150 채점 (동일 bf16 정밀도)"]
    TESTA --> P3B["Track P3-B 후행 (AWS L4 bf16, ~8.5h): DeBERTa-v3-large 메타데이터 CE (512tok, grad_ckpt, 2ep, LLRD) + DEV 전체 150"]
    P3B -->|"DEV 2단 통과"| TESTB["Phase 2b (AWS L4 bf16, ~5.5-13h): DeBERTa-v3-large Test (DEV 검증 후 M3+CSLS top-60 또는 전체 150)"]
    G0 -.->|"AWS 잔여 24h 미만 또는 추가 seed/20k 필요 시"| KAG["예비 병렬 (Kaggle T4x2 fp16): RoBERTa-large 동일 fp16 완주 또는 선택 트랙"]
    P3C --> P4["Phase 3 (CPU): 저차원 앙상블 2종 (14특징 vs z-score 11특징) + P4 CSLS nested 1회 재적합"]
    TESTA --> P4
    TESTB --> P4
    KAG -.-> P4
    P4 --> FREEZE["Phase 4 (12-10 ~ 12-12 하드 프리즈): 순수 M_new+CSLS 최종·대체 확정 · weights-only Drive 백업 · replay_final.sh 검증"]
```

---

## 3. 모델 적격성 확정표 (원문·revision 직접 검증 완료 · Honor Code 100% 청정)

교수님 11-06·11-13(`e5-base-v2` 금지) 기준 — **사전학습 코퍼스·목적이 공식 문서에 공개돼 있고 Amazon QA/리뷰 다운스트림이 없는 순정 일반 LM만 허용**([LMS_QA_PRETRAINED_MODELS_20261106.md](LMS_QA_PRETRAINED_MODELS_20261106.md)).

| 모델 & 고정 Revision SHA | 최종 상태 | 공식 문서 원문 근거 | 파일 형식 / 특이사항 |
|---|---|---|---|
| `FacebookAI/roberta-large`<br>`722cf37b1afa9454edce342e7895e588b6ff1d59` | **채택 (1순위 · 선행)** | HF `README.md` (`Training data` 절)에 5개 코퍼스(BookCorpus, English Wikipedia, CC-News, OpenWebText, Stories; 160GB) · **MLM 전용** 명시. **교수님 11-06 답변에 RoBERTa 직접 언급** | `model.safetensors`, `vocab.json`+`merges.txt`, `pad=1`, `type_vocab_size=1`, `max_pos=514` (유효 512), SDPA 네이티브 고속 |
| `FacebookAI/roberta-base`<br>`e2da8e2f811d1448a5b465c236feacd80ffbac7b` | **채택 (`P3-C` 후보)** | 동일 160GB 5개 코퍼스, MLM 전용 | `model.safetensors`, SDPA 고속 |
| `microsoft/deberta-v3-large`<br>`64a8c8eab3e352a784c658aef62be1662607476f` | **채택 (2순위 · AWS L4 `bf16` 전용)** | HF `README.md` (*"trained using the 160GB data as DeBERTa V2"*) + 원논문 `arXiv:2111.09543` **Appendix A.2 & Table 8 원문**: *"same data as RoBERTa and DeBERTa 1.5B, which is a combination of Wikipedia, Bookcorpus, CCNews, Stories and OpenWebText"* · **RTD 전용**, Amazon 다운스트림 0 | **`pytorch_model.bin`** (safetensors 없음), `spm.model`, `type_vocab_size=0`, `pooler` 없음, SDPA 미지원 → **`grad_ckpt` 필수**, `sentencepiece`+`protobuf` 필요 |
| `google/electra-large-discriminator` | **백업 (3순위)** | XLNet 33GB 코퍼스 일반 LM RTD | ClueWeb/CommonCrawl 포함 + LLRD 민감도로 후순위 |
| `BAAI/bge-*`, `ModernBERT`, `e5-v2`, `webis/monoelectra` | **영구 배제** | C-Pack에 Amazon QA/Reviews 포함 또는 사전학습 코퍼스·LLM 증류 계보 비공개 | `e5-base-v2` 11-13 금지 기준 적용 |
| `naver/splade-v3`, `colbertv2.0` | **보류 (사용 시 LMS 사전 문의 필수)** | MS MARCO 중심이나 teacher 증류 계보 확인 필요 | 현 비API 트랙에 불필요 |

---

## 4. 트랙별 상세 설계 및 적대적 비판 방어 장치

### 4.1 Phase 0: CPU 관문 & 비-BERT 코드 패치 9건 (GPU 0h)

1. **비-BERT 호환 코드 패치 9건 (기존 BERT/U50/M3 100% 하위 호환 유지):**
   - [text.py](../src/reviewmatch/text.py): ① 기존 `combine_metadata` 불변 유지 + 필드 경계 보존용 `combine_metadata_structured`(`Title: ... | Store: ... | Features: ... | Description: ...`) 추가.
   - [cross_encoder.py](../src/reviewmatch/cross_encoder.py): ② `pad_id` 일반화(RoBERTa `pad=1`), ③ `token_type_ids` 조건부 전달(`type_vocab_size > 1`일 때만), ④ **RoBERTa 이중 구분자 `<s> q </s></s> d </s>`** (`double_sep=True`, `256+256 → 512`), ⑤ `pooler` 부재 백본(DeBERTa-v3·RoBERTa)용 `Linear+Tanh` 헤드 + `gradient_checkpointing(use_reentrant=False)` + `LLRD`(`layer_decay`), ⑥ `load_encoder`로 `DebertaV2Model`의 `add_pooling_layer`·`attn_implementation="sdpa"` 미지원 크래시 방지.
   - [token_cache.py](../src/reviewmatch/token_cache.py): ⑦ `REVIEWED`·`tokenizer_files_for`·`model_files_for` 일반화(`vocab.json`/`merges.txt`, `spm.model`, `pytorch_model.bin` 지원) + `manifest["cache_identity"]`의 `provenance["revision"]` 해시 버그 수정.
   - [neural.py](../src/reviewmatch/neural.py) & [artifacts.py](../src/reviewmatch/artifacts.py): ⑧ `checkpoint_write(..., keep=1)`(SageMaker 50GB 디스크 풀 방지) + `save_weights_only`/`load_weights_only`(`bf16` ~710–870MB Drive 백업용), ⑨ `seed_everything(seed, warn_only=...)` 지원.
2. **단위 테스트 & 자원 확인:**
   - BERT / RoBERTa / DeBERTa-v2 tiny config로 전 경로 단위 테스트 100% 통과 + 기존 124개 테스트 회귀 없음 확인.
   - AWS 대시보드 잔여 크레딧 % · SageMaker `df -h` · Kaggle `kg quota` 확인 후, 사용자 승인받아 체크포인트 다운로드 및 private 토큰 캐시 생성([token_cache.py#L110](../src/reviewmatch/token_cache.py#L110) 비공개 원칙 준수).

### 4.2 `Track P3` (본선 핵심 엔진): `P3-C` Bi-Encoder → `P3-A` `RoBERTa-large` → `P3-B` `DeBERTa-v3-large`

- **동일 정밀도 완주 원칙:** 한 모델의 학습·DEV·Test는 반드시 동일 정밀도(`bf16`이면 AWS L4 완주, `fp16`이면 Kaggle T4×2 완주)를 유지해 `bf16`↔`fp16` 드리프트와 64쌍 재현 오차를 원천 차단한다.
- **`P3-C` 경량 12층 Bi-Encoder (AWS L4 `bf16`, ~45분):**
  - 기존 [biencoder_trial.py](../operations/biencoder_trial.py#L27-L75)의 3가지 병목(11-02 구형 18.2% BM25 1음성, `microbatch=32`, `embeddings` 동결)을 개선해 **Stage 1 BM25F top-99 음성 + `microbatch≥128` + 12층 해제**로 학습 → **기존 150후보 내 `dense_cosine` 특징 교체/추가만 검증**(후보 확장 0).
  - 1단계 순수 contrastive(~40분) 통과/유망 시에만 2단계로 `train` 16,000건 전용 500-카테고리 보조 손실(~30분; DEV 카테고리 미접촉) 추가 비교.
- **`P3-A` `RoBERTa-large` 메타데이터 CE (선행 · AWS L4 `bf16`, 학습+DEV ~3.5–4h / Test 전체 150 ~6h):**
  - SDPA 네이티브 고속 + 추가 패키지 0개 + 교수님 언급 계열 → 비-BERT 파이프라인 첫 실전 검증.
  - 설정: `512토큰(256+256, double_sep=True, 필드 태그, pad_id=1)`, BM25F top-99 음성 7개 × 2 epoch(256k쌍), `lr=1.5e-5`, `LLRD=0.90`, `dropout=0.1`, `warmup=10%`, `keep_checkpoints=1`.
  - DEV **전체 150(60만 쌍)** 채점 → 2단 사전 판정(`M3` 대비 **AND** CSLS 후 `M3+CSLS` 대비 paired bootstrap 하한 > 0) 통과 시 Test **전체 150(298만 쌍)** 동일 `bf16` 채점.
- **`P3-B` `DeBERTa-v3-large` 메타데이터 CE (후행 · AWS L4 `bf16`, 학습+DEV ~7–9h / Test ~5.5–13h):**
  - `sentencepiece`+`protobuf` 설치 + **5분 GPU smoke**(`pairs/s`·VRAM·`grad_ckpt`·`deterministic_warn_only` 확인) 통과 후 착수.
  - 704토큰/15음성/3ep(60h 파산)을 금지하고 **512토큰(256+256, 필드 태그), BM25F top-99 음성 7개 × 2 epoch, `lr=1.5e-5`, `LLRD=0.90`, `grad_ckpt=True`, `keep_checkpoints=1`**로 고정.
  - DEV **전체 150** 채점 → 2단 판정(`M3+P3-A+CSLS` 대비 하한 > 0) 통과 시, DEV에서 `M3+CSLS top-60` 마스킹 손실 ≤ 2건이면 Test **top-60(119만 쌍, ~5.5h)**, 손실 ≥ 3건이거나 AWS 크레딧 여유 시 **전체 150(~13h)** 채점.

### 4.3 `Phase 3` (`P4` 저차원 결합 · CSLS) & 선택 보너스 트랙

- **저차원 결합 2종 사전 고정 (3,200 DEV 질의 과적합 방지):** `add_both`(14특징 2,848) < `add_large_s7`(11특징 2,853) 전례를 반영해 ① 개별 triple 추가 vs ② 대형 CE들(`BERT-large`, `RoBERTa-large`, `DeBERTa-v3-large`)의 **질의별 z-score 평균 3특징(11특징 유지)** 2변형만 DEV 5-fold 비교.
- **`P4` CSLS nested 재적합 1회:** 통과 모델 결합(`M_new`) 위에 P1과 동일 규칙으로 CSLS를 **1회** 재적합 → 순수 DEV 검증 **최종 후보(`M_new + CSLS`)** 및 **대체 후보** 확정.
- **Public LB 규율:** Public 튜닝 탐색은 전면 중단한다. 남은 Public 제출은 **본선 마일스톤 검증(2–3회)** + 보고서 필수 3방법(A1/A2/A3)으로만 제한한다.
- **선택 보너스 트랙 (`12-09` 이전 본선 완료 + 무료 Kaggle T4×2 / L4 여유 시에만):**
  - `Track P5` (20k refit): 확정된 `RoBERTa-large` 레시피로 무료 Kaggle T4×2에서 20,000건 refit 보조 검토(핵심 개발 중 16k/4k 분할은 절대 훼손하지 않음).
  - `Track R1` (신경망 `R2R-CE`): 어휘 `R0` 탈락을 감안해 본선 완료 후 여유 시에만 엄격한 `Condition U`($\Delta_{\text{absent}} \ge -0.002$) 시뮬레이션 관문 통과 시 검토.

---

## 5. 자원·디스크·Extra Credit 통합 예산표

> **착수 전 필수 확인:** AWS 대시보드 실제 잔여 크레딧 %, SageMaker `df -h`, Kaggle `kg quota`. **모든 GPU 본 실행 전 5분 smoke로 실측 처리량·VRAM을 먼저 확인**한다.

| 단계 | 장비 & 정밀도 | 작업 | 추정 GPU 시간 | 체크포인트/디스크 | 통과 관문 |
|---|---|---|---:|---|---|
| **0. CPU 관문** | 로컬 CPU | 비-BERT 패치 9건 + 단위테스트 + 잔량 확인 + private 토큰 캐시 | 0h | 로컬(private) | 단위테스트 100%, 기존 124테스트 불변 |
| **1a. `P3-C` Bi-Encoder** | AWS L4 (`bf16`) | 12층 해제, BM25F 음성, `mb≥128` → 기존 150 `dense_cosine` (+선택 카테고리 30m) | **~0.8h** (+0.5h) | ~0.5 GB | `M3` & `M3+CSLS` 대비 하한 > 0 |
| **1b. `P3-A` `RoBERTa-large`** | AWS L4 (`bf16`) | 512tok 메타 CE 학습 + DEV 전체 150 + Test 전체 150 | 학습·DEV **~4h** + Test **~6h** | 학습 중 ~5.5GB(`keep=1`), 최종 **~710MB** | `M3` & `M3+CSLS` 2단 하한 > 0 |
| **2. `P3-B` `DeBERTa-v3-large`** | AWS L4 (`bf16`) | 512tok `grad_ckpt` 메타 CE 학습 + DEV 전체 150 + Test top-60(또는 150) | 학습·DEV **~8h** + Test **~5.5–13h** | 학습 중 ~7GB(`keep=1`), 최종 **~870MB** | `M3+P3-A+CSLS` 대비 하한 > 0 |
| **3. `P4` 결합 + 최종 검증** | 로컬 CPU | 저차원 2종 비교 + CSLS 1회 + 최종/대체 CSV (Public 2–3회) | 0h | — | 순수 DEV 검증 + Public 확인 |
| **4. 프리즈·재현·필수제출** | 로컬 + Drive | **12-10~12-12 고정**: `replay_final.sh`, weights-only(~2.3GB) Drive 백업, 새 clone 무수정 재현, A1/A2/A3 제출, `User_IDs.xlsx` 확인 | 0h | 총 weights ~2.3GB | 새 clone CSV 바이트 일치 |

- **AWS L4 합계:** `P3-C (~0.8h)` + `P3-A (~10h)` + `P3-B (~13.5–21h)` = **~24.3–31.8시간** → 기존 ~1h + EBS 포함 **95–97% 크레딧 구간 적중 (+2% Extra Credit 확보, 97% 도달 전 즉시 회수·`Stopped`!)**.
- **분기 규칙 (AWS 잔여 실측 기준):**
  - AWS 잔여 **≥ 24h**: `P3-C → P3-A → P3-B` 전체를 AWS L4 `bf16` 단독 완주(정밀도 불일치 0).
  - AWS 잔여 **< 24h**: **`P3-A` (`RoBERTa-large`)를 Kaggle T4×2 (`fp16` 학습·DEV·Test 동일 정밀도 완주, ~17h)**로 병렬 이전하고, AWS L4는 `P3-C` + `P3-B` (`DeBERTa-v3-large` `bf16`) 전용으로 집중.

---

## 6. 폐기·보류 항목 (재검토 금지 목록)

- **폐기:** TF-IDF 리뷰 직접 대조 `R0`(2,887→2,866↓), 리뷰 작성 시각 신호(무효), 카탈로그 분류기(DEV 착시 제외 +5뿐), CSLS/Sinkhorn 추가 격자 탐색(85격자 완료), 저장 점수 기반 stack 변형(`FP-10` 미통과), `bert_top2` 인샘플 CE 음성 채굴, `DeBERTa` 704토큰/15음성/3ep(60h 예산 파산), `test` 의사 정답 self-training, MLM 계속 사전학습(B9), 금지 백본(`bge-*`, `ModernBERT`, `e5-v2`, `webis/monoelectra`).
- **보류 (추후 재개 가능):** LLM API `M4`/`M5`(호출 0/1,000회 보존 — 상위 AI 모델 출시 후 재개 시 본 플랜의 `RoBERTa-large`·`DeBERTa-v3-large`·L4 파이프라인 그대로 재사용), `FP-8` `(나)` n2 ICT, 선택 `Track R1`/`P5`, 보고서 최종 집필(12-17~18 집중).

---

## 7. 타임라인 및 지금 바로 진행 중인 작업

| 기간 | 목표 마일스톤 |
|---|---|
| **12-01 ~ 12-02** | **Phase 0 (진행 중):** 비-BERT 코드 패치 9건 + 단위테스트 완료 → 자원 실측 → 승인 후 체크포인트 스테이징·private 토큰 캐시 |
| **12-02 ~ 12-05 (토)** | AWS L4: `P3-C` (~45m) → `P3-A` (`RoBERTa-large` 학습·DEV·Test 전체 150) 완료 (12-05 Kaggle 30h 초기화) |
| **12-05 ~ 12-09** | AWS L4: `P3-B` (`DeBERTa-v3-large` 학습·DEV·Test) → `P4` 최종 결합·CSLS 1회 (+ 여유 시 선택 트랙) |
| **12-10 ~ 12-12** | **파이프라인 하드 프리즈**, 최종/대체 확정, weights-only Drive 백업, `replay_final.sh` 무수정 재현, A1/A2/A3 제출, `User_IDs.xlsx` 확인 |
| **12-13 ~ 12-16 (수)** | 빅데이터분석 **기말고사** 집중 (A4 양면 치트시트) |
| **12-17 ~ 12-19** | 영문 보고서 8쪽(참고문헌 제외, 6쪽 숨은 함정 문장 제외, 로컬 사례 3건) 완성 → GitHub 정리·push → **12-19 23:59 KST 최종 제출·AWS 종료** |
