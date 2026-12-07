# Claude Code 작업 인계 · 2026-11-27 KST

고려대학교 빅데이터분석 기말 프로젝트를 이어받아 줘. 이번 작업은 **DEV 관문을 통과한 U50 + BERT-large seed 7의 test 예측 CSV를 만드는 것(M3)**이야. 기존 체크포인트로 test만 채점하고, 결과를 회수해 로컬에서 검증한 뒤 경로와 수치를 보고해 줘. 이미 다른 실행이 진행 중이거나 끝났으면 그 실행을 이어받아. 새 실행이 필요하면 아래 수정본으로 비공개 Kaggle GPU 세션 한 번을 사용해. AWS 실행, 새 학습, 외부 LLM API 호출, 리더보드 제출, Git push는 이번 작업 범위 밖이야.

## 1. 시작 위치와 우선 읽을 파일

```bash
cd '/Users/handongmin/Desktop/KU 26-2R/# CLASS/BIG_DATA/final_project'
git status --short --branch
```

아래 상대경로는 모두 이 디렉터리 기준이야. 이 Mac의 **기존 작업 폴더**에서 시작해. Git에 없는 체크포인트·캐시·실행 묶음·미커밋 소스가 여기에 있어. 11-27 확인한 로컬 HEAD는 `0724623`, 원격 저장소는 `min536/20262R0136DATA30400`이야. 기존 사용자·Claude·Codex 변경을 보존해.

| 순서 | 파일 | 여기서 확인할 것 |
|---|---|---|
| 1 | `docs/STATUS_AND_PLAN_20261117.md` | 11-26까지 갱신된 실행 순서. M1·M2 완료, M3 진행, M4 이후 보류 |
| 2 | `docs/BERT_LARGE_SEED7_20261125.md` | seed 7의 DEV 판정, 체크포인트, GPU 분할, 맨 아래 v1 실패와 수정 검증 |
| 3 | `experiments/results_log.md`, `experiments/evidence/bert_large_seed7_20261125.json` | 처음부터의 실험 원장과 이번 결과의 수치·해시 |
| 4 | `docs/LMS_QA_BOARD_20261117.md`, `docs/LMS_QA_API_AUGMENTATION_20261115.md`, `docs/PROTOCOL.md` | 교수님 답변과 평가 규칙. Q&A 게시판 기록은 11-17 조회본 |
| 5 | `submissions/README.md`, `docs/plan/05_submission_checklist.md`, `report/draft.md` | 실접수 기록, 미제출 파일과 남은 보고서 작업 |

전체 문서 색인은 `docs/README.md`야. 11-16 통합안 `docs/NEXT_PLAN_20261116.md`은 호출 예산과 사전 판정 기준을 볼 때 써. 실행 순서가 다르면 11-26 갱신 현황과 실제 산출물을 우선해.

## 2. 과제와 지금까지의 결과

리뷰 5개가 어느 상품에 관한 것인지 찾는 검색 과제야. 전체 카탈로그는 50,000개, 라벨 있는 질의는 20,000개, test는 19,858개야. 상품 단위로 학습 16,000개와 DEV 4,000개(20%)를 나눴고 정답 상품의 교집합은 0개야. 각 질의에 서로 다른 상품 ID 10개를 반환하고, 정답이 들어간 질의의 비율인 Recall@10으로 평가해. train 정답 상품도 실제 test 정답일 수 있으므로 전체 카탈로그에서 검색해.

| 단계 | DEV Recall@10 | 실제 Kaggle public |
|---|---:|---:|
| CPU BM25 → 필드별 BM25F | 18.200% → 51.400% | — |
| AWS 필수 비교용 고정 BERT dense / projection / 상위 2층 LTR fine-tuning | 1.950% / 20.175% / 27.575% | — |
| BM25F + LambdaMART → 카테고리·TF-IDF·LSA 특징 → BERT cosine 결합 | 55.650% → 59.575% → 62.125% | — |
| AWS cross-encoder 결합 → Kaggle q256 C4 | 66.625% → 69.225% | 0.67851 → 0.71155 |
| **U50**. C4의 100개에 bi-encoder 추가 후보 50개를 붙여 재정렬 | **70.600%** (2,824/4,000) | **0.72273** |
| **U50 + large seed 7**. 같은 150개, 기존 8특징에 large 점수·순위·점수 간격 추가 | **71.325%** (2,853/4,000) | 미제출 |

- 10월 말~11월 초에는 BM25를 구현하고 전체 데이터의 중복·분할·ID와 CSV 재현을 점검했어. InThon에서 가져온 것은 상품 단위 분할 감사, 배칭, 토큰·점수 캐시, 체크포인트·해시 검증 방식이야. 세부 기록은 `docs/INTHON_TRANSFER_AND_PREAWS_20261102.md`. 이후 수업 AWS에서 dense·LTR·cross-encoder를 실행·회수했고, Kaggle에서 q256과 U50으로 이어졌어.
- U50 재현은 저장 점수부터 최종 CSV까지 바이트 일치로 확인했어. 오류 1,176건 중 352건은 정답이 150개 후보 바깥, 824건은 후보에 있지만 10위 밖이었어. 정답 제목과 리뷰 사이의 구별 단어 부족이 실패와 연관됐고, 256토큰 잘림은 적중·실패에서 비슷했어.
- 11-17까지 후보 확장·학습 변경·랭커 특징·앙상블을 비교했어. U100 2,796건, 이웃 25개 추가 2,803건, 강한 bi-encoder 후보 교체 2,817건. Hard-negative CE 교체는 2,758건, 기존 q256에 보조 특징만 추가하면 2,821건이었어. 이웃으로 정답 40개가 후보에 추가됐어도 최종 적중은 줄었어.
- 리뷰 부분집합 뷰, 제목 마스킹·제외, 단어 교체·삽입, seed 평균, 여러 BERT-base 점수 결합은 모두 채택 기준 미달. Test self-training은 CPU 관문에서 종료했어. 증강의 가설·실험 결과는 `docs/AUGMENTATION_PLAN_20261116.md`와 현황 문서 3–4절에 있어.
- BERT-large seed 42 특징 추가도 2,853개였지만 124승/95패, 차이의 95% 구간 하한이 0이었어. **seed 7의 사전 지정 주 비교 `add_large_s7`**는 같은 DEV 질의·후보·5 folds에서 **120승/91패, 순증 29개, +0.725%p, 95% 구간 [+0.025, +1.450]%p**였어. 사전 지정 paired bootstrap 10,000회, seed 42로 계산했고, fold별 순증은 −1/+6/+2/+17/+5야. 나머지 large 교체·평균·두 seed 동시 추가는 진단용. 재사용한 DEV에서 test 채점으로 넘어갈 조건을 통과한 것이고, 새 모델의 public/private 점수는 아직 없어.

## 3. 폴더 지도

| 용도 | 실제 위치 |
|---|---|
| 수업 원본 | `../project_release.zip`, `../project_release/`의 `final_project.pdf`, `catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`, `dummy_baseline.ipynb` |
| 수업 자료·환경 | `../# 교안/`의 Tutorial class 1, 2, 3-1 PDF, `../AWS_과제작업_안내.md`, 상위 과목 규칙 `../../AGENTS.md`, `../../Personal_Assistant/진행기록.md`의 빅데이터 공통 규약 |
| 구현·실행 환경 | `src/reviewmatch/` 검색·모델·결합·검증, `configs/` 고정 설정, `operations/` 실험/회수, `scripts/` 실행 도구, `tests/` 검증. CPU 랭커는 `.venv-rerank/bin/python`, torch가 필요하면 `.venv-neural/bin/python` |
| 대형 로컬 자료 | `prepared/` 토큰·후보·학습 쌍, `caches/` BERT-base/large, `runs/` 실행별 원본·회수 결과, `dist/` 재현·실행 묶음. 리뷰 유래 자료가 있어서 외부 채팅에 붙이거나 공개 저장소에 올리면 안 돼 |
| U50 기준 | `scripts/replay_u50.sh`, `runs/stage6_kaggle_ce_union_20261107/`, 실제 제출 사본 `submissions/kaggle_20261107/6_s6k_u50/2024320196_final.csv` |
| large 학습·DEV | `configs/kaggle_ce_q256_large_seed7.json`, `configs/stage6_kaggle_ce_large_seed7.json`, `operations/ce_large_ensemble.py`, 회수 원본 `runs/kaggle_cm_l2_20261118_retrieved/`, 체크포인트 `runs/ce_large_seed7_closeout_20261125/checkpoint_backup/` |
| 채택 근거 | `runs/ce_large_ensemble_s7_20261125/add_large_s7/summary.json` 및 같은 폴더의 `dev_ranks.npz`. seed 7 비교 설정은 `runs/ce_large_seed7_closeout_20261125/u50_feature_eval_seed7_fixed.json` |
| test 입력·도구 | `prepared/ce_20261106_d100/`의 기존 100열, `prepared/ce_20261107_bert_extra100/`의 앞 50열. GPU worker 원본 `operations/kaggle_large_test_session.py`, 패키징·감시·회수·CSV 생성 `operations/large_seed7_test.py` |
| 실패본·수정본 | **v1 보관** `dist/kaggle_large_seed7_test_20261125/`. **다음 실행용** `dist/kaggle_large_seed7_test_mountfix_20261126/`. 증거는 `runs/kaggle_large_seed7_test_v1_diagnosis_20261126/`의 `kaggle_logs.txt`, `remote_input_verification.json`, `mount_preflight.json` |
| 규정·보고서·제출 | `docs/plan/`, `experiments/evidence/`, `report/draft.md`, `report/figures/`, `submissions/README.md` |

## 4. 지금 실행할 M3

11-27에 원격 커널 상태를 다시 조회한 결과는 `ERROR`야. 11-25 v1이 시작 6.01초에 tar만 찾다가 `Expected one immutable seed-7 overlay`로 종료됐어. Kaggle은 같은 자료를 압축 해제된 폴더로 제공했어. DEV 표본 대조 전이었고, test **0/2,978,700쌍**, 새 CSV 0개야. 앞서 끝난 11-18 seed 7 학습은 정상 완료돼 체크포인트를 회수했어.

11-26 수정본은 압축본과 풀린 폴더에서 같은 manifest 및 등록 파일 130개의 해시를 검증해. 실제 test 질의·후보 순서가 일치했고, 변조한 파일을 거부하는 것까지 로컬에서 확인했어. U50과 새 후보의 DEV 4,000개 순위를 각각 재현했고 기존 U50 test CSV 해시도 일치했어. 수정본의 실제 GPU forward 확인이 다음 단계야.

1. **중복 확인.** 아래 커널의 최신 상태·버전 및 로컬 실행 영수증을 확인해. 상태만으로 코드 버전을 단정하지 말고, 더 최신 버전이 있으면 실행 코드와 계획 해시를 먼저 대조해. 동일 수정본이 실행 중이면 감시부터, 완료면 회수부터 시작해. 이미 검증된 CSV가 있으면 해당 결과를 보고해.
2. **실행 전 확인.** 신규 실행이 필요하면 현재 Kaggle GPU 잔여 시간, 수정본 `receipt.json`, 비공개 kernel metadata를 확인해. 11-25에 조회한 quota는 지금의 잔여량으로 쓰지 마. 수정본의 패키징된 worker SHA-256은 `e95310b06d8beb848dab5c8fa51f627a37b652d6f196981add3f675871a43c0f`, 계획 파일은 `7d4965ede0d4e34b0364a676ac3c3642e207b5c28f3427639674c11559df55f1`이야. 기존 비공개 입력 2개와 학습 커널 출력을 재사용해. 추가 데이터셋 업로드는 필요 없어.
3. **필요한 경우 한 번 실행.** 저장된 체크포인트로 T4 두 개에 후보 열 80/70을 배분해. 각 GPU에서 DEV 32쌍씩 기존 점수와 대조한 뒤 test 19,858 × 150쌍을 채점해. 기존 base 점수 재사용, 배치 512쌍, 질의 256개 단위 저장, 학습 update 0회야. 벽시계 8–10시간은 DEV 처리량 기반 예상이야. 실제 버전·시각·해시를 수정본 폴더에 기록하고 DEV 표본 대조 통과와 첫 test 처리 건수를 로그에서 확인해.
4. **완료까지 감시·회수.** 아래 `watch`는 완료 시 압축본과 SHA를 회수하고 CSV까지 생성해. 반드시 수정본 `--dist`를 명시해. 기본값은 실패한 v1 폴더야. 오류면 단계·로그·처리한 쌍·복구 가능한 산출물을 기록하고 두 번째 GPU 세션은 자동 시작하지 마.

```bash
# 저장소 루트에서 실행. 상태 확인 뒤 필요한 명령만 사용.
bundle=dist/kaggle_large_seed7_test_mountfix_20261126
kernel_id=min536/reviewmatch-large-seed7-test-20261125
kg() { uvx --python 3.11 --from kaggle==2.2.5 --with six kaggle "$@"; }
kg kernels status "$kernel_id"
kg quota

# 같은 수정본의 실행·완료 기록이 없을 때 한 번만
kg kernels push -p "$bundle/kernel" --accelerator NvidiaTeslaT4 --timeout 42000

# 수정본의 실행을 확인한 뒤. 완료된 경우 watch 대신 recover 사용 가능
PYTHONPATH=src .venv-rerank/bin/python operations/large_seed7_test.py watch --dist "$bundle"
```

**완료 기준**은 두 GPU 정상 종료, test 점수 2,978,700개가 모두 유한하고 열·순서가 계획과 일치, 체크포인트·토큰·입력·점수 해시 검증, 기존 및 채택 구성의 DEV 순위 재현, 5개 fold 랭커 평균으로 CSV 생성이야. 기본 결과 경로는 `runs/u50_large_seed7_test_20261125/test_predictions.csv`와 같은 폴더의 `summary.json`이야. 결과 파일은 test 질의 19,858행, 헤더 포함 11열, 원래 질의 순서, 행마다 서로 다른 유효 상품 ID 10개인지 확인해. 기존 U50 제출본과 새 CSV는 별도 보존해. 보고할 때 실제 시간·처리량·쌍 수·CSV 경로·SHA-256·제출 여부를 적고 현황 문서와 실험 원장을 갱신해.

## 5. 이후 계획 및 과제 규정

- **API 사용 실적은 0회.** 교수님은 제공 상품 정보에서 검색어·대체 표현 또는 상품 ID와 짝지은 합성 리뷰를 만드는 것, 메타데이터에서 타당한 사용 상황을 추론하는 것을 허용했어. 외부 LLM에 실제 사용자 리뷰, 요약, 재작성본을 보내는 것은 금지야. 로컬 데이터 점검은 스크립트로 하고 대화·로그에는 집계만 출력해. Claude/Codex 코딩 보조는 1,000회 한도와 별개이며 학생이 코드를 이해하고 책임져야 해. 공개 학습 데이터 문서로 규정 준수를 확인할 수 없는 모델은 사용할 수 없어. 교수님이 e5-base-v2를 명시적으로 금지했어.
- **M4 검색 표현**은 상품 50,000개를 요청당 200개씩 묶어 본 생성 약 250회, 시험·복구 포함 최대 282회로 설계했어. 1요청은 여러 상품을 담아도 1회야. 생성 후 특징 3개로 고정 DEV에서 CPU 비교 1회. **M5 합성 리뷰**는 자체 시험 6회 결과가 기준을 충족해야 전체 생성·재학습으로 넘어가. 설계 예산 613회. 추정 비용은 각각 약 $2.23/$5.17이고 실측값은 없어. 실행하려면 별도 사용자 결정이 필요해. 코드는 `operations/api_enrichment.py`, `operations/api_synthetic_reviews.py`, `operations/build_synthetic_ce_inputs.py`, 계획은 `docs/API_RUNBOOK_20261111.md` 및 11-16 통합안이야. 실제 전송 시 프롬프트·출력·총 호출 수를 제출용으로 기록해. M6는 통과한 개선이 둘 이상일 때 결합을 비교하는 단계야.
- **보고서 필수 비교 방법 세 개의 Kaggle 점수**가 남았어. 순수 방법의 파일은 A1 BM25 `runs/bm25_baseline_20261028/test_predictions.csv`, A2 frozen dense `runs/aws_core_20261105_exports/balanced128_mean.csv`, A3 fine-tuned LTR `runs/aws_core_20261105_exports/bert_top2.csv`야. 특히 `submissions/kaggle_20261106/2_ltr_v2/`는 S5-v2, `3_dense_s5/`는 S5-dense 결합 결과야. 실제 제출을 요청받으면 방법·원본 SHA·학번 파일명을 맞춘 뒤 접수해.
- 마감 기록은 **2026-12-19 23:59 KST**. 남은 제출물은 배정 User ID와 Kaggle 팀 이름 대조, 영어 보고서(지정 양식·8쪽 이내·성공/실패 사례·프레임워크 그림·Kaggle 점수표), 최종 재현 실행과 큰 파일의 조교 접근 경로, LMS PDF와 GitHub 링크야. 계산 자원은 Kaggle 세션의 실제 시간·VRAM 제한을 적용해. 대회 채점에 내는 것은 예측 CSV야.
