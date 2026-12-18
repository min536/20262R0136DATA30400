# 13. 새 모델·방법 조사와 선정 · 2026-12-18

**결론:** 규정을 통과하면서 Kaggle T4로 마감 안에 돌릴 수 있는 새 체크포인트는 base 크기뿐이다. 대형 cross-encoder 네 개를 이미 쌓은 지금 구성에서 base 크기 재순위 모델을 하나 더하는 것은 기대가 작다. 남은 오류 가운데 가장 큰 덩어리인 "후보 200개 밖 정답 167건"을 겨냥하는 검색기 쪽이 더 맞아서, 12-10에 준비해 둔 **RetroMAE bi-encoder**를 새 모델 1순위로 골랐다. MS MARCO로 학습된 모델은 쓰지 않는다.

2026-12-18 새벽에 Claude가 썼다. 조사는 네 갈래로 나눠 하위 에이전트에 맡겼고, 에이전트가 공개 모델 카드·저장소 파일·논문을 읽어 보고했다. 아래에서 "직접 대조"라고 적은 것만 내가 따로 조회했다. 나머지는 에이전트 보고를 옮긴 것이고 내가 원문을 다시 열지 않았다. 다운로드와 GPU 실행은 이 조사에 포함되지 않는다.

## 1. 규정 판단에 쓴 기준

- 학습 자료가 공식 모델 카드·논문·저장소 파일로 확인되는 체크포인트만 쓴다([교수님 답변](../LMS_QA_PRETRAINED_MODELS_20261106.md), 11-13·12-11).
- Amazon 자료로 검색·QA 같은 다운스트림 과제를 학습한 체크포인트는 혼합 자료의 일부여도 쓰지 않는다(11-06).
- 미세조정 자료가 나열돼 있고 Amazon 자료가 없으면 쓸 수 있다(12-14).
- 로컬 생성 LLM은 쓰지 않는다(12-11).
- 일반 언어모델 사전학습 자료에 Amazon 글이 섞이는 것은 허용된다(11-06).

**MS MARCO (직접 대조):** 공개본 `microsoft/ms_marco` v2.1에 `www.amazon.com` 상품 페이지(`/dp/`) 발췌가 들어 있다. 그래서 MS MARCO로 미세조정된 모델은 쓰지 않는 것으로 [05](05_models.md)에 적었다. 교수님이 MS MARCO 자체를 판단한 적은 없다.

## 2. 체크포인트별 판단

### 쓰지 않는다

| 체크포인트 | 이유 | 확인 |
|---|---|---|
| `sentence-transformers/all-mpnet-base-v2` | 학습 설정 파일에 Amazon QA 2,448,839쌍. MS MARCO도 포함 | 직접 대조 |
| `cross-encoder/ms-marco-MiniLM-L12-v2`, `cross-encoder/ms-marco-electra-base` | MS MARCO 미세조정 | 직접 대조(MiniLM), 같은 논점(ELECTRA) |
| `naver/splade_v2_max`, `Luyu/co-condenser-marco-retriever` ([12](12_new_models_20261218.md)의 1·2순위) | MS MARCO 검색 지도학습 | [12](12_new_models_20261218.md)가 학습 자료를 그렇게 적음 |
| `facebook/contriever-msmarco`, `intfloat/simlm-base-msmarco-finetuned`, `Shitao/RetroMAE_MSMARCO_finetune` 등 | MS MARCO 라벨 | 에이전트 |
| `intfloat/e5-*-unsupervised` | e5-base-v2와 같은 비공개 쌍 자료. 논문 부록이 MS MARCO 문서 말뭉치 포함을 적음 | 에이전트 |
| `nomic-ai/nomic-embed-text-v1-unsupervised`, `lightonai/ColBERT-Zero-unsupervised`, thenlper GTE 비지도 단계 | 대조학습 자료에 Amazon Reviews·AmazonQA | 에이전트 |
| `hyp1231/blair-roberta-*` | Amazon Reviews 2023으로 리뷰-상품 대조학습. 이 과제와 같은 일을 Amazon 자료로 학습 | 에이전트 |
| `answerdotai/ModernBERT-base/large` | 사전학습 말뭉치가 공개되지 않음("a variety of data sources") | 에이전트 |
| 로컬 생성 모델(T5 계열 생성기, LLM 기반 임베딩 모델 포함) | 12-11 답변 | |

### 판단이 갈릴 수 있다 (쓰지 않았다)

| 체크포인트 | 걸리는 점 |
|---|---|
| `Luyu/co-condenser-marco`, `intfloat/simlm-base-msmarco`, `Shitao/RetroMAE_MSMARCO`, `caskcsg/cotmae_base_uncased`, `bowdpr/bowdpr_marco` | 라벨 없이 MS MARCO 본문으로 자기지도 사전학습. 본문에 Amazon 페이지가 있다 |
| `facebook/contriever` | Wikipedia와 CCNet(Common Crawl)에서 비지도 대조학습. 라벨은 없지만 일반 언어모델 사전학습이 아니다. 라이선스 CC BY-NC |
| `Luyu/co-condenser-wiki`, `tau/spider` | Wikipedia만 쓰지만 비지도 대조학습이다 |
| `jhu-clsp/ettin-encoder-*`, `jhu-clsp/mmBERT-base` | MLM 말뭉치에 Flan 지시문 자료(Amazon 리뷰 과제, MS MARCO 과제 포함)가 섞여 있다 |
| `microsoft/MiniLM-L12-H384-uncased` | 과제와 무관한 증류이고 말뭉치는 논문에 있지만 교사 모델이 비공개 사내 모델이다 |
| `xlnet/xlnet-large-cased` | 순열 언어모델. 생성에 쓸 수 있는 구조다 |

### 기준을 통과한다고 본다

| 체크포인트 | 학습 자료 | 쓰임새 | 비고 |
|---|---|---|---|
| `Shitao/RetroMAE` | Wikipedia + BookCorpus, 마스크 자동인코딩 | bi-encoder 출발점 | [05](05_models.md)에 이미 기록. **선정**, 12-18 실행 결과 관문 미통과 |
| `Luyu/condenser`, `intfloat/simlm-base-wiki100w`, `bowdpr/bowdpr_wiki` | Wikipedia(+BookCorpus), 자기지도 | bi-encoder 출발점 | RetroMAE와 같은 계열이고 서로 대체재 |
| `Alibaba-NLP/gte-en-mlm-base` / `-large` | C4-en, MLM | 긴 입력(8,192토큰) cross-encoder | 구 `transformers`에서는 원격 코드 필요 |
| `chandar-lab/NeoBERT` | RefinedWeb, MLM | 긴 입력(4,096토큰) | xformers 의존 |
| `allenai/longformer-*-4096`, `google/bigbird-roberta-*` | Books·Wikipedia·Realnews·Stories 등, MLM | 긴 입력 | RoBERTa에서 이어 학습. T4에서 느림 |
| `microsoft/mpnet-base`, `google/electra-base-discriminator`, `microsoft/deberta-v3-base` | RoBERTa·ELECTRA·DeBERTa와 같은 계열의 일반 말뭉치 | cross-encoder | 지금 쓰는 대형 모델과 같은 계열 |
| `microsoft/deberta-v2-xlarge` / `-xxlarge` | DeBERTa와 같은 160GB | cross-encoder | T4 메모리에 들어가지 않음 |
| `princeton-nlp/sup-simcse-roberta-base`, `cross-encoder/nli-deberta-v3-base` ([12](12_new_models_20261218.md)) | 일반 사전학습 뒤 SNLI·MultiNLI | 동결 특징 | 미세조정 자료에 Amazon 자료가 없다고 [12](12_new_models_20261218.md)가 대조 |

통과로 본 것도 교수님의 개별 승인은 아니다.

**12-18 오전 추가:** 표 마지막 줄의 두 모델(`sup-simcse-roberta-base`, `nli-deberta-v3-base`)은 Claude가 모델 카드와 저자 저장소를 직접 대조한 뒤 동결 특징으로 DEV에서 시험했다. 관문 미통과다(`runs/simcse_nli_kaggle_20261218_utXmOS/RESULTS.md`). SimCSE는 Hugging Face에 모델 카드 파일이 없고 저자 GitHub README가 근거다([05](05_models.md)).

## 3. 왜 RetroMAE bi-encoder인가

**남은 오류의 구성** (9열 기준 DEV 4,000개, `runs/score_opportunities_dev_20261207_uJEz4D`): 상위 10개 밖 622건 가운데 후보 200개 밖이 167건, 11~30위가 288건이다. 12-10 진단(`runs/attr_role_diag_20261210_UkogDw`)은 정답이 후보 안에 있고 1위가 아닌 질의에서 제목이 닮은 정답–오답 392쌍을 봤고, 리뷰의 숫자 단서가 한쪽을 가리킨 쌍은 인치 4쌍, 수량 3쌍이었다. 이 392쌍은 11~30위로 한정한 것이 아니고, 색상·재질·용도·정성 표현은 세지 않았다(12-18 정정: 앞서 "구별 단서가 있는 쌍은 7쌍"이라고 적은 것은 숫자 속성 두 개만 센 값을 넓혀 읽은 것이다).

**재순위 모델을 더하는 쪽의 한계:**

- 과제 자료로 학습한 ELECTRA-large를 더했을 때 8열에서 CSLS 전 +14 [−4, +33], 후 +20 [+3, +37]이었다. 12-18에 DeBERTa 추가 50개 기준 위에서 다시 보니 전 −3 [−16, +10], 후 +10 [−5, +25]로 관문을 넘지 못했다(`runs/electra_on_p3bx50_8col_dev_20261218_vxh9Ir`).
- T4에서 대형 모델 한 개의 학습과 100만 쌍 채점은 에이전트 추정으로 약 17 GPU시간이다. 남은 시간에 들어가지 않는다. base 크기는 약 6 GPU시간이지만 ELECTRA-large보다 약하다.
- 긴 입력 모델의 전제(글이 잘려서 못 읽는다)는 일부만 성립한다. 리뷰는 첫 창이 낱말의 약 44%, 두 번째 창까지 약 67%를 읽는다. 상품 문서는 DeBERTa 입력 기준 중앙값이 265토큰이라 첫 창(254토큰)이 상품의 47%를 끝까지 읽는다.

**검색기 쪽의 근거** (논문 수치이고 우리 측정이 아니다):

- Condenser: 학습 쌍 1만 개일 때 MS MARCO R@1000이 BERT 0.878 → 0.914, NQ top-20이 75.9 → 78.3(학습 1천 개일 때 66.6 → 72.7).
- 같은 계열 비교(bowdpr 논문 표 3, NQ R@20): Condenser 83.2, coCondenser 84.3, SimLM 84.3, RetroMAE 84.4.
- 우리 학습 쌍은 16,000개로 이 논문들의 "적은 학습 자료" 구간에 가깝다. 지금 후보를 만드는 bi-encoder는 BERT-base와 RoBERTa-base 원본에서 출발했다.

**준비 상태:** RetroMAE는 12-10에 규정 기록, 고정 리비전, 입력 토큰, 프로토콜(관문: 167건 중 56건 이상), 묶음까지 만들어 두고 AWS 사고로 돌리지 못했다. 같은 묶음을 Kaggle용으로 다시 만들어 `runs/retromae_stage1_kaggle_20261218_Ax1KxL/`에서 실행한다.

**결과 (12-18 05:36):** 관문을 넘지 못했다. 추가 50개가 찾은 200개 밖 정답은 54/167건(기준 56건, RoBERTa 46건)이고, 코사인을 기존 후보의 랭커 특징으로 더한 비교는 8열에서 CSLS 전 +1 [−11, +13], 후 −3 [−16, +10]이었다. 상세는 그 폴더의 `RESULTS.md`.

**한계:** 1단계를 통과해도 새 후보에는 cross-encoder 점수가 없다. 후보 250개 확장은 12-09에 +4 [−8, +16]으로 채택되지 않았다. 새 후보를 최종 후보에 넣으려면 RoBERTa-large와 DeBERTa로 DEV·test를 다시 채점해야 하고, DeBERTa만 해도 test에 약 7 GPU시간이 든다.

## 4. 새 체크포인트 없이 할 수 있는 방법

| 방법 | 출처 | 겨냥하는 오류 | 판단 |
|---|---|---|---|
| 이미 쓰는 모델의 채점 범위 넓히기 | 12-18 실험 | 추가 50개의 빈 특징 | DeBERTa 추가 50개는 8열에서 통과(전 +25 [+8, +43], 후 +22 [+3, +41]) |
| cross-encoder 점수로 bi-encoder 증류(Margin-MSE) | Hofstätter 외, arXiv 2010.02666 | 후보 밖 167건 | 교사 점수가 학습 질의에서 표본 안 점수라 교차 적합이 필요. 미실행 |
| 가짜 음성을 걸러 낸 어려운 음성(RocketQA) | arXiv 2010.08191 | 후보 밖 167건 | 미실행. 12-07의 어려운 오답 재학습(cross-encoder)은 −10 [−26, +5] |
| 우리 말뭉치로 사전학습(MLM, coCondenser식) | SimLM 표 7, GPL 표 1 | 후보 밖 167건 | bi-encoder에는 효과가 크고 cross-encoder에는 작다는 보고. 상품 5만 개는 그 논문들보다 작은 말뭉치다. 미실행 |
| 이웃 상품 그래프로 후보 넓히기(GAR) | MacAvaney 외, CIKM 2022, arXiv 2208.08942 | 후보 밖 167건 | 넓힌 후보에 cross-encoder 채점이 필요. 미실행 |
| Sinkhorn·역 소프트맥스 정규화 | Yakovlev 외 SIGIR 2023, Pan 외 ACM MM 2025 | 허브 | test 전체에 고른 열 합을 가정한다. test 정답 분포에 대한 가정이라 12-07 기준과 대조가 필요하다. 미실행 |
| 후보 둘을 함께 읽는 쌍 비교(duoBERT) | Nogueira 외, arXiv 1910.14424 | 11~30위 형제 상품 | 새 모델 학습과 질의당 수백 쌍 추론. 남은 시간에 들어가지 않음 |
| 여러 후보를 함께 보는 listwise 주의 | Set-Encoder(arXiv 2404.06912), HLATR(arXiv 2205.10569) | 형제 상품 | 논문들이 단순 결합 대비 이득이 없거나 작다고 보고 |
| AWP·FGM, EMA, R-Drop | KDD Cup 2022 ESCI 상위 풀이 등 | 재순위 일반 | 보고된 이득 +0.002~0.005. 대형 모델 재학습이 필요 |

## 5. 확인하지 못한 것

- CCNet, C4, RefinedWeb에 Amazon 글이 얼마나 들어 있는지.
- MS MARCO에서 Amazon 발췌가 정답으로 표시된 예가 있는지와 비율.
- T4에서의 실제 처리 속도. 표의 GPU시간은 다른 장비 실측을 바탕으로 한 에이전트 추정이다.
- 재순위 모델끼리의 점수 상관을 잰 자료는 찾지 못했다. "다른 계열이면 보완적"이라는 말은 구조에서 나온 추측이다.
- Kaggle 풀이 글은 공개 읽기 프록시로 읽은 것이다.
