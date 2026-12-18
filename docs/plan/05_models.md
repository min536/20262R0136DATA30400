# 05. 사전학습 체크포인트 출처

> 2026-12-11 Claude가 `caches/*/provenance.json`과 `configs/`의 모델 설정을 읽고 썼다. 사용자 검토 전이다.
>
> 이번에 한 일은 로컬 기록을 모은 것이다. Hugging Face의 모델 카드를 다시 열어 대조하지 않았다. 허용 여부의 최종 확인 표시는 사용자가 한다([07](07_policy_compliance.md)의 Honor Code 항목).

## 기준

- 사전학습 모델은 체크포인트마다 실제 학습 자료와 목적을 확인한다. Amazon 데이터로 일반 언어모델을 사전학습한 경우는 허용된다. Amazon QA·검색 같은 다운스트림 과제를 학습한 공개 체크포인트는 혼합 자료에 일부만 들어 있어도 쓸 수 없다. [11-06 교수님 답변](../LMS_QA_PRETRAINED_MODELS_20261106.md)
- `intfloat/e5-base-v2`는 사용 불가다. 공개된 학습 자료 문서로 규정 준수를 검증할 수 없는 모델은 쓰지 않는다. (11-13 추가 답변, 같은 문서)

## 최종 후보에 들어간 모델

[04](04_pipeline.md)의 최종 후보(`287ba879`)가 쓰는 체크포인트다. 모두 우리가 train16 질의로 직접 미세조정했다.

| 모델 | 리비전 | 모델 카드에 적힌 사전학습 자료 | 사전학습 목적 | 우리 용도 |
|---|---|---|---|---|
| `google-bert/bert-base-uncased` | `86b5e0934494bd15c9632b12f734a8a67f723594` | BookCorpus, English Wikipedia | MLM | bi-encoder(`bert_top2`), cross-encoder |
| `google-bert/bert-large-uncased` | `6da4b6a26a1877e173fca3225479512db81a5e5b` | BookCorpus, English Wikipedia | MLM, NSP | cross-encoder (seed 7) |
| `FacebookAI/roberta-large` | `722cf37b1afa9454edce342e7895e588b6ff1d59` | BookCorpus, English Wikipedia, CC-News, OpenWebText, Stories (160GB) | MLM | cross-encoder (P3-A) |
| `microsoft/deberta-v3-large` | `64a8c8eab3e352a784c658aef62be1662607476f` | English Wikipedia, BookCorpus, CC-News, Stories, OpenWebText (160GB) | RTD | cross-encoder (P3-B, 1·2번째 창) |
| `FacebookAI/roberta-base` | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` | BookCorpus, English Wikipedia, CC-News, OpenWebText, Stories (160GB) | MLM | bi-encoder (P3-C) |

- 다섯 체크포인트의 `provenance.json`은 모두 `task_specific_finetuning`을 "none"으로 적고 있다.
- 11-06 교수님 답변은 RoBERTa를 예로 들면서, 모델 계열 이름만으로는 허용 여부가 정해지지 않고 체크포인트가 요건을 충족해야 한다고 적는다. DeBERTa는 답변에 이름이 나오지 않는다.
- DeBERTa-v3의 학습 자료는 모델 카드와 He et al., DeBERTaV3 (arXiv:2111.09543) Appendix A.2·Table 8을 근거로 적었다.

## 실험에만 쓰고 최종 후보에 들어가지 않은 모델

| 모델 | 리비전 | 모델 카드에 적힌 사전학습 자료 | 사전학습 목적 | 상태 |
|---|---|---|---|---|
| `google/electra-large-discriminator` | `c13c3df7efadc2162f42588bd28eb4e187d602a5` | English Wikipedia, BookCorpus, Giga5, ClueWeb 2012-B, Common Crawl | RTD | cross-encoder 실험(P4-A). 12-06 관문에서는 채택하지 않았다. **12-18 오후에 제출된 파일(`1aef91f4`, Public 0.87994)은 이 모델의 점수가 든 랭커 E를 랭커 C와 등가중으로 쓴다**([14](14_ceiling_20261218.md)). 과제별 미세조정이 없는 일반 언어모델 원본이고 우리가 train16으로 학습했다 |
| `FacebookAI/xlm-roberta-large` | `c23d21b0620b635a76227c604d44e43a9f0ee389` | CC-100(CommonCrawl 2.5TB, 100개 언어) | MLM | cross-encoder 실험(P4-B). 채택하지 않았다 |
| `Shitao/RetroMAE` | `b073144131b8a54d2d8237056197cf7c9e9406f7` | Wikipedia, BookCorpus | 마스크 자동부호화(RetroMAE) | 받아 두었다. 학습과 평가는 실행되지 않았다([02](02_state.md) 기준) |

- RetroMAE의 `provenance.json`에는 모델 카드 사본과 `task_specific_finetuning` 항목이 없다. 학습 자료의 근거는 `https://github.com/staoxiao/RetroMAE#released-models`로 적혀 있다. `caches/`에 있는 RetroMAE 계열은 이 저장소 하나다. 검색 과제로 미세조정한 체크포인트인지 여부는 사용자 확인이 필요하다. 12-10 검토 기록은 `runs/backbone_alternatives_20261210_vmsgjoc0/`에 있다.

## 로컬 근거 파일

| 폴더 | 든 것 |
|---|---|
| `caches/bert_base_86b5e093/` | 가중치, 토크나이저, 모델 카드(`README.md`), `provenance.json` |
| `caches/bert_large_6da4b6a2/` | 가중치, 토크나이저, 모델 카드, `provenance.json` |
| `caches/roberta_large_722cf37b_tok/` | 토크나이저, 모델 카드, `provenance.json`. 가중치 없음 |
| `caches/deberta_v3_large_64a8c8ea_tok/` | 토크나이저, 모델 카드, `provenance.json`. 가중치 없음 |
| `caches/roberta_base_e2da8e2f_tok/` | 토크나이저, 모델 카드, `provenance.json`. 가중치 없음 |
| `caches/electra_large_c13c3df7_tok/` | 토크나이저, 모델 카드, `provenance.json`. 가중치 없음 |
| `caches/xlm_roberta_large_c23d21b0_tok/` | 토크나이저, 모델 카드, `provenance.json`. 가중치 없음 |
| `caches/retromae_b0731441/` | 가중치, 토크나이저, `provenance.json`. 모델 카드 사본 없음 |

- `_tok`가 붙은 폴더의 원본 가중치는 AWS나 Kaggle에서 같은 리비전으로 받았다. 받은 파일의 해시 기록이 어디 있는지는 이번에 확인하지 않았다.
- `caches/`는 Git에 올라가지 않는다. 리비전과 모델 카드 주소는 `configs/`의 각 모델 설정 파일(`model_id`, `revision`, `model_card`)에도 있고, 이 파일들은 Git에 있다.

## 모델이 아닌 외부 도구

- LightGBM 4.6.0(LambdaMART), scikit-learn 1.9.1(TF-IDF, LSA, SGD 분류기): 과제 자료로만 학습한다. 사전학습 가중치가 없다.
- GPT-4o mini API: [06](06_llm_api.md).

## 쓰지 않는 모델: sentence-transformers/all-mpnet-base-v2 (2026-12-18 대조)

12-14 교수님 답변([원문](../LMS_QA_PRETRAINED_MODELS_20261106.md))은 미세조정 자료에 Amazon 자료가 없으면 쓸 수 있다고 했다. 2026-12-18에 Claude가 공개 저장소의 두 파일을 조회해 대조했다. 리비전은 조회 결과에 보이지 않아 기록하지 못했다.

| 파일 | 확인한 것 |
|---|---|
| `README.md`(모델 카드)의 학습 자료 표 | 32행이고 "Amazon"이라는 말이 없다. 32행의 합은 1,167,611,585이고 카드가 적은 총합은 1,170,060,424다. 차이는 2,448,839다 |
| `data_config.json`(학습 설정) | 290개 항목 가운데 `amazon-qa-train-pairs.jsonl.gz`가 있다. 2,448,839줄, 가중치 247 |

- 카드 표에서 빠진 2,448,839쌍이 학습 설정의 Amazon QA 항목과 줄 수가 같다. 표의 합은 조회를 맡긴 에이전트가 손으로 더한 값이고, 총합과 설정 파일의 줄 수는 원문 그대로다.
- **판단: 쓰지 않는다.** 11-06 답변은 Amazon QA·검색 과제를 학습한 체크포인트를 혼합 자료의 일부여도 금지했다. 12-14 답변의 조건(미세조정 자료에 Amazon 자료 없음)도 충족하지 않는다.
- 같은 학습 자료 묶음을 쓰는 sentence-transformers의 다른 `all-*`, `multi-qa-*` 모델은 대조하지 않았다. 쓰려면 모델마다 `data_config.json`을 같은 방식으로 확인한다.

## 쓰지 않는 모델: cross-encoder/ms-marco-MiniLM-L12-v2 (2026-12-18 대조)

Codex의 [11](11_gpu_options_20261218.md)이 GPU 후보로 올린 모델이다. 2026-12-18에 Claude가 공개 저장소와 MS MARCO 공개본을 조회했다.

| 확인한 것 | 결과 |
|---|---|
| 모델 카드와 `config.json` (리비전 `7b0235231ca2674cb8ca8f022859a6eba2b1c968`) | 미세조정 과제는 MS MARCO Passage Ranking, 기반 모델은 `microsoft/MiniLM-L12-H384-uncased`. "Amazon"이라는 말은 없다. 저장소에 학습 설정 파일은 없다 |
| MS MARCO v2.1 공개본(`microsoft/ms_marco`)의 발췌 출처 URL | `www.amazon.com`의 상품 페이지(`/dp/` 경로) 발췌가 들어 있다. train과 validation에서 예 4건을 원문 그대로 확인했다. 본 예에서는 모두 정답 표시(`is_selected`)가 0이었다 |
| "amazon.com" 검색에 걸린 행 수 | train 13,437행, validation 2,061행. 조회 도구의 요약값이고, 본문에 낱말만 나온 행도 포함된다 |

- MS MARCO는 Bing 질의와 웹 문서 발췌로 만든 검색 학습 자료이고, 그 발췌에 Amazon 상품 페이지가 섞여 있다. 이 모델은 그 자료로 검색 관련성을 학습했다.
- **판단: 쓰지 않는다.** 11-06 답변은 Amazon 자료로 QA·검색 같은 다운스트림 과제를 학습한 체크포인트를 혼합 자료의 일부여도 금지했다. 12-14 답변은 미세조정 자료에 Amazon 자료가 없을 것을 조건으로 했다. MS MARCO가 그 조건을 충족하는지는 교수님이 따로 판단한 적이 없고, 위 사실로는 충족한다고 말할 수 없다.
- 이 프로젝트가 쓰는 일곱 모델은 과제별 미세조정이 없는 일반 언어모델 원본이다(`src/reviewmatch/token_cache.py`의 `MODEL_SPECS`). 일반 사전학습 자료에 Amazon 글이 섞이는 것은 11-06 답변이 허용했다.
- MS MARCO로 미세조정된 다른 체크포인트(`cross-encoder/ms-marco-*`, sentence-transformers의 `all-*`, `multi-qa-*`, `msmarco-*`)에도 같은 논점이 있다. 쓰려면 게시판에서 MS MARCO 자체의 허용 여부를 먼저 확인한다.
- 확인하지 못한 것: Amazon 발췌가 정답으로 표시된 예가 있는지, 전체에서 차지하는 비율. `facebook/contriever`(Wikipedia와 CCNet 비지도 학습)는 대조하지 않았다.

## 동결 특징용으로 대조한 모델 두 개 (2026-12-18 대조, DEV 실험에 사용)

**결과:** DEV 관문을 통과하지 못해 최종 후보에 넣지 않았다(8열에서 CSLS 전 +3 [−10, +16], 후 +10 [−4, +25]). test 채점은 하지 않았다.

Codex의 [12](12_new_models_20261218.md)가 올린 후보 가운데 MS MARCO 계열이 아닌 두 개다. 2026-12-18 10:20 KST에 Claude가 공개 저장소를 조회했다. 가중치는 얼린 채 점수만 내고 과제 자료로 학습하지 않는다. 실험은 `runs/simcse_nli_kaggle_20261218_utXmOS/`에 있다. 교수님의 개별 승인은 아니다.

| 모델 | 리비전 | 확인한 학습 자료 | 확인한 곳 |
|---|---|---|---|
| `cross-encoder/nli-deberta-v3-base` | `6c749ce3425cd33b46d187e45b92bbf96ee12ec7` | 기반 `microsoft/deberta-v3-base`, 미세조정 SNLI와 MultiNLI(문장 쌍의 함의·모순·중립 분류) | 그 리비전의 모델 카드 본문과 메타데이터(`datasets`, `base_model`) |
| `princeton-nlp/sup-simcse-roberta-base` | `4bf73c6b5df517f74188c5e9ec159b2208c89c08` | 기반 RoBERTa-base, 지도 대조학습 SNLI와 MNLI | Hugging Face 저장소에는 모델 카드 파일이 없다. 저자 GitHub README(princeton-nlp/SimCSE, 커밋 `49fa580a`)의 모델 목록과 학습 자료 설명 |

- 12-14 답변의 조건(미세조정 자료가 모델 카드나 논문에 나열돼 있고 Amazon 자료가 없다)에 비춰 쓸 수 있다고 봤다. SimCSE는 모델 카드가 아니라 저자 저장소와 논문(Gao 외, EMNLP 2021)이 근거라는 차이가 있다. 논문 원문은 이번에 다시 열지 않았다.
- 두 모델 모두 글을 생성하지 않는다(분류기, 문장 임베딩).
- 가중치 파일 SHA-256: SimCSE `pytorch_model.bin` `7a542e16…0cb5`, NLI `model.safetensors` `d8148c6d…8afa`. 세션이 내려받은 파일의 해시를 이 값과 대조한다.
- 토크나이저: NLI 저장소의 `spm.model`은 우리 DeBERTa-v3-large 토큰 준비물의 파일과 SHA-256이 같다(`c679fbf9…`). SimCSE의 `vocab.json`과 `merges.txt`는 RoBERTa 원본과 바이트는 다르지만 어휘 50,265개의 매핑과 병합 규칙 50,000줄의 순서가 같다(12-18 10:27 대조). 그래서 기존 토큰 준비물을 그대로 썼다.
- 확인하지 못한 것: SNLI와 MultiNLI의 원문 문장 전체. 두 자료의 출처는 공개 설명(SNLI는 사진 설명문, MultiNLI는 소설·정부 문서·전화 대화 등 열 개 장르)으로만 알고 있다.
