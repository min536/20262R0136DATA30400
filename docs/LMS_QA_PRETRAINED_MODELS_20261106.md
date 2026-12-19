# 사전학습 모델 사용 범위에 대한 LMS 답변

2026-11-06 10:33, 강성구 교수님. [Question for the allowed usage of public pretrained models](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/453989).

**2026-11-17 직접 확인:** LMS에서 이 글과 e5-base-v2 글의 질문·답변을 모두 다시 읽었으며, 아래 답변은 현재 게시된 내용과 일치한다. 질문 원문과 게시판 전체 기록은 [11-17 Q&A 모음](LMS_QA_BOARD_20261117.md)에 있다. 내부 URL이 직접 열리지 않으면 [LMS Board](https://mylms.korea.ac.kr/courses/100726/external_tools/5) → Q&A 게시판에서 제목으로 찾는다.

## 답변 원문

> Good morning.
>
> 1. Other PLMs, including RoBERTa, DistilBERT, and MiniLM, may be used if the specific checkpoint satisfies the requirements below. The same criteria apply to BERT. A model family name alone does not determine whether a checkpoint is allowed.
>
> 2. Please check which datasets were used to train the checkpoint and for what objectives. Using Amazon data for general language-model pretraining objectives, such as masked language modeling (MLM), is acceptable. However, public checkpoints trained on Amazon data for downstream tasks, such as QA or retrieval, are not allowed. For example, using Amazon-QA pairs to learn question–answer retrieval falls under this restriction, even when those pairs are only part of a larger mixed dataset. Eligibility depends on the actual training data and objectives, regardless of whether the model documentation calls the training stage “pretraining” or “fine-tuning.”
>
> 3. Please cite the official model card or training documentation for the exact checkpoint you intend to use. A model card is sufficient if it clearly identifies the relevant training datasets and objectives. If the information is unclear, please share the checkpoint link and available documentation so we can clarify its eligibility.

## 추가 답변: e5-base-v2 사용 불가 (2026-11-13)

- 게시글 제목: **Eligibility of Model: e5-base-v2 (training data unclear)**
- 질문 작성: 2026-11-12 23:49. 대상 체크포인트: `intfloat/e5-base-v2`.
- 답변: 강성구 교수님, 2026-11-12 23:59 작성, 2026-11-13 00:08 수정.
- 최초 기록 출처: 2026-11-13 사용자가 채팅에 제공한 LMS 게시글·댓글 원문. 2026-11-17 LMS에서 [게시글](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/462640)을 직접 열어 답변·시각 일치를 확인하고 고유 URL을 추가했다.

### 교수님 답변 원문

> As previously announced, our policy is clear: use only models with publicly available training-data documentation sufficient to verify compliance with the project rules. If this cannot be verified, the model must not be used.
>
> Therefore, this model must not be used. Thanks.

### 확정 사항과 프로젝트 적용

- **교수님 명시 결정: `intfloat/e5-base-v2`는 사용 불가.** 실험·제출 후보에서 제외한다.
- **일반 기준: 공개된 학습 데이터 문서로 프로젝트 규정 준수를 검증할 수 있어야 한다.** 금지 데이터 사용 증거가 없다는 이유만으로 허용되는 것은 아니다. 검증할 수 없으면 사용하지 않는다.
- 프로젝트 적용: 새 backbone과 앙상블 구성 모델도 정확한 체크포인트별로 같은 기준을 확인한다. 금지 체크포인트를 보조 점수나 특징으로만 쓰는 것을 예외로 취급하지 않는다. 이 항목은 위 규정의 프로젝트 적용이며 별도로 인용한 교수님 문장은 아니다.
- 이 답변은 아래 카탈로그 API 보강·Claude/Codex 코드 작성 보조 질문을 해결하지 않는다.

## 프로젝트에 적용할 기준

- BERT를 포함한 모든 후보는 실제 사용할 체크포인트의 학습 데이터와 학습 목적을 기준으로 판단한다. ELECTRA 등 새 후보도 실행 전에 정확한 모델 ID와 리비전을 기록하고 공식 모델 카드나 학습 문서에서 근거를 확인한다. 이 답변으로 특정 ELECTRA 체크포인트의 허용 여부가 확정된 것은 아니다.
- Amazon 데이터를 일반 언어모델 사전학습(예: MLM)에 사용한 체크포인트는 허용된다. Amazon 데이터로 QA나 검색 같은 다운스트림 과제를 학습한 공개 체크포인트는 금지된다. 혼합 데이터의 일부여도 동일하며 학습 단계의 명칭과 무관하다.
- 공식 모델 카드에 학습 데이터와 목적이 명시돼 있으면 그 문서를 인용한다. 근거가 불명확하면 체크포인트 링크와 확보한 문서를 함께 제시해 문의하되, 규정 준수를 검증할 수 없는 상태에서는 사용하지 않는다(11월 13일 추가 답변).

## 남은 문의 (2026-11-10, 미발송)

**당시 상태를 보존한 이력이다.** 이후 사용자가 11월 13일 증강 관련 질문을 게시했고, [11월 15일 교수님 답변](LMS_QA_API_AUGMENTATION_20261115.md)으로 상품 보강·묶음 호출 계산·코딩 도움의 허용 범위가 확인됐다. 아래 두 항목을 현재 미발송·미해결 항목으로 해석하지 않는다.

1. 리뷰를 전송하지 않고 제공된 상품 제목·특징·설명만 GPT-4o mini로 보강해도 되는지, 여러 상품을 한 요청에 묶으면 호출 1회로 계산하는지.
2. Claude·Codex의 코드 작성 보조도 ‘GPT-4o mini만 허용, 총 1,000회’ 제한에 포함되는지.

이 댓글은 공개 사전학습 체크포인트의 사용 범위를 설명하며 위 두 질문에는 답하지 않는다. 학습 정답 상품을 테스트 후보에서 제외하는 방식은 사용하지 않으며, 현재 문의에서도 제외한다.

**2026-11-17 보완:** 다른 학생의 [train 정답 상품 제외 질문에 대한 11-15 답변](LMS_QA_BOARD_20261117.md#train-gold)을 확인했다. 교수님은 선택을 학생에게 맡기되 train 정답 상품도 test 정답이 될 수 있다고 명시했다. 위 미발송 문의 절은 당시 이력이며, 이 주제를 현재 미답변으로 분류하지 않는다.

## 추가 답변: 문서 없는 체크포인트와 로컬 생성 LLM (2026-12-11)

다른 학생의 게시글 "Eligibility for using certain pre-trained models"(2026-12-11 11:05)에 달린 답변이다. 사용자가 2026-12-18에 LMS 화면의 글을 붙여 넣었다.

질문 요지:

1. `BAAI/bge-reranker-base`: 모델 카드가 학습 자료를 "multilingual pair data"라고만 적고 데이터셋 이름을 밝히지 않는다.
2. `Qwen/Qwen3-Embedding-0.6B`: 보고서에 합성 쌍과 지도 학습 자료가 언급되지만 전체 데이터셋 목록을 찾을 수 없다.
3. `Qwen/Qwen3-30B-A3B`: 생성 LLM을 본인 GPU에서 로컬로 돌려 상위 20개 후보를 재정렬하는 것. 리뷰 텍스트가 입력에 들어간다. API 호출은 없다.

### 답변 원문 (강성구, 2026-12-11 11:31)

> 1 and 2. As previously announced, our policy is clear: use only models with publicly available training-data documentation sufficient to verify compliance with the project rules. If you cannot find sufficient evidence for a model, you must not use it.
>
> 3. Good question. Under our project rules, GPT-4o mini is the only permitted LLM. This restriction ensures that all students work under the same conditions. You may not use a local generative LLM, even if you run it entirely on your own GPU.
>
> Thanks.

### 확정 사항

- 학습 자료 문서로 규정 준수를 확인할 수 없는 체크포인트는 쓸 수 없다(기존 기준의 재확인).
- **로컬에서 돌리는 생성 LLM은 쓸 수 없다.** 허용된 LLM은 GPT-4o mini뿐이고, 본인 GPU에서만 돌려도 마찬가지다.

## 추가 답변: all-mpnet-base-v2 (2026-12-14)

다른 학생의 게시글 "Pretrained model compliance check — sentence-transformers/all-mpnet-base-v2"(2026-12-14 13:15)에 달린 답변이다. 사용자가 2026-12-18에 붙여 넣었다.

질문 요지: 모델 카드에 따르면 기반 모델 `microsoft/mpnet-base`는 BookCorpus와 Wikipedia로 사전학습됐고, sentence-transformers가 이름이 공개된 약 30개 데이터셋(Reddit, S2ORC, WikiAnswers, PAQ, Stack Exchange, MS MARCO, SQuAD, Natural Questions, TriviaQA, NLI, SPECTER 등)으로 미세조정했다. 질문자는 목록에 Amazon 상품·리뷰 자료가 없다고 적었다.

### 답변 원문 (강성구, 2026-12-14 14:47)

> It looks like you've already checked the datasets used for fine-tuning.
>
> According to our policy, you may use the model if the fine-tuning datasets (listed in its official model card, accompanying paper, etc) do not include Amazon data.

### 확정 사항

- 미세조정 자료가 공식 모델 카드나 논문에 나열돼 있고 그 안에 Amazon 자료가 없으면 쓸 수 있다.
- 이 답변은 조건을 말한 것이다. `all-mpnet-base-v2`의 목록에 Amazon 자료가 없다는 것은 질문자의 서술이고, 이 프로젝트의 대조 결과는 [05](plan/05_models.md) 끝 절에 있다. 카드의 표에는 Amazon 자료가 없지만 저장소의 학습 설정 파일에는 Amazon QA 2,448,839쌍이 있어 쓰지 않는다(2026-12-18).
