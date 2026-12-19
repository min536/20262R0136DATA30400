# LMS Q&A 게시판 전체 기록 · 2026-11-17 확인

## 확인 범위와 출처

- 과목: 262R 빅데이터분석(영강), 00분반. LMS course ID `100726`, Q&A board ID `68498`.
- 확인일: **2026-11-17, 약 14:55 KST**. 로그인된 Chrome에서 전체 목록과 모든 게시글·댓글을 직접 열어 확인했다.
- 범위: 검색어 없음, 미확인 글·북마크 필터 해제, 목록 1페이지의 **게시글 5개·댓글 6개**. 댓글은 교수님 답변 5개와 질문자 감사 댓글 1개다.
- 최신 게시글 작성일은 11-14 12:27, 확인한 최신 답변 작성일은 11-15 17:06이다. 아래 날짜는 LMS 표시 기준(KST)이다.
- [LMS Board 진입](https://mylms.korea.ac.kr/courses/100726/external_tools/5) → **Q&A 게시판**. 각 글의 내부 URL도 보존했다. 내부 URL을 주소창에 직접 열면 `Not found`가 표시될 수 있으므로, 이때는 Board에서 제목으로 찾는다.
- 질문·답변 원문에서 UI, 조회 수, 학번 표시를 제외하고 공백·문단·목록·수식 표기만 Markdown으로 정리했다. 질문자의 모델 문서 해석은 질문 원문이며, 이번에 외부 모델 문서를 다시 검증한 결과가 아니다.

## 프로젝트에 반영할 핵심

| 주제 | 교수님 답변 | 프로젝트 반영 |
|---|---|---|
| train 정답 상품 제외·감점 | 선택은 학생에게 맡기지만 **train 정답 상품도 test 정답이 될 수 있음** | test 정답이 나머지 30,000개에만 있다는 가정을 폐기. 기존 전체 50,000개 카탈로그 유지 |
| 상품 정보 기반 API 증강 | 검색 표현·합성 리뷰와 상품 정보에서 추론한 관련 표현·가능한 상황 허용 | 기존 증강 설계 가능. 허용 답변과 실제 실행 결정은 구분 |
| API 호출 계산·증빙 | 여러 상품을 묶어도 요청 1개 = 호출 1회. 프롬프트·출력·총 호출 수 제출 | 기존 요청 단위 장부 유지 |
| Claude·Codex 코딩 도움 | 허용, API 호출 한도와 별개. 본인의 완전한 이해·책임 필요 | 개발 보조를 1,000회에 합산하지 않음 |
| 제공 리뷰 전송 | 원문·요약·재작성 발췌본을 외부 LLM API로 보내면 안 됨 | 전송 경계 유지 |
| 공개 사전학습 모델 | 정확한 체크포인트의 공개 학습 데이터·목적으로 적격성 검증 필요 | Amazon 일반 LM 사전학습과 Amazon QA·검색 학습을 구분. `e5-base-v2` 사용 불가 |
| Lecture 11 슬라이드 20 | 해당 내적은 **0.32**, 최종 점수 **1.54**는 그대로. 슬라이드 수정 완료 | 강의 정오표로 보존. 로컬 강의 PDF의 교체 여부는 이번 작업에서 확인하지 않음 |

**평가 해석:** 로컬 train 16,000 / DEV 4,000의 정답 상품이 서로 겹치지 않는다는 기존 집계와, 실제 train / test의 겹침 가능성은 별개다. DEV에서 train 상품 제외·감점이 좋아져도 그 효과를 test로 그대로 옮길 수 없다. 교수님은 실제 test의 겹치는 상품 수나 비율을 공개하지 않았다. 제외·감점을 규정상 금지했다고 기록하지 않으며, 전체 카탈로그 유지는 현재 프로젝트의 선택이다.

## 게시글 목록

| 번호 | 제목 | 질문 작성 | 교수님 답변 작성 / 수정 | 댓글 수 |
|---|---|---|---|---:|
| 5 | [Lecture 11 계산 정정](#lecture-11) | 11-14 12:27 | 11-15 17:06 / 수정 표시 없음 | 1 |
| 4 | [API 증강 허용 범위](#api-augmentation) | 11-13 14:26 | 11-15 16:56 / 16:57 | 1 |
| 3 | [train 정답 상품 제외](#train-gold) | 11-13 13:00 | 11-15 16:47 / 수정 표시 없음 | 1 |
| 2 | [e5-base-v2 적격성](#e5-base-v2) | 11-12 23:49 | 11-12 23:59 / 11-13 00:08 | 2 |
| 1 | [공개 사전학습 모델 기준](#pretrained-models) | 11-06 08:37 | 11-06 10:33 / 수정 표시 없음 | 1 |

<a id="lecture-11"></a>

## 5. Lecture 11 계산 정정

- 제목: **[Lecture 11] Typo on slide 20 (Late interaction: exercise): 0.24 should be 0.32**
- [게시글 내부 URL](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/463359)
- 질문: 2026-11-14 12:27. 답변: 강성구 교수님, 2026-11-15 17:06.

### 질문 원문

> Hello, Professor Kang.
>
> I think there is a small arithmetic typo on slide 20 ("Late interaction: exercise") of the Lecture 11 slides. The slide lists the inner product between the second query vector and the fourth document vector as
>
> $e_{q_2}^{\top} e_{d_4} = 0.2(0.8) + 0.8(0.2) = 0.24$
>
> but 0.2 × 0.8 = 0.16 and 0.8 × 0.2 = 0.16, so the sum is 0.32, not 0.24.
>
> This does not change the final answer. For q₂, the maximum over the document tokens is still 0.80 (from d₂), so
>
> $score(q,d) = 0.74 + 0.80 = 1.54$
>
> as shown on the slide.
>
> I checked the other seven inner products on the slide (0.66, 0.45, 0.15, 0.74, 0.38, 0.80, 0.50), and they were all correct.
>
> Could you confirm whether 0.32 is the intended value?
>
> Thank you.

### 교수님 답변 원문

> Thank you for pointing out my calculation error. You are correct: only that value changes, and the final score remains unchanged. I have updated the slides.

<a id="api-augmentation"></a>

## 4. API 증강 허용 범위

- 제목: **Clarification on API Usage for Data Augmentation**
- [게시글 내부 URL](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/462952)
- 질문: 한동민, 2026-11-13 14:26.
- 답변: 강성구 교수님, 2026-11-15 16:56 작성, 16:57 수정.
- 기존 상세 기록: [API 증강 답변과 계획 영향](LMS_QA_API_AUGMENTATION_20261115.md). 기존에 사용자 제공 원문으로 보존한 답변과 일치한다.

### 질문 원문

> Good morning Professor,
>
> Page 6 mentions data augmentation as a training strategy, while the LLM policy permits “code-related usage” of GPT-4o mini. Could you clarify the following?
>
> 1. Using only the provided product metadata as input, may we use GPT-4o mini to generate **(a) search keywords or alternative expressions** and **(b) synthetic reviews paired with product IDs for training**?
> 2. For (a) and (b), may the generated content include related expressions or plausible usage scenarios inferred from the metadata, rather than only explicitly stated facts?
> 3. If multiple products are included in one API request, does it count as one call toward the 1,000-call limit?
> 4. May we also use GPT-4o mini to suggest augmentation methods and generate code to apply them locally?
>
> Thank you.

### 교수님 답변 원문

> 1. Yes, both are allowed using the provided product metadata. Do not send provided review text, including summaries or rewritten excerpts, to external LLM APIs.
>
> 2. Yes, related expressions and plausible scenarios inferred from the metadata are allowed.
>
> 3. Yes, one API request counts as one call, even if it includes multiple products. Submit the required prompts, outputs, and total call count.
>
> 4. As repeatedly explained during the tutorial session, you are free to use coding agents (e.g., Claude or Codex), provided you **fully understand and take responsibility** for your work. Coding assistance is separate from the API-call limit.

<a id="train-gold"></a>

## 3. train 정답 상품 제외

- 제목: **Can training gold items be excluded from the candidates for test queries?**
- [게시글 내부 URL](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/462898)
- 질문: 2026-11-13 13:00 작성, 19:39 수정.
- 답변: 강성구 교수님, 2026-11-15 16:47. 수정 표시 없음.

### 질문 원문

> In train_gold.json, every training query has a different gold item. If test queries never share a gold item with training queries, these items could not be correct answers for the test set.
>
> Is it allowed to remove the training gold items from the candidates for the test queries, or to lower their scores? This would use only the training labels, not any test information. Thank you.

### 교수님 답변 원문

> It’s up to you. However, training gold items can still be correct answers to test queries. Thanks.

### 해석과 기존 기록 정정

- 제외·감점의 선택은 학생에게 맡겼다. **제외를 금지했다는 답변이 아니다.**
- 다만 **train 정답 상품도 test 정답이 될 수 있다**고 명시했다. “test 정답은 train 정답 20,000개 밖의 30,000개에만 있다”는 가정에는 근거가 없다.
- 기존 `TA 확인 전 미사용`은 현재 답변 상태를 설명하지 못하므로, 정책·현재 상태·연구 흐름·실험 목록을 **답변 확인, 비중첩 가정 미사용**으로 갱신했다.
- 기존 전체 50,000개 카탈로그를 유지한다. 실제 겹침 수나 성능 효과를 알아내는 실험·LB 제출은 이번에 하지 않았다.

<a id="e5-base-v2"></a>

## 2. e5-base-v2 적격성

- 제목: **Eligibility of Model: e5-base-v2 (training data unclear)**
- [게시글 내부 URL](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/462640)
- 질문: 2026-11-12 23:49.
- 답변: 강성구 교수님, 2026-11-12 23:59 작성, 2026-11-13 00:08 수정.
- 기존 상세 기록: [사전학습 모델 사용 범위](LMS_QA_PRETRAINED_MODELS_20261106.md). 기존에 사용자 제공 원문으로 보존한 답변과 일치한다.

### 질문 원문

> Good evening,
>
> Since the training data for this checkpoint is unclear, I am sharing the link of documentation for clarification: intfloat/e5-base-v2 ([https://huggingface.co/intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2)).
>
> - Its model card does not list any training data. It only refers to the E5 paper ([https://arxiv.org/abs/2212.03533](https://arxiv.org/abs/2212.03533)).
> - The paper describes the v1 models, and its training data includes no Amazon dataset.
> - For v2, the author says it was "pre-trained on larger quantity and more diverse text pair datasets", but does not name them ([https://huggingface.co/intfloat/e5-base-v2/discussions/1](https://huggingface.co/intfloat/e5-base-v2/discussions/1)).
> - Without fine-tuning, v2 scores much higher than v1 on a held-out part of our training set
>
> Is e5-base-v2 allowed?
>
> Thank you.

### 교수님 답변 원문

> As previously announced, our policy is clear: use only models with publicly available training-data documentation sufficient to verify compliance with the project rules. If this cannot be verified, the model must not be used.
>
> Therefore, this model must not be used. Thanks.

### 질문자 후속 댓글

2026-11-13 00:43:

> Thank you for the clarification.

<a id="pretrained-models"></a>

## 1. 공개 사전학습 모델 기준

- 제목: **Question for the allowed usage of public pretrained models**
- [게시글 내부 URL](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/453989)
- 질문: 2026-11-06 08:37. 답변: 강성구 교수님, 2026-11-06 10:33.
- 기존 [사전학습 모델 사용 범위](LMS_QA_PRETRAINED_MODELS_20261106.md)의 답변과 일치한다. 긴 2번 답변의 중간 부분은 화면에서도 대조했다.

### 질문 원문

> Tutorial slide p.13 says that public pretrained models (other than BERT) must not be fine-tuned on Amazon data.
>
> (1) Is the BERT exemption limited to `bert-base-uncased`, or does it cover other BERT-family encoders (RoBERTa, DistilBERT, MiniLM)?
>
> (2) Some general-purpose sentence-embedding models (e.g., sentence-transformers all-*/multi-qa-*) list Amazon-derived pairs as part of a large mixed pre-training corpus. Does this count as "fine-tuned on Amazon product data"? Is citing the model card enough as verification?

### 교수님 답변 원문

> Good morning.
>
> 1. Other PLMs, including RoBERTa, DistilBERT, and MiniLM, may be used if the specific checkpoint satisfies the requirements below. The same criteria apply to BERT. A model family name alone does not determine whether a checkpoint is allowed.
>
> 2. Please check which datasets were used to train the checkpoint and for what objectives. Using Amazon data for general language-model pretraining objectives, such as masked language modeling (MLM), is acceptable. However, public checkpoints trained on Amazon data for downstream tasks, such as QA or retrieval, are not allowed. For example, using Amazon-QA pairs to learn question–answer retrieval falls under this restriction, even when those pairs are only part of a larger mixed dataset. Eligibility depends on the actual training data and objectives, regardless of whether the model documentation calls the training stage “pretraining” or “fine-tuning.”
>
> 3. Please cite the official model card or training documentation for the exact checkpoint you intend to use. A model card is sufficient if it clearly identifies the relevant training datasets and objectives. If the information is unclear, please share the checkpoint link and available documentation so we can clarify its eligibility.

## 이번 갱신의 범위

- 5개 게시글의 질문·답변·후속 댓글과 출처, 작성·수정 시각을 보존했다.
- 기존 모델·API 답변 문서에 직접 확인 날짜와 게시글 URL을 추가했다.
- train 정답 상품 제외에 대한 과거 `TA 확인 전` 설명을 현재 문서에서 정정했다. 날짜가 붙은 과거 초안·실험 기록은 이력으로 보존한다.
- LMS 게시·수정, 코드·설정 변경, API 호출, 학습·채점, Kaggle 제출, Git commit·push는 하지 않았다.
