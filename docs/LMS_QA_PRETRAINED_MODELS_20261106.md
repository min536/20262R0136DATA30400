# 사전학습 모델 사용 범위에 대한 LMS 답변

2026-11-06 10:33, 강성구 교수님. [Question for the allowed usage of public pretrained models](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/453989).

## 답변 원문

> Good morning.
>
> 1. Other PLMs, including RoBERTa, DistilBERT, and MiniLM, may be used if the specific checkpoint satisfies the requirements below. The same criteria apply to BERT. A model family name alone does not determine whether a checkpoint is allowed.
>
> 2. Please check which datasets were used to train the checkpoint and for what objectives. Using Amazon data for general language-model pretraining objectives, such as masked language modeling (MLM), is acceptable. However, public checkpoints trained on Amazon data for downstream tasks, such as QA or retrieval, are not allowed. For example, using Amazon-QA pairs to learn question–answer retrieval falls under this restriction, even when those pairs are only part of a larger mixed dataset. Eligibility depends on the actual training data and objectives, regardless of whether the model documentation calls the training stage “pretraining” or “fine-tuning.”
>
> 3. Please cite the official model card or training documentation for the exact checkpoint you intend to use. A model card is sufficient if it clearly identifies the relevant training datasets and objectives. If the information is unclear, please share the checkpoint link and available documentation so we can clarify its eligibility.

## 프로젝트에 적용할 기준

- BERT를 포함한 모든 후보는 실제 사용할 체크포인트의 학습 데이터와 학습 목적을 기준으로 판단한다. ELECTRA 등 새 후보도 실행 전에 정확한 모델 ID와 리비전을 기록하고 공식 모델 카드나 학습 문서에서 근거를 확인한다. 이 답변으로 특정 ELECTRA 체크포인트의 허용 여부가 확정된 것은 아니다.
- Amazon 데이터를 일반 언어모델 사전학습(예: MLM)에 사용한 체크포인트는 허용된다. Amazon 데이터로 QA나 검색 같은 다운스트림 과제를 학습한 공개 체크포인트는 금지된다. 혼합 데이터의 일부여도 동일하며 학습 단계의 명칭과 무관하다.
- 공식 모델 카드에 학습 데이터와 목적이 명시돼 있으면 그 문서를 인용한다. 근거가 불명확하면 체크포인트 링크와 확보한 문서를 함께 제시해 문의한다.

## 남은 문의 (2026-11-10, 미발송)

1. 리뷰를 전송하지 않고 제공된 상품 제목·특징·설명만 GPT-4o mini로 보강해도 되는지, 여러 상품을 한 요청에 묶으면 호출 1회로 계산하는지.
2. Claude·Codex의 코드 작성 보조도 ‘GPT-4o mini만 허용, 총 1,000회’ 제한에 포함되는지.

이 댓글은 공개 사전학습 체크포인트의 사용 범위를 설명하며 위 두 질문에는 답하지 않는다. 학습 정답 상품을 테스트 후보에서 제외하는 방식은 사용하지 않으며, 현재 문의에서도 제외한다.
