# 데이터 증강 API 사용에 대한 교수님 답변 · 2026-11-15

## 출처

- LMS 게시글: [Clarification on API Usage for Data Augmentation](https://mylms.korea.ac.kr/learningx/lti/learningx_board/boards/68498/posts/462952)
- 질문자: 한동민. 게시: 2026-11-13 14:26.
- 답변자: 강성구 교수님. 작성: 2026-11-15 16:56, 수정: 2026-11-15 16:57 (KST).
- 최초 근거: 사용자가 2026-11-15 채팅에 제공한 게시글·댓글 원문. **2026-11-17 LMS에 직접 접속해 질문·답변·시각이 일치함을 확인**하고 게시글 고유 URL을 추가했다. [게시판 전체 기록](LMS_QA_BOARD_20261117.md).
- 내부 URL이 직접 열리지 않으면 [LMS Board](https://mylms.korea.ac.kr/courses/100726/external_tools/5) → Q&A 게시판에서 제목으로 찾는다.
- 아래 원문은 게시판 UI를 제외하고 문단·번호를 Markdown으로 정리했다. 과거 문의 초안과 달리 실제 게시 및 답변이 확인된 내용이다.

## 게시한 질문 원문

Good morning Professor,

Page 6 mentions data augmentation as a training strategy, while the LLM policy permits “code-related usage” of GPT-4o mini. Could you clarify the following?

1. Using only the provided product metadata as input, may we use GPT-4o mini to generate **(a) search keywords or alternative expressions** and **(b) synthetic reviews paired with product IDs for training**?
2. For (a) and (b), may the generated content include related expressions or plausible usage scenarios inferred from the metadata, rather than only explicitly stated facts?
3. If multiple products are included in one API request, does it count as one call toward the 1,000-call limit?
4. May we also use GPT-4o mini to suggest augmentation methods and generate code to apply them locally?

Thank you.

## 교수님 답변 원문

> 1. Yes, both are allowed using the provided product metadata. Do not send provided review text, including summaries or rewritten excerpts, to external LLM APIs.
>
> 2. Yes, related expressions and plausible scenarios inferred from the metadata are allowed.
>
> 3. Yes, one API request counts as one call, even if it includes multiple products. Submit the required prompts, outputs, and total call count.
>
> 4. As repeatedly explained during the tutorial session, you are free to use coding agents (e.g., Claude or Codex), provided you **fully understand and take responsibility** for your work. Coding assistance is separate from the API-call limit.

## 확정된 규정

| 항목 | 답변에 따른 기준 |
|---|---|
| 상품별 검색 키워드·대체 표현 생성 | 제공된 상품 정보를 사용하면 허용 |
| 합성 리뷰 생성 후 상품 ID와 연결해 학습 | 제공된 상품 정보를 사용하면 허용 |
| 관련 표현·가능한 사용 상황 추론 | 상품 정보에서 추론하는 범위에서 허용 |
| 여러 상품을 한 요청으로 처리 | API 요청 1개 = 호출 1회. 전체 1,000회 한도 유지 |
| 제출 증빙 | 필요한 프롬프트·출력·총 호출 수 제출 |
| Claude·Codex 등 코딩 에이전트 | 사용 허용. 본인이 완전히 이해하고 책임져야 하며, 코딩 도움은 API 호출 한도와 별개 |
| 제공 리뷰·요약·재작성 발췌본 | 외부 LLM API 전송 금지 유지 |

허용된 상품 정보 기반 생성과, 제공 파일 밖의 데이터를 수집하는 행위를 혼동하지 않는다. 가능한 상황의 추론을 근거 없는 상품 속성·성능이나 실제 사용자 경험을 사실로 주장하는 허가로 확대하지 않는 것은 우리 프로젝트의 운영 기준이다. 사전학습 체크포인트 자격은 [별도 LMS 답변](LMS_QA_PRETRAINED_MODELS_20261106.md)을 계속 따른다.

## 기존 계획에 미치는 영향

- 현재 준비된 경로(2026-12-11 정리로 지운 문서 `API_RUNBOOK_20261111.md`)는 **검색 표현 보강 (a)**다. 상품 50,000개를 요청당 200개로 묶으면 본 생성 250회이며, 시험 최대 12회와 복구 20회를 포함한 예산은 282회다. 묶음당 1회 계산은 이제 확정됐지만, 200개 묶음의 응답 안정성·실제 비용·성능 효과는 아직 측정 전이다.
- 권장 순서는 시험 호출로 형식·누락·품질 확인 → 검색 표현 생성·캐시 → 기존 U50과 같은 후보·fold에서 CPU 특징 비교다. 기존 CE 점수를 재사용한다. 이번 정리는 실행 지시가 아니다.
- **합성 리뷰 (b)**는 규정상 가능해졌지만 기존 250회 코드·예산에 포함되지 않는다. 생성 길이·규모·사용 방법·평가·추가 호출 예산을 별도로 설계한다. 500회나 (a)+(b) 750회는 확정 예산이 아니다.
- Claude·Codex 코딩 도움을 과제의 1,000회 장부에 합산할 필요가 없다. 이해·검토·책임 의무는 남는다.
- 실패·시간 초과도 1회로 세는 기존 장부는 보수적인 운영 기준으로 유지한다. 교수님이 실패 요청의 계산을 별도로 명시한 것으로 기록하지 않는다.

## 기록 당시 실행 상태와 답변 범위 (2026-11-15)

- 이번 작업은 문서 정리만 했다. API 호출·GPU 실행·제출·GitHub push 없음.
- 로컬 계획의 `sending.enabled`는 `false`이며 `llm_calls/calls.jsonl`은 없다. 기존 기록상 호출 0회이며, 저장소 밖의 별도 사용까지 감사한 것은 아니다.
- `experiments/api_enrichment.json`의 TA 대기 상태 설명은 준비 당시 문구로 남아 있다. 실제 실행을 준비할 때 상태 설명을 최신화하되, 이번에는 설정·프롬프트·예산·전송 스위치를 수정하지 않았다.
- 이 답변은 train 정답 상품을 test 후보에서 제외하는 문제, 과거 리뷰 도구 출력 노출의 처리, $1의 별도 한도 여부를 다루지 않는다. train 정답 상품 문제는 **11-17 직접 확인한 [별도 11-15 답변](LMS_QA_BOARD_20261117.md#train-gold)**으로 보완됐다. 선택은 학생에게 맡겼지만 train 정답 상품도 test 정답이 될 수 있다. 나머지 두 사항은 이번에 확인한 Q&A에도 별도 답변이 없다.
