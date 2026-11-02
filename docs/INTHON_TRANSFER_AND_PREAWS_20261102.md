# 인톤 기록의 적용 가능성과 AWS 전 준비

확인일: 2026-11-02. 인톤 원본은 읽기만 했으며 현재 빅데이터 과제의 규정·데이터·평가 기준을 우선했다. 인톤 전용 장비 규칙·데이터·학습된 모델·정답·GPU 조작 도구를 가져오지 않았다.

## 실제 기록에서 가져온 판단

| 근거 | 실제 관측과 한계 | 이번 과제에 적용 |
|---|---|---|
| 인톤 조건부 모델 재현 보고서 | T4 특징 준비 692.20초, 두 head 학습 루프 2.53초/2.45초. 이 workload의 기록이며 BERT/L4 속도 예측이 아님 | 토큰화는 Mac에서 완료하고 인코더 특징을 content hash로 재사용. 같은 forward에서 mean/CLS를 함께 저장. 학습률 두 개는 같은 특징 사용 |
| 11월 1일 종료 방법론 | 로컬 100%가 영상 제거·다른 영상에서도 유지된 shortcut, 원본 그룹이 분할 양쪽에 들어간 오류 발견 | 상품 단위 분할·전체 50,000 후보 유지·중복 감사·질의/예측 대응 교란 검사. 높은 proxy 점수를 의미 이해 증명으로 부르지 않음 |
| 조건부 조합 결과 | V1 356→364개지만 추가 417개에서는 227→215개로 회귀해 HOLD | BM25+dense RRF는 선택적 비교로만 준비. DEV의 한 번 상승으로 최종 채택하지 않음. GPU 방법 실제 결과는 아직 없음 |
| Cranfield 검색 리허설 | DEV에서 BM25가 TF-IDF보다 소폭 좋아도 독립 확인 주지표는 하락. 전체 corpus 유지·ID 의미 대조가 핵심 | 이번 과제의 주지표 Recall@10 고정. 기존 4,000건은 재사용 선택 DEV로 명시. Cranfield 데이터/지표/IDF 변형을 가져오지 않음 |
| 실험 운영·재개 기록 | 전체 optimizer update 시간·노출 수·원래 마감을 구분하고 checkpoint pointer를 마지막에 원자적으로 갱신 | 토큰 예산·배치·optimizer step·실제 microbatch를 구분. 세대별 checkpoint→해시→pointer, 모델/optimizer/scheduler/AMP/RNG/cursor 복원, 샤드 재개, 고정 세션 마감 |

인톤의 30층 시간 모델·영상 증강·생성 데이터·산술 curriculum·특정 optimizer의 관측을 상품 검색의 개선 근거로 사용하지 않는다. 모델 깊이나 Muon이 일반적으로 좋았다는 결론도 기록이 지지하지 않는다. 여기서는 원래 BERT와 AdamW부터 비교한다.

## 이번에 실제로 끝낸 CPU 확인

- 10월 BM25 소스 스냅샷을 별도 경로에 풀고 새 프로세스로 재검증했다. 기존 검증/테스트 CSV 전체가 다시 일치했다.
- 모든 39,858개 질의와 199,290개 리뷰를 로컬에서 점검했다. 빈 리뷰·같은 질의 내 정규화 중복은 0, 학습/검증 간 동일 정규화 리뷰는 0, 학습/테스트 간 1개였다. 이 1개는 일반 문장 중복일 수도 있으므로 정답 누수나 같은 상품이라고 단정하지 않았고 삭제하지 않았다.
- 상품 메타데이터 전체의 정규화 완전중복은 0개다. 결측 필드는 기존 규칙대로 보존했다.
- 단어 토큰 기준 리뷰 묶음 중앙값은 학습 294/검증 298/테스트 302개다. 실제 BERT WordPiece 기준 상품 중앙값은 269개, 개별 리뷰 중앙값은 61개다. 상품 41,801/50,000개가 본문 126토큰을 넘고 26,788개는 254토큰을 넘는다. 따라서 균등 5개 리뷰/단순 앞부분, 128/256토큰을 별도 가설로 준비했다.
- 질의-예측 대응을 무작위로 섞은 대조 Recall@10은 2/4,000=0.05%, 정상은 728/4,000=18.20%였다. 대응 관계 대조이며 의미 이해·독립 성능의 증명은 아니다.
- 고정한 BM25 네 설정의 재사용 DEV Recall@10: `(1.2,.75)=18.20%`, `(1.8,.75)=19.825%`, `(1.2,.25)=11.375%`, `(1.8,.25)=12.125%`. 원래 baseline은 교체하지 않았다. 이 비교는 DEV 탐색이며 Kaggle/독립 confirmation 결과가 아니다.
- 원래 BM25의 후보 100개 안 정답 포함률은 47.275%다. 그 후보만 재정렬하는 방법의 해당 DEV 상한이며, 전체 catalog dense 검색이나 두 검색의 후보 합집합과 구분해야 한다.
- 모든 학습 16,000건의 정답/고난도 음성 쌍과 전체 39,858건의 BM25 top100을 미리 만들었다. 음성은 해당 질의의 정답 상품 ID만 제외하며, 검증 라벨을 이용해 점수나 음성 분포를 조정하지 않는다.
- 실제 고정 BERT 가중치로 CPU 두 행 forward를 실행해 768차원 유한 mean/CLS 출력을 확인했다. 전체 신경 검색 점수를 측정한 것은 아니다.

## 준비한 코드와 실행 묶음

`configs/aws_experiments.json`의 core는 balanced128 인코딩, 같은 출력의 mean/CLS 비교, 특징 재사용 projection 2개 학습률, 실제 BERT 마지막 2개 층 contrastive ranking 파인튜닝이다. optional은 concat128, balanced256, 마지막 4개 층 파인튜닝이다. 모든 설정을 무조건 실행하는 전면 grid 대신 필수 비교와 확장을 나누었다.

토큰화는 세 입력안을 이미 CPU에서 만들었다. same-token catalog는 리뷰 packing만 바뀌어도 다시 인코딩하지 않는다. fine-tuning 후에는 평가/제출에 필요한 검증+테스트 질의만 인코딩해 학습 전용 16,000건의 추가 인코딩을 생략한다. 순차 실행하므로 여러 학습이 같은 GPU 메모리를 다투지 않는다. source/config/input이 바뀐 cache와 checkpoint는 거부한다.

추론은 8,192 padded-token·최대 128행 제한에서 길이별 배치를 만들고, OOM이면 해당 배치를 나눈다. 학습은 optimizer당 32행을 시도하고 forward/backward OOM에만 microbatch를 줄여 재시도한다. 실제 microbatch는 저장되며 in-batch negative 모집단이 달라질 수 있음을 기록한다. 이 설정은 GPU 최대 처리량이나 24GB 적합성을 실측한 결과가 아니다.

학습·샤드가 끝난 작업은 해시로 확인하고 건너뛴다. 중간 실패는 이전 checkpoint/샤드에서 재개한다. 기본 세션 예산 2시간과 마지막 10분 예비는 임의의 남은 AWS 크레딧 추정이 아니라 명시한 실행 상한이다. 재개로 마감을 초기화하지 않으며 별도 `--new-session`으로만 새 예산을 기록한다. 외부 AWS 시작/중지 API는 없다.

## 데이터·모델의 경계

BERT 모델 카드는 BookCorpus·영문 Wikipedia 사전학습을 명시한 원본 MLM checkpoint다. 모델 ID와 immutable revision, 파일 SHA를 보존했다. 다른 대회에서 fine-tuning한 MPNet/SigLIP/DINOv2나 인톤의 데이터/정답은 사용하지 않는다. 자료: https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/README.md

토큰 ID는 원문으로 복원 가능한 비공개 자료다. 공개 소스 ZIP과 리뷰 유래 자료를 포함한 private AWS 묶음은 별개다. 토큰/원문/요약은 대화·외부 LLM·공개 GitHub에 넣지 않는다. 모델 Hub에는 모델 파일 요청만 보냈다. AWS에 보낼 파일은 로컬에 준비했고 실제 전송·인스턴스 시작은 하지 않았다.

## 남은 실제 장비 확인

CUDA AMP, 실제 최대 메모리/배치 처리량, GPU 재개 동등성, 전체 BERT 학습/검색 점수, Kaggle 결과는 미확인이다. CPU 작은 BERT의 연속/중단 후 재개 동등성과 실제 원본 BERT 두 행 forward를 이 범위로 확대하지 않는다. AWS 시작 후 첫 소규모 실행에서 현재 환경·CUDA·처리량을 확인한 뒤 core를 실행한다.

범용 EDA CLI는 이 60MB nested JSON에 16MiB 파싱 제한으로 중단했다. 그 결과를 전체 감사로 쓰지 않았고, 별도 task adapter가 공식 파일 전체를 읽어 위 통계를 계산했다.

## 읽은 인톤 근거

- `/Users/handongmin/Desktop/INTHON/00_RECORDS/github_closeout/docs/contest-2026/closeout-20261101/METHODOLOGY.md`
- `/Users/handongmin/Desktop/INTHON/00_RECORDS/github_closeout/docs/contest-2026/closeout-20261101/RESULTS.md`
- `/Users/handongmin/Desktop/INTHON/00_RECORDS/github_closeout/docs/contest-2026/closeout-20261101/evidence/conditional_ensemble/REPORT.md`
- `/Users/handongmin/Desktop/INTHON/inthon-2026/docs/CRANFIELD_RETRIEVAL_REHEARSAL_20261030.md`
- `/Users/handongmin/Desktop/INTHON/inthon-2026/docs/EXPERIMENT_OPS.md`
- `/Users/handongmin/Desktop/INTHON/inthon-2026/docs/EXPERIMENT_CONTROL.md`

상세 통계·후보·토큰 캐시는 `prepared/`에, 검증 기록은 `runs/preaws_20261102/`에 보존했다. 인톤 소스/데이터는 읽기 전용으로 유지했다.

## 최종 로컬 검증 범위

- 신경 환경: 테스트 60개 통과. 작은 BERT의 모델/optimizer/scheduler/AMP state/RNG/cursor 전체가 연속 학습과 재개 학습에서 일치했다.
- CPU 전용 환경: 신경 의존성이 필요한 9개는 건너뛰며 나머지를 검사한다. 실제 GPU 경로 통과로 해석하지 않는다.
- 정제된 토큰 캐시 `prepared/tokens_20261102_clean`은 HTML/VIDEOID 제거·NFKC를 적용하면서 구두점은 유지한다. 캐시 identity는 전처리 버전과 실제 토큰 파일 SHA까지 포함한다. 이전 토큰 캐시도 보존했다.
- core/optional 실행 목록을 dry-run으로 생성했고 CUDA가 없는 환경에서 본 큐 실행이 시작 전에 거부되는 것을 확인했다.
