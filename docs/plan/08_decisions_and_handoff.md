# 08. 대화에서 확정한 결정과 다음 작업 인계

> 2026-11-10 정리 메모: 11-04–05 시점의 합의와 전달물 기록이다. 7절 "다음 실행 순서"의 1–4번은 11-05–07에 끝났다. 지금 남은 일은 [현재 상태](02_current_status.md), 다음 실험 후보는 [다음 방향](../NEXT_DIRECTIONS_20261110.md)에 있다. 1–6절의 합의와 해시는 그대로 유효한 기록이다.

정리일: 2026-11-04. 10월 28일~11월 2일 사용자 대화, 보존된 실행 기록, 11월 4일 Claude의 계획 문서를 대조했다. 채팅 전문 대신 재현·실험 선택에 필요한 합의와 근거를 남긴다. 이번 작업은 문서·집계 증거 정리와 GitHub 반영이다.

## 1. 진행 방향과 자원

| 합의 | 적용 |
|---|---|
| AWS 이전에 BM25·기본 코드·데이터 감사·여러 방법 설정을 최대한 끝낸다 | CPU 준비와 검증은 완료 범위를 아래에 명시. 실제 CUDA 점검은 남음 |
| 본격적인 GPU 실험은 수업 AWS를 기본으로 한다 | 지정된 SageMaker notebook·현재 계정 지침을 확인한 뒤 허락받은 범위에서 실행 |
| CSV 채점상의 추론 시간·GPU 메모리 상한을 가정하지 않고 성능 우선으로 준비한다 | 현재 제공 지침은 Kaggle에 CSV를 제출. 모델을 채점 중 실행하는 시간/VRAM 상한을 임의로 부과하지 않음 |
| 깊은 모델·더 넓은 파인튜닝도 검토할 수 있다 | 깊이 자체를 성능 근거로 삼지 않고 같은 DEV·입력·학습 노출과 비용으로 비교 |
| 필요하면 RTX PRO 6000 사용 가능성이 있다 | 가용성·접속은 미확인. 선택 자원으로 기록한 상태 |
| AWS 시간을 배칭·캐시 재사용으로 줄인다 | 토큰 사전 준비, 동일 catalog 특징 공유, mean/CLS 동시 출력, projection 특징 재사용, 체크포인트·샤드 재개 |

Kaggle Notebook 서비스 quota, 실제 장비 메모리·비용·가용 시간, 조교의 재현 가능성은 별도다. 최신 공지 전체를 확인한 무제한 보장이 아니다. 현재 큐의 **2시간/10분 예비는 운영상 기본 세션 예산**이며 Kaggle 추론 제한이나 사용자가 정한 총 학습 상한이 아니다. 더 큰 실험은 적합한 명시 예산을 정한다. 문서 정리만으로 AWS/PRO 6000 접속·실행을 시작하지 않는다.

## 2. 모델·데이터·평가 결정

- 원본 배포본, 기존 BM25 run/CSV, 이전 과제, 인톤 원본은 보존한다. 실행은 새 디렉터리에서 한다.
- seed 42의 상품 단위·카테고리 층화 16,000/4,000 분할을 유지한다. 저장된 `split.json`이 기준이며 전체 50,000 상품을 후보로 평가한다.
- 4,000건은 재사용한 선택 DEV다. DEV에서 고른 파라미터·RRF 가중치를 독립 확인으로 설명하지 않는다. 추후 확인 데이터를 만들면 버전·사용 목적과 학습 포함 여부를 먼저 고정한다.
- 실제 필수 비교는 BM25 / dense / learning-to-rank fine-tuning이며 각 Kaggle Recall@10이 필요하다. 세 방법 모두 최종 모델에 포함할 필요는 없다.
- 모델은 원본 `google-bert/bert-base-uncased`, revision `86b5e0934494bd15c9632b12f734a8a67f723594`. BookCorpus·영문 Wikipedia 원본 사전학습 근거와 자산 해시를 저장했다. 추가 pretrained 모델도 Amazon 상품 fine-tuning 여부를 확인한다.
- BERT는 원래 12층이다. `bert_top2/top4`는 기존 마지막 2/4층 해제다. 새 head·추가 encoder 층·다른 backbone은 별도 후속 후보이며 구현 완료로 간주하지 않는다.
- 리뷰 원문·요약·재작성본·복원 가능한 토큰은 외부 LLM·공개 Git에 보내지 않는다. 개발 보조 정책의 미해결 내용은 [정책 기록](07_policy_compliance.md)을 유지한다.

## 3. 인톤에서 재사용한 것

인톤 프로젝트 로컬의 SKILL.md 10개가 남아 있음을 11월 2일 확인했다. 그중 transfer/experiment/run-ops/error-slices/submit의 공통 실험·검증·재개·인계 절차를 현재 과제에 맞게 사용했다. 원래 스킬 파일의 복사·설치·수정은 하지 않았다.

- 재사용: 한 번 만든 특징 재사용, 그룹 단위 분할, 입력-출력 대응 교란 대조, 실패/오류 구간 기록, 같은 비교 조건, 원자적 checkpoint pointer와 상태 복원.
- 보류·한계: 인톤의 로컬 상승이 추가 데이터에서 회귀한 사례와 입력을 제거해도 고득점인 shortcut 사례를 검증 설계의 근거로 삼았다. 특정 깊이·optimizer가 여기서도 좋아진다는 근거로 삼지 않는다.
- 현재 과제에 가져오지 않은 것: 인톤 데이터·정답·학습된 가중치·증강 산출물·GPU 조작 도구·T4/16GB/추론 시간·대회 운영 일정.

구체 출처와 관측은 [인톤 검토·CPU 준비 보고서](../INTHON_TRANSFER_AND_PREAWS_20261102.md)에 있다. 새 clone에서 외부 인톤 폴더/스킬이 있어야 코드가 실행되는 의존성은 없다.

## 4. 실제 CPU 검증과 경계

| 확인한 것 | 결과 / 한계 |
|---|---|
| 전체 데이터 감사 | 39,858 질의·199,290 리뷰, 빈 리뷰/그룹 내부 정규화 중복 0 |
| 분할 간 동일 정규화 리뷰 | train/val 0, train/test 1. 일반 문장일 수 있어 정답 누수·동일 상품 단정 및 삭제 없음 |
| 길이 점검 | 상품 WordPiece 중앙값 269, 개별 리뷰 61. 상품 41,801개가 본문 126토큰 초과, 26,788개가 254 초과 |
| 대응 교란 대조 | 정상 R@10 728/4,000, 질의-예측 순서 shuffle 2/4,000. 의미 이해 증명은 아님 |
| BM25 추가 4설정 | 18.20 / 19.825 / 11.375 / 12.125%. 네 설정 별도 CPU 재실행·저장 CSV의 hit 수 대조 |
| 후보 제한 상한 | 원래 BM25 top100 R=47.275%. 이 후보만 재정렬하는 경로에 한정 |
| 학습 입력 준비 | train 16,000 positive/hard-negative 쌍, 전체 질의 BM25 top100 |
| 실제 원본 BERT | CPU 2행 forward, mean/CLS 768차원 유한 출력. 전체 dense 점수 아님 |
| 테스트 | 신경 의존성 환경 60 통과, CPU 전용 51 통과·9 skip, 포장 소스 다른 경로 60 통과 |
| 재개 | tiny BERT CPU 연속/재개 전체 상태 일치, 합성 OOM·샤드 재개 검사. 실제 GPU 동등성 아님 |
| 기존 baseline | 보존된 10월 소스 스냅샷으로 전체 validation/test CSV byte 재현 |

위 결과의 날짜는 2026-11-02이며 원래 BM25 최초 실행은 10월 28일이다. 집계 증거는 [preaws_20261102.json](../../experiments/evidence/preaws_20261102.json), 비교표는 [results_log.md](../../experiments/results_log.md)에 있다. **실제 CUDA/AMP 처리량·최대 배치·GPU 재개·전체 신경망 학습/점수·Kaggle 제출은 아직 없다.**

## 5. 배칭·재개 구현을 이어갈 때

- 현재 core: balanced5-128의 mean/CLS, 동결 특징 projection 2개 LR, 실제 BERT 마지막 2층 ranking fine-tuning. optional: concat128, balanced256, 마지막 4층 fine-tuning.
- 토큰 캐시는 전처리 버전·model revision·실제 토큰 파일 SHA로 묶는다. 같은 token catalog는 packing variant가 달라도 특징을 공유한다.
- 추론은 길이별 **8,192 padded-token·최대 128행**, 2,048행 샤드, 동적 패딩이다. OOM이면 배치를 나눈다. 하드웨어 최적값은 실측하지 않았다.
- 학습은 optimizer update당 처음 32행이다. forward/backward OOM 재시도는 partial gradient 제거·RNG 복원 후 microbatch를 줄인다. in-batch negative 범위가 바뀌므로 accumulation만으로 원래 대조 손실과 같다고 주장하지 않는다.
- model/optimizer/scheduler/AMP/RNG/step/실제 microbatch를 세대별 저장하고 해시 후 pointer를 갱신한다. 원래 세션 마감은 resume 시 유지한다. 새 예산은 명시적 `--new-session`으로 기록한다.
- source/config/input이 바뀐 캐시·체크포인트는 거부한다. 문서만 변경한 현재 작업은 실행 코드 지문을 바꾸지 않는다.
- fine-tuned 질의는 val+test 23,858건만 추가 인코딩한다. GPU 결과를 백업한 뒤 전체 test 검색·CSV export는 CPU에서 처리할 수 있다.

## 6. 로컬 전달물

| 경로 | 내용 | GitHub 업로드 |
|---|---|---|
| `prepared/preaws_20261102_ready` | 고정 분할·ID·학습쌍·BM25 후보·감사 | 제외 |
| `prepared/tokens_20261102_clean` | 정제한 3개 WordPiece variant, 가역적 리뷰 유래 자료 | 제외 |
| `caches/bert_base_86b5e093` | 고정 원본 BERT 자산·provenance | 제외 |
| `dist/final_project_preaws_20261102.zip` | 11/02 소스 41파일, 그 이후 문서 정리 전 snapshot | 제외, 최신 소스는 Git |
| `dist/private_aws_inputs_20261102.tar.gz` | 소스+prepared+token+model, 492,629,608 bytes / 74파일 | 비공개 전송용, 제외 |
| `prepared/stage2_s1_20261105` | 위 준비 입력에서 `bm25_top100.npy`·`train_pairs.npy`만 Stage 1 BM25F 후보로 교체. DEV top100 recall 81.275%, train hard negative 15,349/16,000 변경 | 제외 |
| `dist/final_project_stage2_20261105.zip` | Stage 1 코드 포함 소스 59파일, SHA-256 `9b4699a87d418423cc2c125f53f01f830c1742b261e61070784148231c21a9b1` | 제외 |
| **`dist/private_aws_inputs_20261105.tar.gz`** | **Stage 2용 비공개 묶음**: 위 소스 + `stage2_s1_20261105` + 토큰 + 모델, 494,302,165 bytes / 93파일, SHA-256 `0c7a96f88e6ae835ba3ceb0bbef4b18bdc5790f0d12cbcffdc2bd10c12bc6464`, verify 통과 | 비공개 전송용, 제외 |

소스 ZIP SHA-256: `0c21ead58afb33391ec7b01a62fcea1772569e257e9fa0eeac175c35d4be8904`.

private 묶음 SHA-256: `7d0b086b3cc25aad8503759908e92c8db089e594aa93299a5f60b262a1d1c17e`. 전체/개별 파일 해시 검증 기록이 있다. 내용은 `final_project/`와 `aws_inputs/{preparation,tokens,model}/`, `TRANSFER_MANIFEST.json`이다. **현재 GitHub clone에는 이 비공개 입력이 자동 포함되지 않는다.** 기존 묶음은 보존하며 문서 변경 때문에 같은 이름으로 재포장하지 않는다.

### 2026-11-05 Stage 2 입력 결정

- 결정: Stage 2 core 큐는 Stage 1 BM25F 후보로 만든 `stage2_s1_20261105`를 쓴다. LTR의 hard negative가 더 강한 어휘 검색기의 오답이 되고, dense–BM25 융합 비교도 확정한 BM25F(DEV R@10 51.40%)와 하게 된다. 기존 11/02 묶음은 비교·재현용으로 보존한다.
- 확인: 큐 입력 검증(`preparation_binding`) 통과, 토큰 캐시와 질의·상품 순서 일치, `run_aws_queue.sh --dry-run` 통과, 묶음 `verify` 93파일 통과. GPU 실행은 아직 없다.
- AWS에서 할 일 (`/home/ec2-user/SageMaker/`, `conda_pytorch`):

```bash
tar -xzf private_aws_inputs_20261105.tar.gz
cd final_project
python scripts/private_aws_bundle.py verify --archive ../private_aws_inputs_20261105.tar.gz
export HF_HOME=/home/ec2-user/SageMaker/hf PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
python scripts/preflight_aws.py --require-cuda --output aws_preflight.json
PYTHON_BIN=python bash scripts/run_aws_queue.sh --prepared ../aws_inputs/preparation --tokens ../aws_inputs/tokens --model-dir ../aws_inputs/model --output runs/aws_core_20261105
```

  끝나면 `runs/aws_core_20261105`를 백업하고 노트북을 `Stopped`로 확인한다. test CSV 생성은 로컬 CPU에서 `reviewmatch.export_predictions`로 한다.

## 7. 다음 실행 순서

1. [현재 상태](02_current_status.md), [AWS 인계](../AWS_HANDOFF.md), 최신 수업 공지와 실제 계정 잔여 자원을 확인한다.
2. core/optional·실제 세션 예산을 정하고 승인된 장비로 비공개 입력을 전달·해시 확인한다. queue 실행에 준비 입력을 쓸 수 있고, 원본 JSON은 재생성·완전 재현에 보존한다.
3. 해당 CUDA 환경에서 preflight, 짧은 forward/train·중단/재개와 메모리/처리량 확인 후 core를 실행한다. Mac 의존성 lock을 CUDA wheel 묶음으로 쓰지 않는다.
4. 실제 run·환경·점수를 기록하고 DEV에서 후보를 선택한다. GPU 종료 전에 백업하고 SageMaker `Stopped`를 확인한다.
5. CPU에서 test CSV 생성·검증, final 프로젝트 User ID 확인 후 각 필수 방법을 Kaggle에 제출해 실제 점수를 별도 기록한다.
6. 최종 선택 모델 기준 전체 `.sh`·큰 파일 접근 경로·새 clone 재현·영문 보고서를 완성한다.

## 8. 2026-11-04 연구 흐름 채택

- 사용자 요청: data-* 스킬 기준으로 진행 방식을 정할 것. 주차별 시간 배분이 아니라 큰 연구 흐름으로 정리한다.
- 채택: [연구 흐름](03_roadmap.md)의 0~7단계. 중심 질문은 리뷰-메타데이터 관점 차이를 무엇이 메우는지, 병목이 후보 생성인지 순위인지다. 다음 실험은 앞 단계 결과의 분기로 고른다.
- 필수 3방법은 2단계(AWS core 큐)에서 얻고, 성능의 주력은 4단계 검색기 학습 강화와 5단계 재정렬이다.
- Kaggle public LB는 최종 후보 2~3개 확인용이다. 최종 제출은 고정 설정의 train+DEV 20,000건 재학습을 별도 설정으로 기록한다.
- GPU 예산은 2단계의 실측 처리량으로 정한다. 사전 시간 배분표를 두지 않는다.
- 카탈로그 구성(train 정답 상품 제외)은 TA 확인 전 미사용. [정책 점검](07_policy_compliance.md).
- 이번 정리는 문서 작업이다. AWS 실행·Kaggle 제출·TA 문의는 하지 않았다.

문서 대조 때 고친 내용: 누락된 CPU 비교/전달물/자원 합의 연결, 구현된 seed 상태 구분, 런타임 0회와 개발 보조 정책 구분, PDF 비가시 추출 문장을 필수 요구사항으로 넣었던 오류, 사례용 리뷰 전송 예외로 읽힐 수 있던 문구.
