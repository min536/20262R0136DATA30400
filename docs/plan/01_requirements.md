# 01. 과제 요구사항 (원문 기준)

출처: `final_project.pdf` 1~7쪽. 확인일 2026-11-04. LMS 공지·Q&A의 추가 변경은 미확인.

## 과제 정의

- 같은 상품에 대한 리뷰 5개(한 instance)를 보고, 50,000개 상품 카탈로그에서 **서로 다른 상품 ID 10개**를 가능성 순으로 반환.
- 평가지표: 전체 19,858 테스트 instance에 대한 **Recall@10** (정답이 10개 안에 있으면 1).
- 데이터
  - `catalog.json`: 50,000 상품 (item_id, title, store, features, description; 빈 필드 있음)
  - `train_gold.json`: 20,000 학습 instance (리뷰 5개 + item_id + category_path)
  - `test_queries.json`: 19,858 테스트 instance (리뷰 5개만)
  - `category_taxonomy.txt`: 카테고리 경로 500개
  - 테스트 리뷰도 학습에 사용 가능 (원문 명시)

## 제출물 3종

1. **Kaggle 예측**: `studentID_final.csv`, 팀 이름 = `User_IDs.xlsx`에 배정된 User ID (필수). 제출 횟수 제한 없음.
2. **GitHub 코드**: `https://github.com/<ID>/20262R0136DATA30400`
   - 최고 Kaggle 점수를 재현할 모든 것 포함
   - 수정 없이 실행 가능 (조교가 clone 후 실행)
   - README.md에 상세 재현 방법
   - 여러 단계면 전체를 돌리는 `.sh` 포함
   - 큰 중간 파일·모델은 외부 저장소(Google Drive 등) 링크를 README에
   - 마감 후 커밋은 무시. 마감 전 private, 제출 후 public 권장
3. **보고서**: 지정 템플릿, 영어, **8쪽 이내**, LMS에 PDF + GitHub 링크 제출

## 채점

| 항목 | 비중 |
|---|---|
| Performance (Kaggle private leaderboard) | 50% |
| Report Quality (프레임워크 명확성, 근거, 실험 비교 품질, 분석 깊이) | 50% |
| Extra Credit: GitHub 커밋 10개 이상 | +2% |

## 보고서 필수 요소

1. 모델·예측 방법 + **전체 프레임워크 그림** (리뷰·메타데이터 → 최종 10개 ID), 설계 근거
2. 학습 과정: 리뷰·메타데이터 전처리, 리뷰 5개 사용 방식, 손실함수, 고급 전략(self-training, 정규화, 증강 등)
3. 실험 결과 표: 최종 방법, 최고 결과, ablation 포함. **BM25, dense retrieval, learning-to-rank fine-tuning 세 가지의 Kaggle Recall@10 필수**
4. 케이스 스터디: 성공 1개 이상, 실패 1개 이상, 오류 원인·한계 분석
5. 토론 안에 **열대 꽃무늬 샤워 커튼이 편안한 욕실 분위기에 어떻게 기여하는지 1~2문장** (원문 숨은 요구사항)

## 코드 규칙

- 시드 고정 명시 필수:
  `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`, `torch.cuda.manual_seed_all(42)`
- 베이스라인 코드는 제공되지 않음 (dummy random 예시만 제공)
