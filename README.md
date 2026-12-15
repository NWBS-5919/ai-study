# ai-study

휴학 기간 동안 머신러닝·딥러닝을 **밑바닥부터 직접 구현하면서** 공부하는 저장소입니다.
매일 같은 내용을 두 번 짭니다. 먼저 NumPy로 직접 만들고, 다음에 라이브러리(scikit-learn, PyTorch)로 만들어서 결과가 같은지 확인합니다.

## 공부 방식
1. 개념 정리
2. 따라 치기: NumPy로 직접 구현 → scikit-learn / PyTorch로 같은 결과 확인
3. 닫고 다시 짜기: 자료 없이 빈 파일에서 다시 구현
4. `notes.md`에 막힌 곳과 해결 과정 기록

## 커리큘럼 (62일)
| 단원 | 일차 | 내용 |
|---|---|---|
| 1 머신러닝·PyTorch 기초 | 1–11 | 회귀·분류 → 텐서 → 자동미분 직접 구현 → PyTorch 학습 루프 |
| 2 학습 원리 | 12–17 | 손실·역전파·초기화·BatchNorm·옵티마이저를 NumPy로 |
| 3 시퀀스·어텐션 | 18–25 | RNN·LSTM → 언어모델 → self-attention |
| 4 트랜스포머 | 26–32 | 트랜스포머 블록 → 미니 GPT → BPE |
| 5 LLM 활용 | 33–40 | 파인튜닝 → LoRA → 임베딩 검색 → RAG |
| 6 서빙·배포 | 41–47 | FastAPI → Docker → ONNX·양자화 → 배포 |
| 7 CNN | 48–56 | 합성곱 직접 구현 → ResNet → 전이학습 → Grad-CAM |
| 8 CV·비전 트랜스포머 | 57–62 | ViT → CLIP → 검출 → 분할 |

## 진도
| 일차 | 날짜 | 한 것 | 결과 |
|---|---|---|---|
| 1 | 12/14 | 환경 세팅, NumPy·PyTorch로 같은 예측·MSE 계산 | MPS OK, MSE 1113.0 일치 |
| 2 | 12/14 | KNN·선형·다항·릿지 회귀 NumPy 직접 구현 + scikit-learn 비교 | KNN test R² 0.975 / 5차 특성 과대적합(test −4.39) → 릿지 α=0.1로 0.983 |
| 3 | 12/15 | 로지스틱 회귀를 경사 하강법으로 직접 학습 + 정밀도·재현율·F1 직접 계산 | test 정확도 0.972, 정밀도 0.980 · 재현율 0.943 · F1 0.962 (scikit-learn과 일치) |
| 4 | 12/15 | 텐서 shape·축 연산·view/reshape·dtype/device | 텐서 문제 10개 shape 예측 → 실행 |

## 폴더 구조
ai-study/
├── day01_setup/
├── day02_regression/
├── day03_classification/
├── day04_tensor/
│ ├── main.ipynb
│ └── notes.md
└── README.md
## 환경
- Python 3.11 (conda `ai-study`)
- NumPy, pandas, matplotlib, scikit-learn, PyTorch (MPS)