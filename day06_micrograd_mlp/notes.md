# day06 · 내 엔진으로 신경망 학습 (micrograd ②)

## 오늘 한 것
- Value에 기능 추가: 숫자 감싸기(isinstance), __pow__, __radd__, __rmul__, __neg__, __sub__
- Neuron → Layer → MLP(3, [4, 4, 1]) 직접 구현, 파라미터 41개
- 학습 루프 50번: 손실 6.4542 → 0.0152, 예측 [0.94, -0.97, -0.92, 0.93]
- PyTorch로 같은 것: nn.Sequential + optim.SGD, nn.Module(TinyMLP)
- 실험: zero_grad 빼기(기울기 2배 누적 True), 학습률 0.05 / 0.5 / 2.0 비교

## 핵심
- 5일차 = 기울기 구하기, 6일차 = 그 기울기로 고치기 반복 (경사 하강법)
- 학습 5줄: 예측 → 손실 → zero_grad → backward → step
- 파라미터 = 가중치(입력 수 × 뉴런 수) + 절편(뉴런 수) → 32 + 9 = 41
- net(X)에 4개를 한 번에 넣으면 배치 경사 하강법. torch.optim.SGD는 공식 이름일 뿐
- loss는 족보 달린 텐서 → 기록할 땐 loss.item()

## 막혔던 것
- 절편을 입력 개수로 세서 43개로 계산함 → 절편은 뉴런마다 1개
- lr 실험 코드: lr 고정, net을 for문 밖에서 한 번만 만듦, losses에 텐서 저장
- plt.plot 에러 "Can't call numpy() on Tensor that requires grad" → .item()

## 실험 결과
- lr 0.05: 매끄럽게 거의 0까지
- lr 0.5: 6.4로 튄 뒤 4에서 멈춤 (샘플 1개가 완전히 반대로 갇힘)
- lr 2.0: 바로 8로 튀고 그대로 (2개 갇힘). tanh 포화 → 기울기 0