# day07 · Autograd와 선형 회귀

## 오늘 한 것
- 선형 회귀(정답 w=3, b=2)를 경사 하강법으로 학습
- 버전 1: requires_grad + backward + no_grad 안에서 직접 고치기 + grad.zero_()
- 버전 2: optimizer + nn.MSELoss → 버전 1과 같은 숫자
- 버전 3: nn.Linear (= 6일차 ②) → lstsq 값 근처
- 다중 회귀: nn.Linear(3, 1)로 [2, -1, 0.5], 1 맞힘
- ② 손미분 기울기 = autograd 기울기 (allclose True True)

## 핵심
- requires_grad=True = 학습할 파라미터에만 붙이는 "족보 기록해" 표시
- 족보 = 순전파 순간 결과마다 붙는 메모(grad_fn). backward가 거꾸로 읽는다
- 계산할 때는 기록하고, 고칠 때는 기록을 끈다 (with torch.no_grad())
- 이름 끝 _ = 제자리에서 바꾸기 (zero_(), add_())
- optimizer.step() = no_grad 안의 p -= lr * p.grad,  zero_grad() = grad.zero_()
- 손미분: ∂L/∂w = 2×오차×x, ∂L/∂b = 2×오차 (평균)

## 실험
- 실험 1 (zero_grad 빼기): 손실이 1~500 사이를 계속 출렁임. 기울기가 쌓여 마찰 없는 공처럼 정답을 지나쳐 왔다 갔다 (6일차는 tanh 포화로 갇힘)
- 실험 2 (no_grad 빼기): RuntimeError: a leaf Variable that requires grad is being used in an in-place operation
- 실험 3 (중간값 grad): w.grad는 나오고 pred.grad는 None + 경고. grad는 재료(leaf)에만 저장

## 막혔던 것
- 손실 기록: plt.plot(loss)는 마지막 하나뿐 → 리스트에 loss.item() 모으기
- 2×오차×x 유도 → 연쇄법칙 (오차→손실: 2×오차, w→오차: x)