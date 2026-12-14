# day01 · NumPy와 PyTorch 첫 만남

## 핵심 3줄
- NumPy 배열은 행이 샘플, 열이 특성이다. 예측은 `X @ w + b` 한 줄이고, 오차는 MSE = mean((예측 − 정답)²)으로 잰다.
- PyTorch 텐서는 NumPy와 쓰는 법이 거의 같다. 다른 점은 GPU(맥은 mps)에서 계산할 수 있고 기울기를 자동으로 구할 수 있다는 것이다.
- 맥북 GPU는 애플 칩 안에 들어 있고, PyTorch에서는 그 장치 이름이 mps다. mps는 float64를 못 쓰니까 텐서는 float32로 만든다.

## 따라 치다 막힌 곳 → 어떻게 풀었나
- `np.allclose(mse, mse_back)`에서 TypeError가 났다 (can't convert mps:0 device type tensor to numpy).
  → PyTorch 셀에서 `mse`에 mps 텐서를 다시 넣어서 NumPy 값을 덮어쓴 게 원인이었다. NumPy는 mps 텐서를 직접 못 읽는다.
  → NumPy 값은 `mse_np`, PyTorch 값은 `mse_t`처럼 이름을 나눴다. 값 하나짜리 텐서는 `.item()`으로 비교해도 된다.
- device를 안 주면 텐서는 CPU에 만들어진다. CPU 텐서끼리는 문제없지만 mps 텐서와 섞으면 "same device" 에러가 난다.
  → `.to(device)`는 새 텐서를 돌려줄 뿐이라 `X = X.to(device)`처럼 다시 담아야 한다. 모델은 `model.to(device)`만 해도 옮겨진다.

## 닫고 다시 짜기 결과
- 1번 (NumPy 예측 + MSE = 1113.0): 
- 2번 (device + PyTorch로 같은 계산 + allclose): 
- 걸린 시간 / 막힌 곳: 

