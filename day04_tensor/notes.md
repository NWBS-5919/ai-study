# day04 · 텐서

## 핵심 3줄
- 텐서는 NumPy 배열과 거의 같고 이름만 다르다(axis→dim, keepdims→keepdim, transpose(여러 축)→permute). shape를 먼저 예측하고 실행하는 습관이 핵심이다.
- 컬러 이미지 배치는 (N, 3, H, W) = 사진 장수, RGB, 세로, 가로. OpenCV는 (H, W, 3)에 BGR, 0~255라서 BGR→RGB, permute(2, 0, 1), /255를 해야 PyTorch에 넣을 수 있다.
- transpose나 permute 뒤에는 메모리 순서가 달라져서(contiguous 아님) view가 안 되고 reshape를 써야 한다. 정수 텐서는 mean이 안 되고, MPS는 float64가 안 된다.

## 따라 치다 막힌 곳 → 어떻게 풀었나
- (N, 3, H, W)의 N이 뭔지 몰랐다.
  → 배치 크기(한 번에 넣는 사진 장수). (3, 32, 32)는 페이지 3장짜리 공책이고 페이지마다 32×32 모눈.
- transpose가 전치 행렬인지 헷갈렸다.
  → 2차원에서는 전치(.T)와 같다. 3차원 transpose(1, 2)는 표마다 전치한다. permute는 모든 축 순서를 한 번에 정한다.
- y = x.transpose(1, 2) 뒤에 y.view(2, -1)이 에러가 났다.
  → transpose는 메모리를 안 옮기고 읽는 순서만 바꾼다(종이띠 + 안경). view는 띠를 접기만 해서 순서를 못 바꾼다. reshape는 복사해서 만든다.
- argmax가 뭔지 몰랐다.
  → 행마다 가장 큰 값의 위치 = 예측 클래스. (pred == labels).float().mean()이 정확도.
- NumPy에서 torch로 오면 float32가 되는 줄 알았다.
  → from_numpy·torch.tensor(n)은 NumPy의 float64를 그대로 따라간다. float64를 못 쓰는 건 torch가 아니라 MPS라서, mps로 옮기기 전에 .float()를 한다.

## 닫고 다시 짜기 결과 (텐서 문제 10개)
| 문제 | 내 예측 | 실행 결과 | 맞음? |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |
| 5 | | | |
| 6 | | | |
| 7 | | | |
| 8 | | | |
| 9 | | | |
| 10 | | | |
- 틀린 문제와 이유: 

