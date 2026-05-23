# Ch02 — Autograd 與梯度下降

## 學習目標
- 理解 `requires_grad=True` 開啟「自動微分」是什麼意思
- 會用 `loss.backward()` 算出每個參數的梯度
- 知道為什麼要 `optimizer.zero_grad()`(不歸零就會累加)
- 自己手刻一次 SGD,再用 `torch.optim.SGD` 對照

## 為什麼這一章很重要
神經網路訓練的核心就三件事:**前向算 loss → backward 算梯度 → optimizer 更新權重**。
所有框架的「魔法」都在 autograd。本章用一個 1D 線性回歸把這三步拆開來看清楚。

## 程式碼
- `autograd_demo.py` — 從手算梯度 → autograd → 完整訓練迴圈
- `test_autograd.py` — 驗證梯度數值、收斂結果

## 執行
```bash
/usr/bin/python3.10 ch02_autograd/autograd_demo.py
/usr/bin/python3.10 -m pytest ch02_autograd/
```

## 預期輸出
我們造一筆 `y = 2x + 1 + noise` 的資料,訓練完應該:
- 學到 `w ≈ 2.0`、`b ≈ 1.0`(誤差 < 0.1)
- 最終 loss < 0.1
