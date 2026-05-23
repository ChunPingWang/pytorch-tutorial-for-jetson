# Ch01 — Tensor 基礎

## 學習目標
- 知道什麼是 tensor、它跟 numpy array 的差別
- 會建立 tensor、選 dtype、在 CPU / GPU 之間搬資料
- 理解 **broadcasting**(廣播):為什麼 `(3,1) + (1,4)` 會變 `(3,4)`
- 能讀懂 tensor 的 `shape`、`dtype`、`device` 三個基本屬性

## 為什麼這一章很重要
之後所有事情(模型輸入、輸出、權重、梯度)都是 tensor。如果不熟 tensor 的形狀
變化規則,訓練程式碼出 bug 時你會看不懂錯誤訊息。

## 程式碼
- `tensor_basics.py` — 16 個小範例,從建立到 GPU 搬移
- `test_tensors.py` — 把每個概念變成可驗證的測試

## 執行
```bash
/usr/bin/python3.10 ch01_tensors/tensor_basics.py
/usr/bin/python3.10 -m pytest ch01_tensors/
```

## Jetson 特別注意
Jetson 是 **unified memory**:CPU 和 GPU 共用同一份 DRAM,所以
`tensor.to('cuda')` 在 Jetson 上不會像桌機那樣需要走 PCIe 拷貝資料 —
速度比想像中快,但**仍會佔記憶體配額**。在 7.4 GB 的 Orin Nano 上,
建立 `(10000, 10000) float32` tensor 就會吃掉 400 MB。
