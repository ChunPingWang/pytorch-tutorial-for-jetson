# Ch00 — 環境驗證

## 學習目標
- 知道自己的 Jetson Orin Nano Super 規格(GPU 架構、CUDA、cuDNN)
- 確認 PyTorch 能用 GPU(`torch.cuda.is_available() == True`)
- 認識 Orin Ampere 的 sm_87 計算能力 與 Tensor Core

## 為什麼這一步很重要
在 Jetson 上「`import torch` 成功」**不等於** GPU 可用。CPU-only 的 PyTorch wheel
也能 import,但 `torch.cuda.is_available()` 會回傳 False — 之後所有訓練都會慢上幾十倍。
這一章先做一次健康檢查,後面才不會白白浪費時間。

## 執行
```bash
# 跑診斷腳本
/usr/bin/python3.10 ch00_setup/verify_environment.py

# 跑測試
/usr/bin/python3.10 -m pytest ch00_setup/
```

## 預期輸出(在 Orin Nano Super 8GB 上)
```
torch        : 2.8.0
cuda built   : 12.6
cuda avail   : True
device name  : Orin
capability   : (8, 7)         # Ampere sm_87
cudnn        : 90300          # cuDNN 9.3
matmul 1024x1024 GPU ok
```

## 常見問題
| 症狀 | 原因 | 解法 |
|------|------|------|
| `torch.__version__` 顯示 `+cpu` | 從 pypi.org 裝到 CPU wheel | 必須從 `pypi.jetson-ai-lab.io/jp6/cu126` 安裝 |
| `libcudss.so.0` 找不到 | torch ≥ 2.9 依賴 cuDSS,JetPack 沒預裝 | 改用 torch 2.8.0 + torchvision 0.23.0 |
| GPU 記憶體 OOM | Orin Nano 是 CPU/GPU 共用 7.4 GB | 縮小 batch size、用 AMP(見 Ch05) |
