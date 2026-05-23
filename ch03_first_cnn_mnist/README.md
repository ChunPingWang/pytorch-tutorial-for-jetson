# Ch03 — 第一個 CNN(MNIST 手寫數字)

## 學習目標
- 用 `torch.nn` 組一個小型 CNN(2 層卷積 + 2 層全連接)
- 學會使用 `DataLoader` 自動分批、shuffle、多 worker 讀取
- 跑完一次完整訓練迴圈,並在驗證集上看到準確率提升
- 認識 `Conv2d`、`ReLU`、`MaxPool2d`、`Linear`、`CrossEntropyLoss`、`Adam`

## 為什麼用 MNIST
- 資料小(60k 張 28×28 灰階圖,< 50 MB),Jetson 一下就跑完
- 卷積層可以用很小的 channel 數(8 / 16)就學到 ~98% 準確率
- 一個 epoch 在 Orin Nano GPU 上 ~30 秒;CPU 上 ~3 分鐘 — 親眼看到 GPU 的價值

## 程式碼
- `model.py` — `TinyCNN` 模型定義(輸入 1×28×28、輸出 10 類)
- `train.py` — 完整訓練腳本,可獨立執行
- `test_cnn.py` — 模型 shape、單步訓練、過擬合小 batch 的測試

## 執行
```bash
# 訓練 1 epoch(預設;會自動下載 MNIST 到 ~/pytorch_tutorial_data)
/usr/bin/python3.10 ch03_first_cnn_mnist/train.py

# 訓練更多 epoch
/usr/bin/python3.10 ch03_first_cnn_mnist/train.py --epochs 3

# 跑測試(不會跑完整訓練,只跑小型 sanity check)
/usr/bin/python3.10 -m pytest ch03_first_cnn_mnist/
```

## 預期結果(Orin Nano Super GPU,batch=128,1 epoch)
```
epoch 1/1  train_loss=0.21  val_acc=97.5%  耗時 ~30s
```

## Jetson 記憶體小撇步
- `num_workers=2`:Orin Nano 6 核,留 4 核給訓練主程序
- `pin_memory=False`:Jetson 是 unified memory,pin_memory 沒幫助反而浪費
- batch 太大時改 64 或 32 — MNIST 不太需要大 batch
