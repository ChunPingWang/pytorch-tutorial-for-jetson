# Ch04 — CIFAR-10 彩色影像分類

## 學習目標
- 從灰階(MNIST)升級到 **3 通道彩色**(CIFAR-10)
- 加入 **BatchNorm**(訓練更快、更穩定)
- 用 **資料增強**(隨機翻轉、隨機裁切)抗過擬合
- 用 **學習率調度**(`CosineAnnealingLR`)讓最後幾個 epoch 微調
- 看到「在 8GB Jetson 上能練到什麼程度」

## 為什麼 CIFAR-10 是好練習
- 比 MNIST 難 — 不能只記憶素描特徵,要學到顏色 / 紋理 / 形狀
- 但又比 ImageNet 小 — 50k 訓練圖在 Orin Nano 上 10 個 epoch ~10 分鐘就跑完
- 10 類(飛機、車、鳥、貓、鹿、狗、青蛙、馬、船、卡車)

## 程式碼
- `model.py` — `SmallCNN`(3 個 conv block + BN + 2 個 FC)
- `train.py` — 完整訓練腳本
- `test_cifar.py` — 模型、增強、訓練 sanity check

## 執行
```bash
# 訓練(預設 5 epoch,~5 分鐘)
/usr/bin/python3.10 ch04_cifar10_cnn/train.py --epochs 5

# 跑測試
/usr/bin/python3.10 -m pytest ch04_cifar10_cnn/
```

## 預期結果(Orin Nano Super GPU,batch=128,5 epoch)
```
epoch 5/5  train_loss=0.65  val_acc=~72%  耗時 ~50s/epoch
```
*若想衝更高準確率,把 `--epochs` 加到 30+,可以到 80% 以上。*

## Jetson 記憶體 / 散熱小提醒
- CIFAR-10 batch=128 + 這個模型約佔 GPU 600 MB
- 訓練時 Orin 會升溫,持續訓練超過 30 分鐘建議裝散熱風扇
- `jtop` 工具可即時看 GPU 使用率與溫度
