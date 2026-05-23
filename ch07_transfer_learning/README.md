# Ch07 — 情境:我只有 ~200 張照片,怎麼訓練?

## 你會遇到的情境
> 「老闆要我做一個分蜜蜂 / 螞蟻的分類器,但我們現場只拍到 244 張訓練照、153 張驗證照。
> 我之前學 MNIST 是 6 萬張,這 200 張根本不夠 — 從零開始訓練 ResNet 一定會嚴重過擬合。」

**這是 90% 真實 CV 專案的處境** — 資料永遠不夠,從零開始訓練幾乎不可能。

## 解法:遷移學習 (Transfer Learning)
拿一個已經在 ImageNet 1000 類 / 130 萬張上訓練好的模型(例如 ResNet18),
把它最後一層分類器換成我們的 2 類輸出,**只訓練最後一層**(或微調全模型)。

ImageNet 的低階特徵(邊緣、紋理、形狀)對任何自然影像都通用,所以我們不用重新學 —
直接「借用」就好。

## 兩種遷移策略

| 策略 | 凍結部分 | 訓練什麼 | 何時用 |
|------|----------|----------|--------|
| **Feature extraction** | 整個 backbone | 只有最後 FC 層 | 資料 < 1000 張、跟 ImageNet 任務相似 |
| **Fine-tuning** | 不凍結 | 整個網路(低 lr) | 資料較多、或跟 ImageNet 差異大 |

本章兩種都跑,讓你看到差異。

## 為什麼 Jetson Orin Nano 適合做這個練習
- ResNet18 約 11M 參數、45 MB,佔 GPU 記憶體 ~200 MB,完全 fit
- 整個 Hymenoptera 資料集(347 張)~45 MB,1-2 分鐘下載
- 一個 epoch < 10 秒(只 fine-tune 最後一層更快)

## 程式碼
- `download_data.py` — 自動下載 Hymenoptera(蜜蜂 vs 螞蟻)資料集
- `transfer_learning.py` — 兩種策略的訓練腳本
- `test_transfer.py` — 模型結構、凍結參數計數、訓練 sanity check

## 執行
```bash
# 1. 下載資料(只需執行一次,約 45 MB)
/usr/bin/python3.10 ch07_transfer_learning/download_data.py

# 2a. Feature extraction(只訓練最後一層,最快)
/usr/bin/python3.10 ch07_transfer_learning/transfer_learning.py --mode feature --epochs 5

# 2b. Fine-tuning(整網微調,通常準確率較高)
/usr/bin/python3.10 ch07_transfer_learning/transfer_learning.py --mode finetune --epochs 5

# 3. 跑測試
/usr/bin/python3.10 -m pytest ch07_transfer_learning/
```

## 預期結果(Orin Nano Super, 5 epoch)
| 策略 | val_acc | 一個 epoch |
|------|---------|-----------|
| Feature extraction | ~93% | ~7 秒 |
| Fine-tuning | ~94% | ~10 秒 |
| 從零訓 ResNet18 | < 70% | 同上 |

## 重點觀念
- **首次下載 pretrained 權重** 會去 `~/.cache/torch/hub/checkpoints/`,~45 MB
- ImageNet 訓練時用的 `mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`
  我們的資料也要照這個 normalize,不然 pretrained 特徵會跑掉
- **凍結參數的寫法**:`for p in model.parameters(): p.requires_grad = False`
  之後再把新建的最後一層的 requires_grad 保留為 True
