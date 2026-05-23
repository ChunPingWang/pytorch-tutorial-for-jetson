# Ch13 — 情境:正常樣本 990 張、異常樣本 10 張怎麼訓?

## 你會遇到的情境
> 「我在做產線瑕疵分類:正常產品 990 張、瑕疵 10 張。
> 訓出來的模型 accuracy 99%,但仔細看 — 它根本就是把每張圖都預測成『正常』!
> accuracy 高是因為大部分本來就是正常品。我真正在乎的『抓瑕疵』完全沒做到。」

這是 **classification with imbalanced data** 的典型陷阱。**Accuracy 在不平衡資料上沒有意義**,
應該看 **Precision / Recall / F1**。本章介紹三種主流解法,並用實驗對比效果。

## 三種主流解法

| 解法 | 修改的地方 | 直覺 |
|------|-----------|------|
| **Class weights** | `CrossEntropyLoss(weight=...)` | 少數類預測錯的 loss 放大 N 倍 |
| **WeightedRandomSampler** | `DataLoader(sampler=...)` | 抽樣時讓少數類出現機率變高 |
| **Focal Loss** | 換掉整個 loss function | 動態降低「容易樣本」的權重,專注學難樣本 |

實務上**三種可以同時用**。本章一一示範並用同一資料對比。

## 程式碼
- `imbalanced_dataset.py` — 合成不平衡 dataset(990 正常 vs 10 瑕疵)
- `focal_loss.py` — Focal Loss 實作(α 與 γ 兩個 hyperparameter)
- `train_compare.py` — 4 種策略(baseline / weights / sampler / focal)的訓練與評估
- `test_imbalanced.py` — sampler 抽樣分佈、focal loss 數值、metric 計算

## 執行
```bash
/usr/bin/python3.10 ch13_imbalanced_data/train_compare.py
/usr/bin/python3.10 -m pytest ch13_imbalanced_data/
```

## 預期結果(合成資料,990 vs 10,訊號弱)
```
策略          acc    prec   recall    F1    (TP, FP, FN)
baseline      0.918  1.000  0.100   0.182   (2, 0, 18)
class_weight  0.932  1.000  0.250   0.400   (5, 0, 15)
sampler       0.932  1.000  0.250   0.400   (5, 0, 15)
focal         0.923  1.000  0.150   0.261   (3, 0, 17)
```

**重點:Accuracy 都 ≈ 0.92(差不多),但 baseline 只抓到 2/20 個瑕疵(recall=10%),
class_weight / sampler 抓到 5/20(recall=25%),F1 提升 2.2x。** Focal Loss 在這個資料設定下
改善幅度較小,但實務上常需要調 gamma(本章用 gamma=2.0,真實資料應該 grid search)。

> 數字會因 seed、訊號強度浮動 — 重點是看到 baseline 嚴重輸給其他策略。

## 為什麼 baseline 的 accuracy 高反而是壞事
- 990/1000 = 99% accuracy 看起來很美
- 但 recall=0 表示瑕疵全沒抓到 → 產線品管完全失靈
- **報告 metric 給老闆時,不平衡資料要永遠附上 confusion matrix 與 F1**

## Jetson 邊緣 AI 常見不平衡情境
- 瑕疵偵測:99% 正常 vs 1% 瑕疵
- 安全帽偵測:大部分時間都有戴 vs 少數沒戴
- 入侵偵測:正常人流 vs 罕見可疑行為
- 醫療影像:健康 vs 罕見疾病

學會這章,Orin Nano 才能真正用在「找少數異常」這類有商業價值的場景。
