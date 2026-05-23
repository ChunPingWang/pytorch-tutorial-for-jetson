# Ch08 — 情境:我有自己拍的照片,怎麼餵進 PyTorch?

## 你會遇到的情境
> 「我拿手機拍了一堆水果照片放在資料夾裡,前 6 章用的 MNIST/CIFAR 都是內建的,
> 我自己的照片要怎麼變成 `DataLoader`?還有照片大小不一樣怎麼辦?」

## 兩種主流寫法

### 寫法 1:`ImageFolder`(最常用,80% 場景夠用)
資料夾結構如下,`ImageFolder` 會自動把子資料夾名稱當作 class label:
```
my_data/
├── apple/
│   ├── 001.jpg
│   └── 002.jpg
├── banana/
│   └── ...
└── cherry/
    └── ...
```
一行就拿到 dataset:
```python
ds = ImageFolder("my_data", transform=tfm)
```

### 寫法 2:自訂 `Dataset` class(最有彈性)
適用情況:
- 標籤在 CSV / JSON 裡,不靠資料夾結構
- 一張圖有多個 label(多任務)
- 每張圖配一段文字描述 / 一個 bbox / mask
- 需要客製化讀檔邏輯

只要實作 3 個 method:`__init__`、`__len__`、`__getitem__`。

## 你會學到
- `ImageFolder` 自動爬資料夾、推 class
- 自訂 `Dataset` 三個必要 method
- 為什麼建議圖片轉成統一尺寸(GPU batch 要求)
- `num_workers` 怎麼挑(Jetson Orin Nano 6 核,建議 2~4)
- `DataLoader` 各參數對速度/記憶體的影響

## 程式碼
- `synthetic_dataset.py` — 生成假水果資料夾(讓教程可在無外部資料時跑)
- `image_folder_demo.py` — 用 `ImageFolder` 處理那個假資料夾
- `custom_dataset.py` — 自訂 Dataset class(從 CSV 讀標籤)
- `test_custom_dataset.py` — 兩種寫法的 sanity check

## 執行
```bash
# 先生成合成資料(不需要外部下載)
/usr/bin/python3.10 ch08_custom_dataset/synthetic_dataset.py

# 看 ImageFolder 怎麼用
/usr/bin/python3.10 ch08_custom_dataset/image_folder_demo.py

# 看自訂 Dataset 怎麼寫
/usr/bin/python3.10 ch08_custom_dataset/custom_dataset.py

/usr/bin/python3.10 -m pytest ch08_custom_dataset/
```

## 為什麼用合成資料而不是叫你去拍
這份教程要能 **無外部依賴** 重現。我們用 PIL 動態合成不同顏色的方塊圖
(蘋果=紅、香蕉=黃、櫻桃=深紅)— 你照著 pattern 換成自己的真實照片資料夾,
程式碼幾乎不用改。

## Jetson 小提醒
- `num_workers > 0` 用 fork 子行程讀檔,Orin Nano 6 核建議 2~4
- `pin_memory` 在 Jetson(unified memory)幫助不大,設 False 省一點記憶體
- 圖片很多時(>10萬張)可以考慮先轉成 webdataset / lmdb,但 < 1萬張用
  ImageFolder 完全夠
