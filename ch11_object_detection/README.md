# Ch11 — 情境:畫面上有多個物件,要找出它們

## 你會遇到的情境
> 「Ch03~Ch07 都是『一張圖一個 label』(image classification)。但實際應用裡,
> 我需要在一張圖找出多個物件、各自有什麼類別、位置在哪。
> 例如倉儲現場照片裡有幾個紙箱、人、堆高機 — 這叫 **object detection**。」

Object detection 比 classification 多了「位置 bbox」與「同張圖多物件」兩件事。
本章用 torchvision 內建的 **SSDLite + MobileNetV3 大模型**(COCO pretrained)當例子 —
模型很小、適合 Jetson Orin Nano 即時跑。

## 學習目標
- 知道 detection 模型輸入 / 輸出格式跟 classification 不一樣
- 會用 `torchvision.models.detection.ssdlite320_mobilenet_v3_large(pretrained=True)`
- 解讀預測 dict: `{boxes, labels, scores}`
- 把 bbox 與類別名稱畫到圖上(OpenCV)
- 用 score threshold 過濾低信心預測

## 為什麼選 SSDLite 而非 Faster R-CNN
| 模型 | 大小 | Orin Nano FPS (eager) | 適合情境 |
|------|------|----------------------|----------|
| **SSDLite + MobileNetV3** | ~14 MB | ~6 FPS | 邊緣推論(本章選擇) |
| SSD300 + VGG16 | ~135 MB | ~3 FPS | 準確度與速度平衡 |
| Faster R-CNN + ResNet50 | ~165 MB | ~1 FPS | 準確度優先,離線批次處理 |

對 Orin Nano 8GB 來說,SSDLite 是 sweet spot。**純 PyTorch eager 模式**約 6 FPS;
若需要 25+ FPS 的真即時,必須走 **TensorRT** 加速(進階主題,本教程不深入)。

## 程式碼
- `detect.py` — 載入 SSDLite,對指定圖(或下載的 demo dog.jpg)偵測,畫框存檔
- `coco_classes.py` — COCO 91 類名稱對照表(SSDLite 輸出的 label 是 COCO id)
- `test_detection.py` — 模型輸入輸出格式、bbox 過濾、座標範圍驗證

## 執行
```bash
# 用內建 demo 圖(會自動下載 pytorch/hub/dog.jpg ~100 KB)
/usr/bin/python3.10 ch11_object_detection/detect.py

# 用你自己的圖
/usr/bin/python3.10 ch11_object_detection/detect.py --image /path/to/photo.jpg

/usr/bin/python3.10 -m pytest ch11_object_detection/
```

## 預期輸出(Orin Nano Super, 純 PyTorch)
```
載入 SSDLite (COCO pretrained)
推論一次延遲: ~150 ms  (~6 FPS,eager 模式)
找到 N 個物件 (score>0.5):
  dog            score=0.87  bbox=(50, 50, 400, 600)
  bicycle        score=0.71  bbox=(...)
標註圖存於 ~/pytorch_tutorial_data/ch11_annotated.jpg
```

## 模型輸入 / 輸出 vs Classification
**Classification**(Ch03):
```
input:  tensor (B, 3, H, W) 已 normalize
output: logits (B, n_classes)
```

**Detection**(本章):
```
input:  list of tensors,每張 (3, H, W),值域 [0,1],不需 normalize
        (內建 transform 會處理 normalize 與 resize)
output: list of dicts,每張一個 dict:
        {
          "boxes":  tensor (N, 4) — (x1, y1, x2, y2) 像素座標
          "labels": tensor (N,)   — COCO class id
          "scores": tensor (N,)   — 信心度 [0, 1]
        }
```
**重點**:detection 輸出筆數 N 是動態的,而且通常包含很多低 score 的雜訊預測,
**一定要用 `scores > threshold` 過濾**(通常 0.3 ~ 0.5)。
