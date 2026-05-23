# Ch09 — 情境:接上攝影機做即時推論

## 你會遇到的情境
> 「我把 Ch03 訓練好的模型部署到產線,要在 Jetson 上即時讀取 USB Webcam,
> 對每一幀做推論並輸出結果。我該怎麼寫『讀幀 → 推論 → 顯示/儲存』的迴圈?
> 還有,我能拉到幾 FPS?」

這是 Jetson 邊緣 AI **最核心的應用**。本章帶你:
1. 設計一個可切換「合成幀」/「真實 webcam」的 `FrameSource`
2. 寫即時推論主迴圈
3. 在 Jetson Orin Nano 上量測真實 FPS

## 為什麼用「FrameSource 抽象」
真實場景下幀來源可能是:
- USB 攝影機(OpenCV `VideoCapture(0)`)
- CSI 攝影機(Jetson 專用,GStreamer pipeline)
- RTSP 網路串流
- 影片檔
- 測試用的合成幀(無外部硬體)

把「下一幀從哪來」獨立成 interface,推論邏輯就不用改 — 換來源像換零件。

## 程式碼
- `frame_source.py` — `SyntheticFrameSource`、`WebcamFrameSource`(自動偵測)
- `realtime_infer.py` — 主迴圈:讀幀 → 前處理 → 推論 → 標註 → 存檔
- `test_realtime.py` — frame source、推論 pipeline、FPS 量測

## 執行
```bash
# 合成幀 — 不需要實體攝影機,Jetson headless 也能跑
/usr/bin/python3.10 ch09_realtime_inference/realtime_infer.py --source synthetic --frames 50

# 真實 webcam(若 /dev/video0 存在)
/usr/bin/python3.10 ch09_realtime_inference/realtime_infer.py --source webcam --frames 100

/usr/bin/python3.10 -m pytest ch09_realtime_inference/
```

## 預期結果(Orin Nano Super,合成 320x240 幀,Ch03 TinyCNN)
```
平均 FPS: ~200
推論延遲: ~1.5 ms/frame
總延遲(含前處理): ~4.8 ms/frame
```

## 為什麼推論很快但「即時」不見得快
即時 pipeline 的瓶頸常常不是推論,而是:
- **攝影機 driver 限制**:USB webcam 通常上限 30 FPS
- **JPEG 解碼**:OpenCV `read()` 包含解碼,可能比推論慢
- **前處理 CPU 開銷**:resize / normalize 在 CPU 上
- **可視化開銷**:`cv2.imshow` 在 X11 forward 下會塞網路

Jetson 高 FPS 的祕訣 = **盡量把資料留在 GPU**,只在最後輸出時拉回 CPU。

## 沒接攝影機怎麼辦
- 合成幀也 OK,可看出推論本身的延遲上限
- 想用真實影片可以加 `cv2.VideoCapture("path/to/video.mp4")`(寫法跟 webcam 一樣)
- Jetson CSI 攝影機需要 GStreamer pipeline,參考 NVIDIA 官方文件
