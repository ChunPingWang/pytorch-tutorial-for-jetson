# Ch06 — 儲存模型與單張影像推論

## 學習目標
- 用 `torch.save` / `torch.load` 儲存 / 載入 **state_dict**
- 知道為什麼存 state_dict 而不是整個 model 物件
- 用 PIL 讀一張圖,做和訓練一致的前處理,跑單張推論
- 量測 Orin Nano 上的單張推論延遲(latency)

## 為什麼這一章重要
模型訓練好之後,真正用在系統裡的是 **推論**:讀一張圖、跑一次 forward、輸出結果。
- 訓練 / 推論的前處理必須一致(normalize、resize)— 不然準確率會莫名暴跌
- `model.eval()` 會關閉 dropout 和 BN 的訓練模式
- `torch.no_grad()` 省掉 autograd 圖,記憶體與速度都比較好

## 程式碼
- `infer.py` — 載入 Ch03 訓練好的 MNIST 模型,對一張合成數字圖推論
- `test_inference.py` — save/load 一致性、推論延遲、eval mode 行為

## 執行
```bash
# 先確保 Ch03 訓練過,有產生 ~/pytorch_tutorial_data/ch03_mnist_cnn.pt
/usr/bin/python3.10 ch03_first_cnn_mnist/train.py --epochs 1

# 再執行推論
/usr/bin/python3.10 ch06_save_and_inference/infer.py
/usr/bin/python3.10 -m pytest ch06_save_and_inference/
```

## 預期輸出
```
載入權重: ~/pytorch_tutorial_data/ch03_mnist_cnn.pt
單張推論延遲 (GPU): 0.4 ms
預測類別: 7   信心度: 0.99
```

## 下一步該往哪走
這份教程只到 PyTorch 層級的推論。**生產級邊緣部署**還可以再進一步:
- `torch.jit.script` — TorchScript,獨立於 Python
- **TensorRT** — NVIDIA 在 Jetson 上最快的推論引擎(常快 2-5x)
- **DeepStream** — 端到端的多攝影機 pipeline 框架
- **量化(INT8)** — 進一步減少模型體積與延遲

JetPack 6 內建以上全部 — 但每一個都值得一份獨立教程。
