# PyTorch 入門教程 — 為 Jetson Orin Nano Super 量身打造

一份為 **NVIDIA Jetson Orin Nano Super Developer Kit (8 GB)** 設計的 PyTorch 初學者教程,
主題聚焦 **電腦視覺**,每一章都有可直接執行的範例與 pytest 測試。

## 為什麼是這個硬體

| 元件 | 規格 | 對教程的意義 |
|------|------|--------------|
| GPU | Ampere sm_87,1024 CUDA cores,32 Tensor cores | 支援 FP16 Tensor Core 加速(見 Ch05) |
| CPU | 6-core ARM Cortex-A78AE | aarch64,需要專用 PyTorch wheel |
| 記憶體 | 7.4 GB(CPU + GPU 共用)| 模型 / batch size 都要小心 |
| 儲存 | NVMe SSD | 資料下載與磁碟 I/O 不是瓶頸 |
| 軟體 | JetPack 6.2 / CUDA 12.6 / cuDNN 9.3 / Python 3.10 | 必須對應的 PyTorch wheel |

## 安裝

```bash
# 1. 用系統 Python 3.10(不要用 Homebrew 的 3.14 — 沒有 Jetson wheel)
/usr/bin/python3.10 -m pip install --user --upgrade pip

# 2. 從 jetson-ai-lab 安裝 CUDA-enabled PyTorch(★ 不要從 pypi.org!)
/usr/bin/python3.10 -m pip install --user \
    --index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/ \
    torch==2.8.0 torchvision==0.23.0

# 3. 其他輔助套件(Ch10 需要 tensorboard,Ch09/Ch11 需要 opencv — JetPack 已預裝)
/usr/bin/python3.10 -m pip install --user pytest 'numpy<2.3' pillow tensorboard
```

> **為什麼選 torch 2.8.0?** torch 2.9+ 依賴 `libcudss.so.0`(NVIDIA cuDSS),
> 但 JetPack 6.2 預設沒有預裝。torch 2.8.0 是目前不需要 cuDSS 的最新版本。

確認 GPU 真的能用:
```bash
/usr/bin/python3.10 ch00_setup/verify_environment.py
# 應該看到 cuda_available : True、device_name : Orin
```

## 章節地圖

### Part 1:基礎概念(Ch00 — Ch06)
照順序學,把 PyTorch 從零到第一個能用的 CNN 部署起來。

| # | 章節 | 學到什麼 | 在 Orin Nano 上的成績 |
|---|------|----------|----------------------|
| 0 | [環境驗證](ch00_setup/) | Jetson 環境健康檢查 | 5 tests |
| 1 | [Tensor 基礎](ch01_tensors/) | tensor、dtype、device、broadcasting | 11 tests |
| 2 | [Autograd 與 SGD](ch02_autograd/) | 自動微分、梯度下降 | 7 tests,線性回歸誤差 < 0.01 |
| 3 | [第一個 CNN(MNIST)](ch03_first_cnn_mnist/) | Conv + Pool + FC、DataLoader | 5 tests,val_acc 97% / 21 秒/epoch |
| 4 | [CIFAR-10 + 增強](ch04_cifar10_cnn/) | BatchNorm、data augmentation、LR scheduler | 7 tests,2 epoch val_acc 63% |
| 5 | [AMP / Tensor Core](ch05_amp_tensorcore/) | 混合精度、autocast、GradScaler | 5 tests,matmul **4.14x 加速** |
| 6 | [Save / Load / 推論](ch06_save_and_inference/) | state_dict、eval mode、單張推論 | 7 tests,GPU 推論 1.03 ms/張 |

### Part 2:情境式應用(Ch07 — Ch13)
每章從一個「實務上會碰到的問題」開始,用 PyTorch 解。可挑感興趣的章節跳著學。

| # | 章節 | 解的是什麼問題 | 在 Orin Nano 上的成績 |
|---|------|--------------|----------------------|
| 7 | [遷移學習](ch07_transfer_learning/) | 「只有 200 張照片」→ ResNet18 finetune | 7 tests,3 epoch **val_acc 88.9%** / 8.6s |
| 8 | [自製資料集](ch08_custom_dataset/) | 「自己拍的照片怎麼餵 PyTorch」→ ImageFolder + 自訂 Dataset | 6 tests |
| 9 | [即時攝影機推論](ch09_realtime_inference/) | 「接 webcam 即時分類」→ OpenCV + frame pipeline | 7 tests,50 幀 **44.7 FPS** |
| 10 | [TensorBoard 視覺化](ch10_tensorboard/) | 「訓練看不到狀態」→ scalar/image/histogram log | 4 tests |
| 11 | [物件偵測](ch11_object_detection/) | 「找出畫面中多個物件」→ SSDLite + MobileNetV3 | 9 tests,demo dog 偵測 conf 0.75 |
| 12 | [部署加速](ch12_deploy_speedup/) | 「PyTorch eager 太慢」→ JIT script/trace + torch.compile | 6 tests,**JIT 1.32x 加速** |
| 13 | [資料不平衡](ch13_imbalanced_data/) | 「990 正常 vs 10 瑕疵」→ class weight / sampler / focal loss | 10 tests,F1 從 0.18 → 0.40 |

**共 96 個測試,在 Orin Nano Super GPU 上 73 秒全部跑完。**

## 怎麼用這份教程

每章資料夾下都長這樣:
```
chXX_xxx/
├── README.md           # 學習目標、解說
├── <主題>.py / model.py / train.py    # 可直接執行的範例
└── test_*.py           # 測試
```

建議的學習節奏:
1. 看每章的 `README.md`,理解學什麼、為什麼
2. **跑一遍** `python3 chXX/<主題>.py` 看輸出
3. 讀程式碼,對照註解
4. 跑該章測試:`python3 -m pytest chXX/`
5. 改改數字 / 形狀,讓測試壞掉,再修好它(這才是學會的方式)

## 一次跑全部測試

```bash
cd /home/rexwang/workspace/pytorch
/usr/bin/python3.10 -m pytest
```

## Jetson 效能小撇步

```bash
# 解開最大功耗(Orin Nano Super 模式)
sudo nvpmodel -m 0
sudo jetson_clocks

# 即時監控 GPU / 溫度
sudo pip install jetson-stats
jtop
```

訓練時把監控放一邊看,可以直觀感受 GPU 利用率、溫度、記憶體佔用。

## 常見錯誤

| 症狀 | 解法 |
|------|------|
| `torch.__version__` 是 `+cpu` | 重灌:必須用 `--index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/` |
| `libcudss.so.0` 找不到 | torch 降到 2.8.0(本教程預設) |
| `ModuleNotFoundError: No module named 'chXX...'` | 進入專案根目錄 `cd /home/rexwang/workspace/pytorch` 再執行 |
| GPU OOM | 縮小 `--batch-size`,Ch05 介紹的 AMP 也能省一半啟用值記憶體 |
| 訓練很慢 | 確認 `torch.cuda.is_available() == True`;若已是 True,把 batch 開大 |

## 之後可以再學什麼

本教程已經涵蓋從 tensor 基礎到 7 個實務情境(遷移學習、自製資料、即時推論、
視覺化、物件偵測、部署加速、不平衡資料)。再往下走有幾個方向:

- **TensorRT** — Jetson 上最快的推論引擎,常比 PyTorch eager 快 5-10x
  (Ch11 的 SSDLite 用 TRT 可從 6 FPS → 30+ FPS)
- **DeepStream** — NVIDIA 多攝影機影像處理 pipeline 框架
- **INT8 量化** — 進一步縮小模型體積、降低功耗、加速推論
- **影像分割** — U-Net、DeepLabV3
- **追蹤** — Object tracking(ByteTrack、DeepSORT)
- **小型 LLM** — TinyLlama / Qwen 0.5B 在 Orin Nano 上跑 chatbot
- **多模態** — CLIP、SAM(分割任意物件)

每一個都值得獨立的延伸教程 — 本教程把基礎與常見情境打好。
