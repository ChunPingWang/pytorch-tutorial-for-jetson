# Ch05 — 混合精度訓練 (AMP) 與 Tensor Core

## 學習目標
- 知道什麼是 **混合精度**:大部分運算用 FP16,少數敏感運算保留 FP32
- 認識 Orin GPU 的 **Tensor Core**(Ampere sm_87,第 3 代)
- 用 `torch.amp.autocast` 開啟混合精度
- 用 `torch.amp.GradScaler` 解決 FP16 梯度下溢
- 量化看到 AMP 在 Orin Nano 上帶來的速度與記憶體節省

## 為什麼 Jetson 特別需要 AMP
- Orin Nano 的 Tensor Core 對 **FP16/BF16 矩陣乘法** 速度遠快於 FP32
- 記憶體只有 7.4 GB(CPU/GPU 共用),AMP 能 **減半啟用值記憶體**
- 邊緣推論場景普遍用 FP16 — 訓練時也用同精度更接近部署環境

## 程式碼
- `bench_amp.py` — FP32 vs AMP 的 matmul 和 CNN 訓練 step 速度比較
- `test_amp.py` — autocast、GradScaler、數值容差測試

## 執行
```bash
/usr/bin/python3.10 ch05_amp_tensorcore/bench_amp.py
/usr/bin/python3.10 -m pytest ch05_amp_tensorcore/
```

## 預期結果(Orin Nano Super)
```
matmul 2048x2048:
  FP32: ~250 ms
  AMP : ~80 ms   (~3x 加速)

CNN training step (batch=128, 3x32x32):
  FP32: ~30 ms
  AMP : ~18 ms   (~1.6x 加速)
```
*實際數字會受散熱、Power mode 影響。`sudo nvpmodel -m 0 && sudo jetson_clocks` 後會更快。*

## 何時 AMP 不會更快
- 模型太小、batch 太小 → kernel launch overhead 蓋過 Tensor Core 加速
- 卡在 CPU dataloading → 看不出來 GPU 變快
- 模型大部分是逐元素運算(activation, normalize)而非 matmul / conv
