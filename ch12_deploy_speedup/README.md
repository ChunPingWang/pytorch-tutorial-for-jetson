# Ch12 — 情境:模型部署到產線,要怎麼加速?

## 你會遇到的情境
> 「我訓練好的 CNN 在 Jetson 上用 PyTorch eager 模式跑,延遲 10 ms 還可以接受 —
> 但聽說 TorchScript 跟 torch.compile 可以再加速。我應該用哪個?
> 它們跟訓練時的 model 又有什麼差別?」

## PyTorch 三種執行模式

| 模式 | 怎麼用 | 速度 | 是否能在無 Python 環境跑 | Jetson 支援 |
|------|--------|------|----------------------|-------------|
| **Eager** | `model(x)` 直接呼叫 | 基準 | ❌ 需要 Python | ✅ 完整 |
| **TorchScript (JIT)** | `torch.jit.script(model)` 或 `.trace(model)` | 通常 +10~30% | ✅ C++ 也能載入 | ✅ 完整 |
| **torch.compile** | `torch.compile(model)` | 可達 +30~100% | ❌(目前) | ⚠️ Jetson 沒預裝 Triton |

## TorchScript script vs trace

| | `torch.jit.script` | `torch.jit.trace` |
|---|---------------------|---------------------|
| 怎麼運作 | 靜態分析 Python 程式碼 | 跑一次範例輸入,記錄 op |
| 支援動態控制流(if、迴圈) | ✅ | ⚠️ 只記錄該次走的路 |
| 對「奇怪 Python」容忍度 | 低(嚴格) | 高 |
| 適合 | 模型有 if/for 邏輯 | 純前向傳播、無動態分支 |

對 Ch03 那種簡單 CNN,兩種都能用,通常選 `script` 比較安全。

## torch.compile 在 Jetson 上的現況
- PyTorch 2.x 的 `torch.compile()` 用 **Triton** 後端做 GPU kernel 生成
- Triton 對 aarch64 (Jetson) 支援還不完整 — pip wheel 通常不含
- 因此本章 **跳過 torch.compile benchmark**,程式會偵測並 skip
- 想用的話,可以自編 Triton 或等 NVIDIA 釋出 Jetson 預編包

## 程式碼
- `bench_deploy.py` — Eager / jit.script / jit.trace 三種模式的延遲比較
- `test_deploy.py` — 各模式輸出一致性、save/load、速度測試

## 執行
```bash
/usr/bin/python3.10 ch12_deploy_speedup/bench_deploy.py
/usr/bin/python3.10 -m pytest ch12_deploy_speedup/
```

## 預期輸出(Orin Nano Super, TinyCNN, batch=1)
```
warmup ...
Eager       : 0.95 ms/iter
JIT script  : 0.78 ms/iter  (1.22x)
JIT trace   : 0.79 ms/iter  (1.20x)
```

## 為什麼 batch=1 反而看不出大差別
- TinyCNN 每張只跑幾十 μs,kernel launch overhead 蓋過實際運算
- batch 大、模型大時 JIT 才會明顯快
- 邊緣推論通常就是 batch=1 — 真正的加速主力其實是 **TensorRT**(下一步)

## 之後該走 TensorRT
若需要再快 2-5x,Jetson 上的正解是把 PyTorch 模型轉成 TensorRT engine:
- `torch.onnx.export()` → ONNX
- `trtexec --onnx=model.onnx --fp16 --saveEngine=model.trt`
- 用 NVIDIA `torch_tensorrt` 套件(JetPack 6 內建)
- 完整 TensorRT 教程超出本入門範圍,但你現在已經有夠強的基礎可以自學
