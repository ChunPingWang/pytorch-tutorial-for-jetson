"""Ch12:Eager / JIT script / JIT trace / torch.compile 延遲比較。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from ch03_first_cnn_mnist.model import TinyCNN


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_iters(fn, x, iters: int = 200, warmup: int = 20) -> float:
    """量測 fn(x) 平均耗時(毫秒)。"""
    for _ in range(warmup):
        fn(x)
    cuda_sync()
    t0 = time.time()
    for _ in range(iters):
        fn(x)
    cuda_sync()
    return (time.time() - t0) / iters * 1000.0


def try_torch_compile(model, x) -> tuple[bool, str | float]:
    """嘗試 torch.compile;Jetson 通常沒 Triton,失敗時回傳 (False, 錯誤原因)。"""
    try:
        compiled = torch.compile(model)
        # 觸發實際編譯
        _ = compiled(x)
        ms = time_iters(compiled, x)
        return True, ms
    except Exception as e:
        return False, type(e).__name__


def build_models(device: torch.device):
    """同一個 TinyCNN,包裝成 4 種執行模式。"""
    eager = TinyCNN().to(device).eval()

    # JIT script:靜態分析程式碼
    scripted = torch.jit.script(eager)

    # JIT trace:用範例輸入記錄一次
    sample = torch.randn(1, 1, 28, 28, device=device)
    traced = torch.jit.trace(eager, sample)

    return {"eager": eager, "jit_script": scripted, "jit_trace": traced}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"裝置: {device}")
    print(f"模型: TinyCNN  輸入: (1, 1, 28, 28)\n")

    x = torch.randn(1, 1, 28, 28, device=device)
    models = build_models(device)

    # 先驗證三種模式輸出一致
    with torch.no_grad():
        outs = {n: m(x) for n, m in models.items()}
    base = outs["eager"]
    for n, o in outs.items():
        diff = (o - base).abs().max().item()
        print(f"  {n:12s} 輸出 max diff vs eager = {diff:.2e}")

    print()
    print("warmup ...")
    baseline = None
    for name, model in models.items():
        ms = time_iters(model.__call__ if hasattr(model, "__call__") else model, x)
        if baseline is None:
            baseline = ms
            print(f"  {name:12s}: {ms:.3f} ms/iter  (baseline)")
        else:
            print(f"  {name:12s}: {ms:.3f} ms/iter  ({baseline/ms:.2f}x)")

    print()
    print("torch.compile (Jetson 通常缺 Triton,可能 skip) ...")
    ok, info = try_torch_compile(TinyCNN().to(device).eval(), x)
    if ok:
        print(f"  torch.compile: {info:.3f} ms/iter  ({baseline/info:.2f}x)")
    else:
        print(f"  torch.compile: 不可用(原因: {info})")


if __name__ == "__main__":
    main()
