"""Ch05:FP32 vs AMP 速度比較。

直接執行會列出兩種 workload 的 FP32 / AMP 時間 — 在 Orin Nano 上 AMP 應該明顯快。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from ch04_cifar10_cnn.model import SmallCNN


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_matmul(n: int = 2048, iters: int = 20, use_amp: bool = False) -> float:
    """NxN matmul 平均耗時(毫秒)。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)

    # 暖機 — 第一次 kernel launch 通常會偏慢
    for _ in range(3):
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _ = a @ b
        else:
            _ = a @ b
    cuda_sync()

    t0 = time.time()
    for _ in range(iters):
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                c = a @ b
        else:
            c = a @ b
    cuda_sync()
    dt = (time.time() - t0) / iters * 1000.0
    return dt


def benchmark_training_step(use_amp: bool, batch_size: int = 128, iters: int = 20) -> float:
    """模擬一次 CNN 訓練 step(forward + backward + step)的平均耗時。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallCNN().to(device)
    optim = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (batch_size,), device=device)

    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # 暖機
    for _ in range(3):
        optim.zero_grad()
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            loss = loss_fn(model(x), y)
            loss.backward()
            optim.step()
    cuda_sync()

    t0 = time.time()
    for _ in range(iters):
        optim.zero_grad()
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            loss = loss_fn(model(x), y)
            loss.backward()
            optim.step()
    cuda_sync()
    dt = (time.time() - t0) / iters * 1000.0
    return dt


def main():
    if not torch.cuda.is_available():
        print("沒有 CUDA — AMP 比較在 CPU 上沒意義,跳過。")
        return

    print("=== matmul 2048x2048 ===")
    fp32 = benchmark_matmul(2048, use_amp=False)
    amp = benchmark_matmul(2048, use_amp=True)
    print(f"  FP32 : {fp32:6.2f} ms")
    print(f"  AMP  : {amp:6.2f} ms  ({fp32/amp:.2f}x)")

    print("\n=== CNN training step (SmallCNN, batch=128) ===")
    fp32 = benchmark_training_step(use_amp=False)
    amp = benchmark_training_step(use_amp=True)
    print(f"  FP32 : {fp32:6.2f} ms")
    print(f"  AMP  : {amp:6.2f} ms  ({fp32/amp:.2f}x)")


if __name__ == "__main__":
    main()
