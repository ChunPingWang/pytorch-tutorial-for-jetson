"""Jetson + PyTorch 環境健康檢查。

直接執行會列印硬體與 PyTorch 設定;用來確認 GPU 真的能跑 CUDA kernel。
"""
from __future__ import annotations

import platform

import torch


def hardware_info() -> dict:
    """收集 Jetson / PyTorch 環境資訊。"""
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_built": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if info["cuda_available"]:
        info["device_name"] = torch.cuda.get_device_name(0)
        info["compute_capability"] = torch.cuda.get_device_capability(0)
        info["cudnn"] = torch.backends.cudnn.version()
        # Jetson 是 unified memory,total_memory 反映的是系統可分配給 GPU 的上限。
        info["total_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 2
        )
    return info


def gpu_matmul_smoke_test(n: int = 1024) -> float:
    """在 GPU 上做一次 NxN 矩陣乘法,回傳結果的總和(只是要確認 kernel 真的有跑)。

    Orin 的 Ampere GPU 對 FP32 矩陣乘法已經夠快;若 cuda 不可用就退回 CPU。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(n, n, device=device)
    y = x @ x.T
    if device == "cuda":
        torch.cuda.synchronize()
    return float(y.sum().item())


def main() -> None:
    info = hardware_info()
    for k, v in info.items():
        print(f"{k:20s}: {v}")

    print()
    print("跑 GPU 矩陣乘法煙霧測試 ...")
    s = gpu_matmul_smoke_test()
    print(f"sum(X @ X.T) = {s:.2f}")
    if info["cuda_available"]:
        print("OK — Jetson GPU 已成功啟用 PyTorch CUDA backend")
    else:
        print("警告:CUDA 不可用,後續章節會跑得很慢")


if __name__ == "__main__":
    main()
