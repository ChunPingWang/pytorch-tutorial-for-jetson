"""Ch00 測試:確保環境真的 OK,後續章節才有意義。"""
from __future__ import annotations

import platform

import pytest
import torch

from ch00_setup.verify_environment import gpu_matmul_smoke_test, hardware_info


def test_running_on_aarch64():
    """這份教程是針對 Jetson 設計的,跑在非 ARM 機器上可能會有意外。"""
    assert platform.machine() == "aarch64", (
        f"預期 aarch64 (Jetson),實際 {platform.machine()}"
    )


def test_torch_importable():
    assert torch.__version__, "torch 沒裝好"


def test_torch_not_cpu_only_wheel():
    """CPU-only wheel 的版本字串會包含 '+cpu'。Jetson 上要避開。"""
    assert "+cpu" not in torch.__version__, (
        "裝到了 CPU-only PyTorch wheel — "
        "請用 pypi.jetson-ai-lab.io/jp6/cu126 重新安裝"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="本機沒有 CUDA,跳過 GPU 檢查"
)
def test_orin_gpu_visible():
    info = hardware_info()
    assert info["cuda_available"] is True
    # Orin (含 Orin Nano / NX / AGX) 的計算能力都是 sm_87
    assert info["compute_capability"] == (8, 7), (
        f"預期 Orin sm_87,實際 {info['compute_capability']}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_gpu_matmul_runs_without_error():
    """如果 CUDA driver / kernel 有問題,這個 matmul 會炸。"""
    s = gpu_matmul_smoke_test(n=512)
    # 隨機矩陣相乘的總和應該是個有限的浮點數,不會是 NaN/Inf
    assert isinstance(s, float)
    assert s == s  # NaN != NaN
    assert abs(s) < 1e12
