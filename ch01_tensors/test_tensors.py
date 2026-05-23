"""Ch01 測試:把每個概念變成可驗證的斷言。"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ch01_tensors.tensor_basics import (
    basic_attributes,
    broadcasting_demo,
    dtype_demo,
    indexing_demo,
    make_tensors,
    matmul_demo,
    numpy_interop,
    reduction_demo,
    reshape_demo,
)


def test_make_tensors_shapes_correct():
    a, b, c, d, e, f, g = make_tensors()
    assert a.shape == (3,)
    assert b.shape == (2, 3) and b.sum() == 0
    assert c.shape == (2, 3) and c.sum() == 6
    assert d.tolist() == [0, 2, 4, 6, 8]
    assert e.shape == (5,) and torch.isclose(e[-1], torch.tensor(1.0))
    assert f.shape == (3, 3)
    assert torch.equal(g, torch.eye(3))


def test_basic_attributes_returns_keys():
    info = basic_attributes(torch.zeros(2, 3))
    assert info == {"shape": (2, 3), "dtype": torch.float32, "device": "cpu"}


def test_dtype_demo_is_float16():
    t = dtype_demo()
    assert t.dtype == torch.float16


def test_reshape_view_consistent():
    a, b = reshape_demo()
    assert a.shape == (3, 4)
    assert b.shape == (2, 6)
    # view 不複製記憶體,改 a 也會影響來源(這裡只檢查 shape 正確)
    assert a.numel() == b.numel() == 12


def test_indexing_demo_includes_expected_values():
    out = indexing_demo()
    # 第 1 列 = [5,6,7,8,9],大於 10 的 = [11..19]
    expected = list(range(5, 10)) + list(range(11, 20))
    assert out.tolist() == expected


def test_broadcasting_result_shape():
    c = broadcasting_demo()
    assert c.shape == (3, 4)
    # 廣播後 c[i,j] = i + j
    for i in range(3):
        for j in range(4):
            assert c[i, j].item() == i + j


def test_reduction_values():
    r = reduction_demo()
    assert r["sum"] == 10.0
    assert r["mean"] == 2.5
    assert r["max"] == 4.0
    assert r["argmax"] == 3       # flatten 後第 4 個元素(0-indexed)
    assert r["row_sum"] == [3.0, 7.0]


def test_matmul_shape_and_device():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = matmul_demo(device)
    assert r.shape == (64, 32)
    assert r.device.type == device


def test_numpy_shares_memory():
    """torch.from_numpy 不複製 — 修改 tensor 會影響原 numpy array。"""
    n, t = numpy_interop()
    assert n[0] == 999.0
    assert isinstance(t, torch.Tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_can_move_tensor_between_cpu_and_gpu():
    cpu = torch.arange(10).float()
    gpu = cpu.to("cuda")
    back = gpu.to("cpu")
    assert gpu.device.type == "cuda"
    assert torch.equal(cpu, back)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_gpu_matmul_matches_cpu_within_tolerance():
    """GPU 浮點與 CPU 不會完全相等,但應該在容許誤差內。"""
    torch.manual_seed(0)
    a = torch.randn(32, 64)
    b = torch.randn(64, 16)
    c_cpu = a @ b
    c_gpu = (a.cuda() @ b.cuda()).cpu()
    assert torch.allclose(c_cpu, c_gpu, atol=1e-4, rtol=1e-4)
