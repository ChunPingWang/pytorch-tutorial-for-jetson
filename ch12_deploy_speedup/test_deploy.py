"""Ch12 測試:不同部署模式的輸出一致性與 save/load。"""
from __future__ import annotations

import os
import tempfile

import pytest
import torch

from ch03_first_cnn_mnist.model import TinyCNN
from ch12_deploy_speedup.bench_deploy import build_models, try_torch_compile


@pytest.fixture(scope="module")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_jit_script_output_matches_eager(device):
    torch.manual_seed(0)
    model = TinyCNN().to(device).eval()
    scripted = torch.jit.script(model)
    x = torch.randn(2, 1, 28, 28, device=device)
    with torch.no_grad():
        a = model(x)
        b = scripted(x)
    assert torch.allclose(a, b, atol=1e-6)


def test_jit_trace_output_matches_eager(device):
    torch.manual_seed(0)
    model = TinyCNN().to(device).eval()
    sample = torch.randn(1, 1, 28, 28, device=device)
    traced = torch.jit.trace(model, sample)
    x = torch.randn(4, 1, 28, 28, device=device)
    with torch.no_grad():
        a = model(x)
        b = traced(x)
    assert torch.allclose(a, b, atol=1e-6)


def test_jit_script_can_save_and_load(device):
    """JIT 模型可以 save/load,並且 load 後仍然產生相同結果。"""
    model = TinyCNN().to(device).eval()
    scripted = torch.jit.script(model)
    x = torch.randn(2, 1, 28, 28, device=device)
    with torch.no_grad():
        a = scripted(x)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp = f.name
    try:
        scripted.save(tmp)
        loaded = torch.jit.load(tmp, map_location=device)
        with torch.no_grad():
            b = loaded(x)
        assert torch.equal(a, b)
    finally:
        os.remove(tmp)


def test_build_models_returns_three_variants(device):
    models = build_models(device)
    assert set(models.keys()) == {"eager", "jit_script", "jit_trace"}


def test_torch_compile_either_works_or_fails_gracefully(device):
    """torch.compile 在 Jetson 上常因 Triton 缺失而失敗。

    我們不要求它一定 work,只要求失敗時不會炸到上層。
    """
    if device.type != "cuda":
        pytest.skip("torch.compile 主要受惠 GPU")
    model = TinyCNN().to(device).eval()
    x = torch.randn(1, 1, 28, 28, device=device)
    ok, info = try_torch_compile(model, x)
    # 不論 ok 是 True 或 False,都應該不 raise
    assert isinstance(ok, bool)
    if not ok:
        assert isinstance(info, str), "失敗時應該回傳錯誤名稱字串"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_scripted_model_runs_on_gpu():
    model = TinyCNN().cuda().eval()
    scripted = torch.jit.script(model)
    x = torch.randn(1, 1, 28, 28, device="cuda")
    out = scripted(x)
    assert out.device.type == "cuda"
    assert out.shape == (1, 10)
