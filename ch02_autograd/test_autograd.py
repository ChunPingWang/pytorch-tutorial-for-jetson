"""Ch02 測試:驗證梯度數值正確、訓練能收斂。"""
from __future__ import annotations

import pytest
import torch

from ch02_autograd.autograd_demo import (
    autograd_gradient_example,
    chained_function_grad,
    make_dataset,
    manual_gradient_example,
    train_linear_regression,
)


def test_manual_and_autograd_match():
    f_m, g_m = manual_gradient_example()
    f_a, g_a = autograd_gradient_example()
    assert f_m == f_a == 9.0
    assert g_m == g_a == 6.0


def test_chain_rule_gradient():
    r = chained_function_grad()
    assert pytest.approx(r["dy_dx"], rel=1e-5) == r["expected"]


def test_dataset_shape():
    x, y = make_dataset(n=50)
    assert x.shape == (50, 1)
    assert y.shape == (50, 1)


def test_linear_regression_converges_cpu():
    out = train_linear_regression(n_steps=300, lr=0.1, device="cpu")
    assert abs(out["w"] - 2.0) < 0.1, f"w 沒收斂到 2.0,目前 {out['w']}"
    assert abs(out["b"] - 1.0) < 0.1, f"b 沒收斂到 1.0,目前 {out['b']}"
    assert out["final_loss"] < 0.05


def test_loss_decreases_monotonically_on_average():
    """頭 10 步的平均 loss 應該大於最後 10 步 — 確保 SGD 真的在學。"""
    out = train_linear_regression(n_steps=200, lr=0.1, device="cpu")
    hist = out["loss_history"]
    head = sum(hist[:10]) / 10
    tail = sum(hist[-10:]) / 10
    assert tail < head, "loss 沒下降,訓練可能壞了"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_linear_regression_converges_on_gpu():
    """同樣的訓練在 GPU 上也要收斂到差不多的結果。"""
    out = train_linear_regression(n_steps=300, lr=0.1, device="cuda")
    assert abs(out["w"] - 2.0) < 0.1
    assert abs(out["b"] - 1.0) < 0.1


def test_zero_grad_actually_zeros():
    """常見錯誤:忘記呼叫 zero_grad,梯度會累加。"""
    x = torch.tensor(2.0, requires_grad=True)
    (x ** 2).backward()
    assert x.grad.item() == 4.0
    (x ** 2).backward()                   # 沒 zero_grad
    assert x.grad.item() == 8.0, "梯度應該累加成 8"
    x.grad.zero_()
    (x ** 2).backward()
    assert x.grad.item() == 4.0
