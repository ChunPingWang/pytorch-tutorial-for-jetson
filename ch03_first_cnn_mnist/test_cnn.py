"""Ch03 測試:模型形狀、單步訓練可下降、能過擬合小 batch。

不會跑完整 MNIST(那要 ~30 秒),改用合成資料快速驗證。
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from ch03_first_cnn_mnist.model import TinyCNN


def test_model_output_shape():
    model = TinyCNN()
    x = torch.randn(4, 1, 28, 28)        # batch 4
    out = model(x)
    assert out.shape == (4, 10), f"預期 (4,10),實際 {out.shape}"


def test_model_parameter_count_in_expected_range():
    """確保模型沒被改太大(Jetson 上應保持小型)。"""
    n = TinyCNN.count_parameters(TinyCNN())
    # 設計上應該在 50k 左右(8*9 + 16*72 + 64*784 + 64*10 ~ 51k)
    assert 30_000 < n < 100_000, f"參數量異常: {n}"


def test_single_training_step_reduces_loss():
    """跑一次 forward + backward + step,loss 必須下降。

    這是最基本的訓練流程健康檢查 — 如果這個失敗,後面跑真實 MNIST 也不會學。
    """
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN().to(device)
    x = torch.randn(8, 1, 28, 28, device=device)
    y = torch.randint(0, 10, (8,), device=device)

    optim = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    loss_before = loss_fn(model(x), y).item()
    for _ in range(20):
        optim.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optim.step()
    loss_after = loss.item()

    assert loss_after < loss_before, (
        f"訓練後 loss 沒下降: {loss_before:.4f} -> {loss_after:.4f}"
    )


def test_can_overfit_tiny_batch():
    """模型應該能對 4 張隨機圖完全過擬合(準確率 100%)。

    這個測試確認反向傳播、權重更新、模型容量都正常 — 是 Karpathy 推薦的
    'overfit a single batch' 健康檢查。
    """
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN().to(device)
    x = torch.randn(4, 1, 28, 28, device=device)
    y = torch.tensor([0, 1, 2, 3], device=device)

    optim = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(200):
        optim.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optim.step()

    pred = model(x).argmax(dim=1)
    assert torch.equal(pred, y), f"應該完全記住,實際預測 {pred.tolist()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_model_runs_on_gpu():
    model = TinyCNN().cuda()
    x = torch.randn(2, 1, 28, 28, device="cuda")
    out = model(x)
    assert out.device.type == "cuda"
    assert out.shape == (2, 10)
