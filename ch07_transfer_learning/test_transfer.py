"""Ch07 測試:遷移學習模型結構、凍結邏輯、訓練 sanity check。"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from ch07_transfer_learning.transfer_learning import (
    build_model,
    count_total,
    count_trainable,
)


def test_feature_mode_only_trains_fc():
    """feature 模式應該只有最後 FC 是可訓練的。

    ResNet18 最後 FC 從 512 -> 2,參數 = 512*2 + 2 (bias) = 1026
    """
    model = build_model("feature", n_classes=2)
    trainable = count_trainable(model)
    assert trainable == 1026, f"預期 1026 可訓練參數,實際 {trainable}"
    total = count_total(model)
    assert total > 11_000_000, f"ResNet18 應該有 ~11M 參數,實際 {total}"


def test_finetune_mode_trains_everything():
    """finetune 模式所有參數都應該可訓練。"""
    model = build_model("finetune", n_classes=2)
    assert count_trainable(model) == count_total(model)


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        build_model("invalid_mode")


def test_replaced_fc_has_correct_output_shape():
    """替換後的 FC 輸出應該是我們指定的 n_classes,不是 ImageNet 的 1000。"""
    model = build_model("feature", n_classes=2)
    x = torch.randn(2, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 2), f"預期 (2,2),實際 {out.shape}"


def test_feature_mode_backbone_grads_are_none_after_backward():
    """feature 模式下 backbone 不應該有梯度。"""
    model = build_model("feature", n_classes=2)
    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([0, 1])
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    # 抽幾個 backbone 層檢查
    assert model.conv1.weight.grad is None
    assert model.layer4[0].conv1.weight.grad is None
    # FC 層應該有梯度
    assert model.fc.weight.grad is not None


def test_single_training_step_reduces_loss_feature_mode():
    """feature 模式跑幾步,loss 必須下降。"""
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("feature", n_classes=2).to(device)
    x = torch.randn(4, 3, 224, 224, device=device)
    y = torch.tensor([0, 1, 0, 1], device=device)

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.Adam(params, lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    loss_first = loss_fn(model(x), y).item()
    for _ in range(20):
        optim.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optim.step()
    loss_last = loss.item()
    assert loss_last < loss_first, f"{loss_first:.4f} -> {loss_last:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_model_runs_on_gpu():
    model = build_model("feature").cuda()
    x = torch.randn(1, 3, 224, 224, device="cuda")
    out = model(x)
    assert out.device.type == "cuda"
    assert out.shape == (1, 2)
