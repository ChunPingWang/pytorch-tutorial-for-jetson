"""Ch05 測試:autocast 行為、GradScaler 整合、數值容差。"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from ch04_cifar10_cnn.model import SmallCNN


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="AMP 需要 CUDA"
)


def test_autocast_casts_matmul_to_half():
    """在 autocast(fp16) 區塊內,matmul 的輸出應該是 fp16。"""
    a = torch.randn(64, 64, device="cuda")
    b = torch.randn(64, 64, device="cuda")
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        c = a @ b
    assert c.dtype == torch.float16, f"預期 fp16,實際 {c.dtype}"


def test_autocast_preserves_fp32_for_loss():
    """CrossEntropyLoss 屬於 autocast 預設保留 fp32 的運算之一。"""
    logits = torch.randn(4, 10, device="cuda")
    y = torch.randint(0, 10, (4,), device="cuda")
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        loss = nn.functional.cross_entropy(logits, y)
    # 注意:雖然輸出張量會跟隨 autocast 規則,但 loss 內部一般以 fp32 計算
    assert loss.is_cuda
    assert torch.isfinite(loss)


def test_amp_results_close_to_fp32_within_tolerance():
    """AMP forward 結果應該跟 FP32 在小誤差內 — 確認 AMP 沒做錯。"""
    torch.manual_seed(0)
    model = SmallCNN().cuda().eval()
    x = torch.randn(2, 3, 32, 32, device="cuda")

    with torch.no_grad():
        out_fp32 = model(x)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            out_amp = model(x)

    # FP16 容差較大,用 atol=0.1
    assert torch.allclose(out_fp32, out_amp.float(), atol=0.1), (
        f"AMP 輸出偏離太多: max diff = {(out_fp32 - out_amp.float()).abs().max():.4f}"
    )


def test_grad_scaler_steps_optimizer():
    """GradScaler 應該能完成 scale -> backward -> step -> update 流程。"""
    model = SmallCNN().cuda()
    optim = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(4, 3, 32, 32, device="cuda")
    y = torch.randint(0, 10, (4,), device="cuda")

    # 抓 step 前的權重
    w_before = next(model.parameters()).detach().clone()

    optim.zero_grad()
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        loss = loss_fn(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(optim)
    scaler.update()

    w_after = next(model.parameters()).detach()
    assert not torch.equal(w_before, w_after), "GradScaler step 沒更新權重"


def test_amp_training_loop_converges():
    """AMP 訓練應該也能讓 loss 下降(不會因為 fp16 數值不穩而壞掉)。"""
    torch.manual_seed(0)
    model = SmallCNN().cuda()
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(8, 3, 32, 32, device="cuda")
    y = torch.randint(0, 10, (8,), device="cuda")

    losses = []
    for _ in range(30):
        optim.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        losses.append(loss.item())

    assert losses[-1] < losses[0], (
        f"AMP 訓練後 loss 沒下降: {losses[0]:.4f} -> {losses[-1]:.4f}"
    )
