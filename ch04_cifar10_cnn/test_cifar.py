"""Ch04 測試:模型 shape、data augmentation、overfit sanity check。"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from ch04_cifar10_cnn.model import SmallCNN, conv_block
from ch04_cifar10_cnn.train import get_transforms


def test_conv_block_output_shape():
    block = conv_block(3, 16)
    x = torch.randn(2, 3, 16, 16)
    out = block(x)
    assert out.shape == (2, 16, 8, 8), f"預期 (2,16,8,8),實際 {out.shape}"


def test_model_output_shape():
    model = SmallCNN()
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10)


def test_model_parameter_count_reasonable():
    n = SmallCNN.count_parameters(SmallCNN())
    assert 200_000 < n < 600_000, f"參數量異常: {n}"


def test_train_transform_randomizes():
    """訓練增強應該對相同圖回傳不同結果(因為有隨機翻轉/裁切)。"""
    train_tfm, _ = get_transforms()
    # 用 PIL Image。建一張 32x32 RGB 漸層
    from PIL import Image
    arr = (torch.arange(32 * 32 * 3).view(32, 32, 3) % 255).to(torch.uint8).numpy()
    img = Image.fromarray(arr)

    torch.manual_seed(1)
    a = train_tfm(img)
    torch.manual_seed(2)
    b = train_tfm(img)
    # 不太可能完全相同(隨機裁切 + 翻轉)
    assert not torch.equal(a, b), "data augmentation 沒生效"


def test_test_transform_is_deterministic():
    """測試 transform 不應該有隨機性。"""
    _, test_tfm = get_transforms()
    from PIL import Image
    arr = (torch.arange(32 * 32 * 3).view(32, 32, 3) % 255).to(torch.uint8).numpy()
    img = Image.fromarray(arr)

    a = test_tfm(img)
    b = test_tfm(img)
    assert torch.equal(a, b)


def test_can_overfit_tiny_batch():
    """SmallCNN 應該能對 8 張隨機圖完全過擬合。"""
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN().to(device)
    x = torch.randn(8, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (8,), device=device)

    optim = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(300):
        optim.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optim.step()

    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(1)
    assert (pred == y).float().mean().item() >= 0.75, (
        f"應該能記住大部分,實際正確率 {(pred == y).float().mean().item():.2f}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_model_runs_on_gpu():
    model = SmallCNN().cuda()
    x = torch.randn(2, 3, 32, 32, device="cuda")
    out = model(x)
    assert out.device.type == "cuda"
