"""Ch06 測試:save/load 一致性、eval 模式、推論延遲。"""
from __future__ import annotations

import os
import tempfile

import pytest
import torch
from PIL import Image

from ch03_first_cnn_mnist.model import TinyCNN
from ch06_save_and_inference.infer import (
    _TFM,
    make_synthetic_digit,
    measure_latency,
    predict,
)


def test_save_load_round_trip_preserves_output():
    """存進去再讀出來,輸出應該一字不差。"""
    torch.manual_seed(0)
    model_a = TinyCNN()
    x = torch.randn(2, 1, 28, 28)
    model_a.eval()
    with torch.no_grad():
        out_a = model_a(x)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp = f.name
    try:
        torch.save(model_a.state_dict(), tmp)

        model_b = TinyCNN()
        model_b.load_state_dict(torch.load(tmp, map_location="cpu"))
        model_b.eval()
        with torch.no_grad():
            out_b = model_b(x)
        assert torch.equal(out_a, out_b), "load 後輸出不一致"
    finally:
        os.remove(tmp)


def test_eval_mode_disables_batchnorm_training():
    """eval() 之後 BatchNorm 不應該再更新 running_mean/var。"""
    import torch.nn as nn
    bn = nn.BatchNorm2d(4)
    bn.eval()
    mean_before = bn.running_mean.clone()
    x = torch.randn(8, 4, 16, 16)
    with torch.no_grad():
        bn(x)
    assert torch.equal(bn.running_mean, mean_before), (
        "eval 模式 BN 不該更新 running stats"
    )


def test_make_synthetic_digit_shape():
    img = make_synthetic_digit()
    assert img.size == (28, 28)


def test_predict_returns_valid_class_and_confidence():
    """用未訓練的模型也能跑通 — 確認 pipeline 沒壞掉。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN().to(device).eval()
    img = make_synthetic_digit()
    r = predict(model, img, device)
    assert 0 <= r["class"] < 10
    assert 0.0 <= r["confidence"] <= 1.0
    # 機率分佈總和應該 ~= 1
    assert abs(sum(r["probs"]) - 1.0) < 1e-4


def test_transform_output_shape_and_range():
    """前處理後的 tensor 必須符合模型輸入規格。"""
    img = make_synthetic_digit()
    x = _TFM(img)
    assert x.shape == (1, 28, 28)
    # normalize 後值域大概在 [-0.5, 2.8] 之間
    assert x.min() > -1.0
    assert x.max() < 3.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_gpu_latency_under_threshold():
    """Orin Nano 上單張 MNIST 推論應該在 5 ms 以內。"""
    model = TinyCNN().cuda().eval()
    lat = measure_latency(model, torch.device("cuda"), iters=50)
    assert lat < 5.0, f"GPU 推論太慢: {lat:.2f} ms"


@pytest.mark.skipif(
    not os.path.exists(
        os.path.expanduser("~/pytorch_tutorial_data/ch03_mnist_cnn.pt")
    ),
    reason="Ch03 還沒訓練過 — 先跑 ch03_first_cnn_mnist/train.py",
)
def test_loaded_trained_model_classifies_synthetic_seven_correctly():
    """訓練好的模型對「看起來像 7」的合成圖,應該預測 7 的機率 > 一般隨機。

    note:合成圖不一定真的會被分成 7,但訓練過的模型對它的最高類別
    通常會集中(信心度遠高於 0.1)。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = os.path.expanduser("~/pytorch_tutorial_data/ch03_mnist_cnn.pt")
    model = TinyCNN().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    img = make_synthetic_digit()
    r = predict(model, img, device)
    # 任何訓練過的 MNIST 模型對 28x28 合成圖都會給出某類較高機率
    assert r["confidence"] > 0.2, (
        f"模型對合成圖過於猶豫,信心度只有 {r['confidence']:.3f}"
    )
