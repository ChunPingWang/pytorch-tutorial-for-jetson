"""Ch09 測試:幀來源、推論 pipeline、FPS 量測。"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch

from ch03_first_cnn_mnist.model import TinyCNN
from ch09_realtime_inference.frame_source import (
    SyntheticFrameSource,
    auto_source,
)
from ch09_realtime_inference.realtime_infer import annotate, infer_one, run_loop


def test_synthetic_source_yields_correct_shape_and_count():
    src = SyntheticFrameSource(width=160, height=120, n_frames=5)
    frames = list(src.frames())
    assert len(frames) == 5
    for f in frames:
        assert f.shape == (120, 160, 3)
        assert f.dtype == np.uint8


def test_synthetic_frames_vary_over_time():
    """合成幀應該每幀不同 — 模擬攝影機畫面在變化。"""
    src = SyntheticFrameSource(n_frames=3)
    f0, f1, f2 = list(src.frames())
    assert not np.array_equal(f0, f1)
    assert not np.array_equal(f1, f2)


def test_auto_source_falls_back_to_synthetic_when_no_webcam():
    """沒接 webcam 時應該 silently 降回合成幀,不該炸。"""
    src = auto_source("auto", n_frames=2)
    # 不管哪一種,frames() 都應該能拿到 2 張
    frames = list(src.frames())
    src.close()
    assert len(frames) <= 2 and len(frames) >= 1


def test_infer_one_returns_valid_prediction():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN().to(device).eval()
    frame = (np.random.rand(120, 160, 3) * 255).astype(np.uint8)
    r = infer_one(model, frame, device)
    assert 0 <= r["class"] <= 9
    assert 0.0 <= r["confidence"] <= 1.0


def test_annotate_does_not_modify_input():
    """annotate 應該回傳新影像,不該改到原本的 frame。"""
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    original = frame.copy()
    out = annotate(frame, {"class": 7, "confidence": 0.95}, fps=30.5)
    assert np.array_equal(frame, original), "annotate 不該修改輸入"
    assert out.shape == frame.shape
    # 標註應該寫入像素(out 不全為 0)
    assert out.sum() > 0


def test_run_loop_completes_and_reports_stats():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN().to(device).eval()
    src = SyntheticFrameSource(width=160, height=120, n_frames=15)
    with tempfile.TemporaryDirectory() as tmp:
        stats = run_loop(model, src, device, save_dir=tmp)
        # 應該至少有幾張 annotated 影像被存
        saved = os.listdir(tmp)
        assert len(saved) >= 1

    assert stats["n_frames"] == 15
    assert stats["wall_seconds"] > 0
    assert stats["avg_fps"] > 0
    assert stats["avg_infer_ms"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_gpu_inference_is_fast_enough_for_realtime():
    """Orin Nano 跑 TinyCNN 應該遠超 30 FPS。"""
    device = torch.device("cuda")
    model = TinyCNN().to(device).eval()
    src = SyntheticFrameSource(width=320, height=240, n_frames=30)
    stats = run_loop(model, src, device)
    assert stats["avg_fps"] > 30, f"FPS 太低: {stats['avg_fps']:.1f}"
