"""Ch11 測試:detector 輸出格式、score 過濾、bbox 範圍。"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from ch11_object_detection.coco_classes import (
    COCO_INSTANCE_CATEGORY_NAMES,
    name_for,
)
from ch11_object_detection.detect import (
    detect,
    draw_detections,
    filter_by_score,
    load_detector,
)


def _make_test_image(w: int = 320, h: int = 240) -> Image.Image:
    """造一張不重要的 RGB 圖,只是要餵給 detector。"""
    arr = (np.random.RandomState(0).rand(h, w, 3) * 255).astype(np.uint8)
    return Image.fromarray(arr)


@pytest.fixture(scope="module")
def detector():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_detector(device), device


def test_coco_names_table_size():
    assert len(COCO_INSTANCE_CATEGORY_NAMES) == 91
    assert COCO_INSTANCE_CATEGORY_NAMES[0] == "__background__"
    assert "person" in COCO_INSTANCE_CATEGORY_NAMES
    assert "dog" in COCO_INSTANCE_CATEGORY_NAMES


def test_name_for_handles_out_of_range():
    assert name_for(999) == "id_999"
    assert name_for(1) == "person"


def test_detector_output_has_expected_keys(detector):
    model, device = detector
    img = _make_test_image()
    out = detect(model, img, device)
    assert isinstance(out, dict)
    for key in ("boxes", "labels", "scores"):
        assert key in out, f"detection 輸出缺 {key}"


def test_detector_output_tensor_shapes_consistent(detector):
    model, device = detector
    img = _make_test_image()
    out = detect(model, img, device)
    n = out["boxes"].shape[0]
    assert out["boxes"].shape == (n, 4)
    assert out["labels"].shape == (n,)
    assert out["scores"].shape == (n,)


def test_filter_by_score_drops_low_confidence(detector):
    """造一個假輸出,確認過濾邏輯正確。"""
    fake_out = {
        "boxes": torch.tensor([[0, 0, 10, 10], [0, 0, 5, 5], [0, 0, 20, 20]], dtype=torch.float),
        "labels": torch.tensor([1, 2, 3]),
        "scores": torch.tensor([0.9, 0.3, 0.7]),
    }
    kept = filter_by_score(fake_out, threshold=0.5)
    assert len(kept) == 2
    scores = sorted(k["score"] for k in kept)
    assert scores[0] == pytest.approx(0.7, rel=1e-4)
    assert scores[1] == pytest.approx(0.9, rel=1e-4)


def test_filter_includes_label_name():
    fake_out = {
        "boxes": torch.tensor([[0, 0, 1, 1]], dtype=torch.float),
        "labels": torch.tensor([18]),       # 18 = dog
        "scores": torch.tensor([0.99]),
    }
    kept = filter_by_score(fake_out, threshold=0.5)
    assert kept[0]["label"] == "dog"
    assert kept[0]["label_id"] == 18


def test_draw_detections_returns_bgr_image_of_same_size():
    img = _make_test_image(w=160, h=120)
    dets = [{"box": [10, 10, 50, 50], "label": "dog", "score": 0.9}]
    out = draw_detections(img, dets)
    assert out.shape == (120, 160, 3)
    assert out.dtype == np.uint8


def test_detected_boxes_are_within_image(detector):
    """所有 bbox 座標應該在影像範圍內(且 x1<x2, y1<y2)。"""
    model, device = detector
    img = _make_test_image(w=320, h=240)
    out = detect(model, img, device)
    boxes = out["boxes"].cpu().numpy()
    for x1, y1, x2, y2 in boxes:
        assert 0 <= x1 < x2 <= 320 + 1   # 允許一點 floating 誤差
        assert 0 <= y1 < y2 <= 240 + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無 CUDA")
def test_gpu_detection_completes_within_reasonable_time(detector):
    """SSDLite 在 Orin Nano 上 PyTorch eager 模式單張延遲應該 < 300 ms。

    若要真實時間 (~25 FPS),需 TensorRT 加速 — 那是進階主題。
    """
    import time
    model, device = detector
    img = _make_test_image(w=320, h=240)
    for _ in range(3):
        detect(model, img, device)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        detect(model, img, device)
    torch.cuda.synchronize()
    avg_ms = (time.time() - t0) / 10 * 1000
    assert avg_ms < 300, f"SSDLite 太慢: {avg_ms:.1f} ms"
