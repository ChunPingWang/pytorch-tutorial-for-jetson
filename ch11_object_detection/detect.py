"""Ch11:物件偵測 — 用 SSDLite + MobileNetV3 在 Jetson 上找出物件位置。"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import detection

from ch11_object_detection.coco_classes import name_for


DEMO_IMAGE_URL = "https://github.com/pytorch/hub/raw/master/images/dog.jpg"


def get_demo_image(data_root: str | None = None) -> str:
    """下載一張通用的測試圖(PyTorch hub 的 dog.jpg)。"""
    if data_root is None:
        data_root = os.path.expanduser("~/pytorch_tutorial_data")
    os.makedirs(data_root, exist_ok=True)
    target = os.path.join(data_root, "demo_dog.jpg")
    if not os.path.exists(target):
        print(f"下載 demo 圖 {DEMO_IMAGE_URL}")
        urllib.request.urlretrieve(DEMO_IMAGE_URL, target)
    return target


def load_detector(device: torch.device):
    """載入 pretrained SSDLite。首次會下載 ~14 MB。"""
    weights = detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = detection.ssdlite320_mobilenet_v3_large(weights=weights)
    model.to(device).eval()
    return model


@torch.no_grad()
def detect(model, pil_image: Image.Image, device: torch.device) -> dict:
    """對一張 PIL 圖跑 SSDLite,回傳 raw output dict(boxes/labels/scores)。"""
    # detection 模型吃 list of tensor,值域 [0,1],不需要 normalize
    tensor = transforms.functional.to_tensor(pil_image).to(device)
    outputs = model([tensor])
    return outputs[0]


def filter_by_score(output: dict, threshold: float = 0.5) -> list[dict]:
    """過濾掉信心度太低的預測,回傳乾淨的清單。"""
    boxes = output["boxes"].cpu().numpy()
    labels = output["labels"].cpu().numpy()
    scores = output["scores"].cpu().numpy()

    results = []
    for box, label, score in zip(boxes, labels, scores):
        if score < threshold:
            continue
        results.append({
            "box": box.tolist(),          # [x1, y1, x2, y2]
            "label_id": int(label),
            "label": name_for(int(label)),
            "score": float(score),
        })
    return results


def draw_detections(pil_image: Image.Image, dets: list[dict]) -> np.ndarray:
    """把 bbox 與類別名稱畫到影像上,回傳 BGR numpy(OpenCV 格式)。"""
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{d['label']} {d['score']:.2f}"
        cv2.putText(img, label, (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img


def measure_latency(model, sample_pil: Image.Image, device: torch.device, iters: int = 20) -> float:
    tensor = transforms.functional.to_tensor(sample_pil).to(device)
    # 暖機
    with torch.no_grad():
        for _ in range(3):
            model([tensor])
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(iters):
            model([tensor])
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="要偵測的圖檔(預設下載 demo dog.jpg)")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--output",
        default=os.path.expanduser("~/pytorch_tutorial_data/ch11_annotated.jpg"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"裝置: {device}")

    print("載入 SSDLite (COCO pretrained)")
    model = load_detector(device)

    img_path = args.image or get_demo_image()
    img = Image.open(img_path).convert("RGB")
    print(f"讀取 {img_path}  size={img.size}")

    raw = detect(model, img, device)
    dets = filter_by_score(raw, threshold=args.threshold)
    print(f"\n找到 {len(dets)} 個物件 (score > {args.threshold}):")
    for d in dets:
        b = d["box"]
        print(
            f"  {d['label']:15s} score={d['score']:.2f}  "
            f"bbox=({int(b[0])}, {int(b[1])}, {int(b[2])}, {int(b[3])})"
        )

    annotated = draw_detections(img, dets)
    cv2.imwrite(args.output, annotated)
    print(f"\n標註圖存於 {args.output}")

    lat = measure_latency(model, img, device)
    print(f"平均推論延遲: {lat:.1f} ms  ({1000/lat:.1f} FPS)")


if __name__ == "__main__":
    main()
