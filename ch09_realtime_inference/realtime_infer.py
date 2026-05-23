"""Ch09:即時推論主迴圈。

讀幀 -> 前處理 -> 推論 -> 標註 -> 存檔(headless 友好)。
量測平均 FPS 與推論延遲。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
from torchvision import transforms

from ch03_first_cnn_mnist.model import TinyCNN
from ch09_realtime_inference.frame_source import auto_source


# 跟 Ch03 訓練時一致的前處理
_PREP = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])


def load_model(ckpt_path: str | None, device: torch.device) -> TinyCNN:
    """載入 Ch03 訓練好的模型;沒訓練過就用隨機初始化(只是要 demo pipeline)。"""
    model = TinyCNN().to(device).eval()
    if ckpt_path and os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"已載入 {ckpt_path}")
    else:
        print("未提供權重,使用隨機初始化的模型(僅做 pipeline 驗證)")
    return model


@torch.no_grad()
def infer_one(model: TinyCNN, frame_bgr: np.ndarray, device: torch.device) -> dict:
    """對一幀 BGR uint8 影像推論,回傳預測結果。"""
    x = _PREP(frame_bgr).unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    cls = int(probs.argmax(1).item())
    conf = float(probs[0, cls].item())
    return {"class": cls, "confidence": conf}


def annotate(frame: np.ndarray, result: dict, fps: float | None = None) -> np.ndarray:
    """把預測結果與 FPS 蓋在影像上。回傳新的影像(BGR)。"""
    out = frame.copy()
    label = f"pred={result['class']} conf={result['confidence']:.2f}"
    cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if fps is not None:
        cv2.putText(out, f"FPS={fps:.1f}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out


def run_loop(model: TinyCNN, source, device: torch.device, save_dir: str | None = None):
    """主迴圈:逐幀推論,量測平均 FPS。"""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    n = 0
    infer_total = 0.0
    t_start = time.time()
    last_result = None
    rolling_fps = None

    for i, frame in enumerate(source.frames()):
        t0 = time.time()
        result = infer_one(model, frame, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_total += (time.time() - t0)
        n += 1

        # rolling FPS:每 10 幀重算一次
        if n % 10 == 0:
            rolling_fps = n / (time.time() - t_start)

        last_result = result
        if save_dir and (i < 3 or i % 25 == 0):
            out = annotate(frame, result, rolling_fps)
            cv2.imwrite(os.path.join(save_dir, f"frame_{i:04d}.jpg"), out)

    elapsed = time.time() - t_start
    return {
        "n_frames": n,
        "wall_seconds": elapsed,
        "avg_fps": n / elapsed if elapsed > 0 else 0,
        "avg_infer_ms": (infer_total / n) * 1000 if n > 0 else 0,
        "last_result": last_result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["auto", "synthetic", "webcam"], default="synthetic")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument(
        "--checkpoint",
        default=os.path.expanduser("~/pytorch_tutorial_data/ch03_mnist_cnn.pt"),
    )
    parser.add_argument(
        "--save-dir",
        default=os.path.expanduser("~/pytorch_tutorial_data/ch09_annotated"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"裝置: {device}, 來源: {args.source}, 幀數: {args.frames}")

    model = load_model(args.checkpoint, device)
    source = auto_source(args.source, n_frames=args.frames)
    try:
        stats = run_loop(model, source, device, save_dir=args.save_dir)
    finally:
        source.close()

    print()
    print(f"處理 {stats['n_frames']} 幀,耗時 {stats['wall_seconds']:.2f}s")
    print(f"平均 FPS         : {stats['avg_fps']:.1f}")
    print(f"平均推論延遲     : {stats['avg_infer_ms']:.2f} ms/frame")
    print(f"標註影像存於      : {args.save_dir}")


if __name__ == "__main__":
    main()
