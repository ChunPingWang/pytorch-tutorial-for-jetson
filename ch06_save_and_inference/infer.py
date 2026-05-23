"""Ch06:載入 Ch03 訓練好的模型,對一張影像做推論。

如果 Ch03 沒跑過,會丟錯誤訊息提醒。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from ch03_first_cnn_mnist.model import TinyCNN


# 訓練時用的 normalize,推論必須一致
_TFM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])


def load_model(checkpoint_path: str, device: torch.device) -> TinyCNN:
    """從 state_dict 還原模型。"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"找不到 {checkpoint_path}。請先跑 Ch03 訓練:\n"
            f"  /usr/bin/python3.10 ch03_first_cnn_mnist/train.py --epochs 1"
        )
    model = TinyCNN().to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()                              # 切換到推論模式
    return model


def make_synthetic_digit() -> Image.Image:
    """造一張類似手寫 7 的合成圖(避免依賴外部素材)。

    純粹是為了 Ch06 示範用 — 真實場景會用 PIL.Image.open(path) 讀真實圖。
    """
    canvas = Image.new("L", (28, 28), color=0)
    px = canvas.load()
    # 畫個粗略的 7:上橫線 + 斜線
    for j in range(5, 23):
        px[j, 5] = 255
        px[j, 6] = 255
    for k, j in enumerate(range(22, 5, -1)):
        i = 6 + k
        if i < 26:
            px[j, i] = 255
            px[j - 1, i] = 255
    return canvas


@torch.no_grad()
def predict(model: TinyCNN, img: Image.Image, device: torch.device) -> dict:
    """完整的單張推論流程:前處理 -> forward -> softmax -> argmax。"""
    x = _TFM(img).unsqueeze(0).to(device)     # (1, 1, 28, 28)
    logits = model(x)
    probs = F.softmax(logits, dim=1)
    cls = int(probs.argmax(dim=1).item())
    conf = float(probs[0, cls].item())
    return {"class": cls, "confidence": conf, "probs": probs[0].tolist()}


def measure_latency(model: TinyCNN, device: torch.device, iters: int = 100) -> float:
    """測量單張推論的平均延遲(毫秒)。"""
    x = torch.randn(1, 1, 28, 28, device=device)
    # 暖機
    for _ in range(10):
        with torch.no_grad():
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(iters):
        with torch.no_grad():
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=os.path.expanduser("~/pytorch_tutorial_data/ch03_mnist_cnn.pt"),
    )
    parser.add_argument("--image", default=None, help="要推論的圖檔(不指定就用合成圖)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"裝置: {device}")
    print(f"載入權重: {args.checkpoint}")
    model = load_model(args.checkpoint, device)

    if args.image:
        img = Image.open(args.image)
        print(f"讀取影像: {args.image}")
    else:
        img = make_synthetic_digit()
        print("使用內建合成數字圖(類似 7)")

    result = predict(model, img, device)
    print(f"預測類別: {result['class']}   信心度: {result['confidence']:.4f}")

    lat = measure_latency(model, device)
    print(f"單張推論延遲: {lat:.2f} ms ({device})")


if __name__ == "__main__":
    main()
