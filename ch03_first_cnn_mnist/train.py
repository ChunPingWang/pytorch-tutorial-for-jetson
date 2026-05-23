"""Ch03:在 Jetson Orin Nano 上訓練 TinyCNN 認手寫數字。

第一次執行會自動下載 MNIST(~12 MB)到 ~/pytorch_tutorial_data。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# 讓 `python ch03_first_cnn_mnist/train.py` 直接執行時也能找到 package。
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ch03_first_cnn_mnist.model import TinyCNN


def get_dataloaders(data_root: str, batch_size: int = 128):
    """MNIST 資料載入。

    Normalize 用 MNIST 標準 (mean=0.1307, std=0.3081),這是 PyTorch 教程的慣例,
    讓輸入分佈接近 0 均值、單位方差,訓練更穩定。
    """
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST(data_root, train=True, download=True, transform=tfm)
    val_ds = datasets.MNIST(data_root, train=False, download=True, transform=tfm)

    # Jetson 提示:num_workers=2、pin_memory=False
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=512, shuffle=False,
        num_workers=2, pin_memory=False,
    )
    return train_loader, val_loader


def train_one_epoch(model, loader, optim, loss_fn, device):
    model.train()
    total_loss = 0.0
    n_seen = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        optim.zero_grad()
        loss.backward()
        optim.step()
        total_loss += loss.item() * x.size(0)
        n_seen += x.size(0)
    return total_loss / n_seen


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """回傳整個驗證集的準確率(0~1)。"""
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--data-root",
        default=os.path.expanduser("~/pytorch_tutorial_data"),
    )
    parser.add_argument("--save", default="ch03_mnist_cnn.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"裝置: {device}")

    train_loader, val_loader = get_dataloaders(args.data_root, args.batch_size)

    model = TinyCNN().to(device)
    print(f"模型參數量: {TinyCNN.count_parameters(model):,}")

    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optim, loss_fn, device)
        val_acc = evaluate(model, val_loader, device)
        dt = time.time() - t0
        print(
            f"epoch {epoch}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  val_acc={val_acc*100:.2f}%  "
            f"耗時 {dt:.1f}s"
        )

    save_path = os.path.join(args.data_root, args.save)
    torch.save(model.state_dict(), save_path)
    print(f"模型權重已存到 {save_path}")


if __name__ == "__main__":
    main()
