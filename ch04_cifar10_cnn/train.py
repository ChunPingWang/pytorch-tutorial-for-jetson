"""Ch04:CIFAR-10 訓練腳本(含 data augmentation + cosine LR)。"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ch04_cifar10_cnn.model import SmallCNN


# CIFAR-10 全資料集的 per-channel 平均 / 標準差(慣例值)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """訓練用增強 / 測試用乾淨轉換。

    增強:RandomCrop(padding=4) + 水平翻轉 — CIFAR-10 上的標準配方,
    能讓驗證準確率多 5~10%。
    """
    train_tfm = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    return train_tfm, test_tfm


def get_dataloaders(data_root: str, batch_size: int = 128):
    train_tfm, test_tfm = get_transforms()
    train_ds = datasets.CIFAR10(data_root, train=True, download=True, transform=train_tfm)
    val_ds = datasets.CIFAR10(data_root, train=False, download=True, transform=test_tfm)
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
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        optim.zero_grad()
        loss.backward()
        optim.step()
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument(
        "--data-root",
        default=os.path.expanduser("~/pytorch_tutorial_data"),
    )
    parser.add_argument("--save", default="ch04_cifar10_cnn.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"裝置: {device}")
    train_loader, val_loader = get_dataloaders(args.data_root, args.batch_size)

    model = SmallCNN().to(device)
    print(f"模型參數量: {SmallCNN.count_parameters(model):,}")

    optim = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optim, loss_fn, device)
        val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        dt = time.time() - t0
        print(
            f"epoch {epoch}/{args.epochs}  "
            f"lr={scheduler.get_last_lr()[0]:.4f}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc*100:.2f}%  "
            f"val_acc={val_acc*100:.2f}%  "
            f"耗時 {dt:.1f}s"
        )

    save_path = os.path.join(args.data_root, args.save)
    torch.save(model.state_dict(), save_path)
    print(f"模型權重已存到 {save_path}")


if __name__ == "__main__":
    main()
