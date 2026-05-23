"""Ch07:遷移學習 — ResNet18 兩種策略訓練 Hymenoptera。

策略:
- feature:凍結 backbone,只訓最後一層 FC(最快、最不容易過擬合)
- finetune:整網都訓,但學習率較低(準確率上限較高)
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
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from ch07_transfer_learning.download_data import download_and_extract


# ImageNet pretrained 模型用的 normalize 參數 — 必須沿用
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_dataloaders(data_dir: str, batch_size: int = 32):
    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), train_tfm)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), val_tfm)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2),
        train_ds.classes,
    )


def build_model(mode: str, n_classes: int = 2) -> nn.Module:
    """組裝 ResNet18 + 替換最後一層。

    mode='feature':凍結除最後 FC 以外的所有層
    mode='finetune':全部都可訓練
    """
    if mode not in {"feature", "finetune"}:
        raise ValueError(f"unknown mode {mode!r}")

    # 載入 pretrained weights(首次會下載 ~45 MB)
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)

    if mode == "feature":
        # 凍結整網
        for p in model.parameters():
            p.requires_grad = False

    # 替換最後 FC:原本 512 -> 1000,改成 512 -> n_classes
    # 新建的層 requires_grad 預設是 True,即使外層凍結也會訓到
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, n_classes)
    return model


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_one_epoch(model, loader, optim, loss_fn, device):
    model.train()
    correct = total = 0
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
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["feature", "finetune"], default="feature")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None,
                        help="預設:feature 模式 1e-3、finetune 模式 1e-4")
    args = parser.parse_args()

    if args.lr is None:
        args.lr = 1e-3 if args.mode == "feature" else 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"裝置: {device}, 策略: {args.mode}, lr: {args.lr}")

    data_dir = download_and_extract()
    train_loader, val_loader, classes = get_dataloaders(data_dir, args.batch_size)
    print(f"類別: {classes}")

    model = build_model(args.mode).to(device)
    print(f"參數量: 可訓練 {count_trainable(model):,} / 總計 {count_total(model):,}")

    # 只把 requires_grad=True 的參數傳給 optim
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.Adam(params, lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optim, loss_fn, device)
        val_acc = evaluate(model, val_loader, device)
        best_val = max(best_val, val_acc)
        print(
            f"epoch {epoch}/{args.epochs}  "
            f"train_loss={tr_loss:.4f}  train_acc={tr_acc*100:.1f}%  "
            f"val_acc={val_acc*100:.1f}%  耗時 {time.time()-t0:.1f}s"
        )
    print(f"最佳 val_acc = {best_val*100:.1f}%")


if __name__ == "__main__":
    main()
