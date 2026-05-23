"""Ch10:把 Ch03 的訓練流程加上 TensorBoard 完整視覺化。

對比 Ch03,新增的部分:
1. SummaryWriter 在最上面建立
2. 每 step 記 train_loss
3. 每 epoch 記 train/val accuracy、lr
4. 每 epoch 記一批樣本與預測
5. 模型圖一開始記一次
6. 結束時記權重 histogram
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
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

from ch03_first_cnn_mnist.model import TinyCNN


def get_loaders(data_root: str, batch_size: int = 128):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST(data_root, train=True, download=True, transform=tfm)
    val_ds = datasets.MNIST(data_root, train=False, download=True, transform=tfm)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2),
        DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2),
    )


def log_sample_predictions(
    writer: SummaryWriter,
    model: TinyCNN,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    n: int = 8,
) -> None:
    """從 val loader 抓一批,把樣本與預測寫進 TensorBoard。"""
    model.eval()
    x, y = next(iter(loader))
    x, y = x[:n].to(device), y[:n]
    with torch.no_grad():
        pred = model(x).argmax(1).cpu()

    # MNIST 是灰階 1 channel,vutils 接受 (B, C, H, W);1 channel 也 OK
    grid = vutils.make_grid(x.cpu(), nrow=4, normalize=True)
    writer.add_image(f"val/samples_epoch_{epoch}", grid, epoch)
    writer.add_text(
        f"val/predictions_epoch_{epoch}",
        " | ".join(f"true={t.item()} pred={p.item()}" for t, p in zip(y, pred)),
        epoch,
    )


def train_one_epoch(model, loader, optim, loss_fn, device, writer, epoch, global_step):
    model.train()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        optim.zero_grad()
        loss.backward()
        optim.step()

        writer.add_scalar("train/loss_step", loss.item(), global_step)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
        global_step += 1

    train_acc = correct / total
    writer.add_scalar("train/accuracy_epoch", train_acc, epoch)
    return train_acc, global_step


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


def run_training(
    log_dir: str,
    data_root: str,
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> dict:
    """完整訓練流程,所有指標寫進 log_dir。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard 日誌: {log_dir}")

    train_loader, val_loader = get_loaders(data_root, batch_size)
    model = TinyCNN().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    # 一次性:模型計算圖
    sample_input = next(iter(train_loader))[0][:1].to(device)
    writer.add_graph(model, sample_input)

    global_step = 0
    final_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_acc, global_step = train_one_epoch(
            model, train_loader, optim, loss_fn, device, writer, epoch, global_step
        )
        val_acc = evaluate(model, val_loader, device)
        writer.add_scalar("val/accuracy_epoch", val_acc, epoch)
        writer.add_scalar("lr", optim.param_groups[0]["lr"], epoch)
        log_sample_predictions(writer, model, val_loader, device, epoch)
        print(
            f"epoch {epoch}/{epochs}  "
            f"train_acc={train_acc*100:.2f}%  val_acc={val_acc*100:.2f}%  "
            f"{time.time()-t0:.1f}s"
        )
        final_val_acc = val_acc

    # 結束時記權重直方圖
    for name, param in model.named_parameters():
        writer.add_histogram(f"weights/{name}", param.detach().cpu(), epochs)

    writer.flush()
    writer.close()
    return {"final_val_acc": final_val_acc, "log_dir": log_dir, "steps": global_step}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--data-root",
        default=os.path.expanduser("~/pytorch_tutorial_data"),
    )
    parser.add_argument(
        "--log-dir",
        default=os.path.expanduser(
            f"~/pytorch_tutorial_data/tb_runs/mnist_{time.strftime('%Y%m%d_%H%M%S')}"
        ),
    )
    args = parser.parse_args()

    result = run_training(
        log_dir=args.log_dir,
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    print(f"\n最終 val_acc = {result['final_val_acc']*100:.2f}%")
    print(f"用 tensorboard --logdir {os.path.dirname(args.log_dir)} 開啟看圖")


if __name__ == "__main__":
    main()
