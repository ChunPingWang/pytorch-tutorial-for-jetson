"""Ch13:對比 4 種不平衡資料解法。"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ch13_imbalanced_data.focal_loss import FocalLoss
from ch13_imbalanced_data.imbalanced_dataset import make_train_val


class SimpleMLP(nn.Module):
    """32 維特徵 -> 2 類分類器。"""

    def __init__(self, in_dim: int = 32, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, positive: int = 1) -> dict:
    """二元分類的 accuracy / precision / recall / F1。"""
    tp = int(((y_pred == positive) & (y_true == positive)).sum())
    fp = int(((y_pred == positive) & (y_true != positive)).sum())
    fn = int(((y_pred != positive) & (y_true == positive)).sum())
    tn = int(((y_pred != positive) & (y_true != positive)).sum())

    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "accuracy": acc, "precision": precision, "recall": recall,
        "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def make_loader(dataset, strategy: str, batch_size: int = 32) -> DataLoader:
    """根據策略產生 DataLoader。"""
    if strategy == "sampler":
        # 計算每個 class 出現的權重 — 樣本少的 class 抽到機率變高
        counts = dataset.class_counts
        weights_per_class = {c: 1.0 / n for c, n in counts.items()}
        sample_weights = torch.tensor(
            [weights_per_class[int(y.item())] for y in dataset.y],
            dtype=torch.float,
        )
        sampler = WeightedRandomSampler(
            sample_weights, num_samples=len(sample_weights), replacement=True,
        )
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def build_loss(strategy: str, train_counts: dict[int, int], device: torch.device):
    if strategy == "baseline":
        return nn.CrossEntropyLoss()
    if strategy == "class_weight":
        # 少數類 weight = 樣本數比例的倒數,標準化讓平均 = 1
        n = sum(train_counts.values())
        n_classes = len(train_counts)
        weights = torch.tensor(
            [n / (n_classes * train_counts.get(c, 1)) for c in range(n_classes)],
            dtype=torch.float, device=device,
        )
        return nn.CrossEntropyLoss(weight=weights)
    if strategy == "sampler":
        return nn.CrossEntropyLoss()         # sampler 已經做了平衡,loss 不需要再加 weight
    if strategy == "focal":
        return FocalLoss(gamma=2.0)
    raise ValueError(f"unknown strategy {strategy!r}")


def train_one(strategy: str, epochs: int = 30, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds = make_train_val(seed=seed)

    loader = make_loader(train_ds, strategy)
    val_loader = DataLoader(val_ds, batch_size=128)

    model = SimpleMLP().to(device)
    loss_fn = build_loss(strategy, train_ds.class_counts, device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            optim.zero_grad()
            loss.backward()
            optim.step()

    # 評估
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            preds.append(model(x).argmax(1).cpu())
            trues.append(y)
    metrics = compute_metrics(torch.cat(trues), torch.cat(preds))
    return {"strategy": strategy, **metrics}


def main():
    strategies = ["baseline", "class_weight", "sampler", "focal"]
    print(f"{'策略':<14} {'acc':>6} {'prec':>6} {'recall':>7} {'F1':>6}  {'(TP, FP, FN)':>15}")
    for s in strategies:
        r = train_one(s)
        print(
            f"{s:<14} {r['accuracy']:>6.3f} {r['precision']:>6.3f} "
            f"{r['recall']:>7.3f} {r['f1']:>6.3f}  "
            f"({r['tp']}, {r['fp']}, {r['fn']})"
        )


if __name__ == "__main__":
    main()
