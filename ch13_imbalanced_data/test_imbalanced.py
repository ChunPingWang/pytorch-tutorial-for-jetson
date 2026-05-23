"""Ch13 測試:資料集分佈、sampler 行為、focal loss 數值、metric 計算。"""
from __future__ import annotations

from collections import Counter

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ch13_imbalanced_data.focal_loss import FocalLoss
from ch13_imbalanced_data.imbalanced_dataset import (
    ImbalancedSyntheticDataset,
    make_train_val,
)
from ch13_imbalanced_data.train_compare import (
    SimpleMLP,
    build_loss,
    compute_metrics,
    make_loader,
    train_one,
)


def test_dataset_class_distribution_is_imbalanced():
    ds = ImbalancedSyntheticDataset(n_normal=990, n_defect=10)
    counts = ds.class_counts
    assert counts[0] == 990
    assert counts[1] == 10


def test_make_train_val_consistent_shapes():
    train, val = make_train_val()
    assert len(train) == 1000
    assert len(val) == 220


def test_weighted_sampler_balances_classes_approximately():
    """用 sampler 抽出來的 batch,兩類別應該大致平衡。"""
    ds = ImbalancedSyntheticDataset(n_normal=990, n_defect=10, seed=42)
    loader = make_loader(ds, strategy="sampler", batch_size=64)
    # 跑兩個 batch,數一下 label 分佈
    labels = []
    for i, (_, y) in enumerate(loader):
        labels.extend(y.tolist())
        if i >= 2:
            break
    c = Counter(labels)
    # 抽樣後少數類應該明顯比 1% 高(放寬到 >= 20%)
    minority_ratio = c[1] / sum(c.values())
    assert minority_ratio > 0.2, f"sampler 沒平衡到,minority 只有 {minority_ratio:.2f}"


def test_focal_loss_reduces_loss_on_easy_samples():
    """模型對某筆樣本已經很有把握時,focal loss 應該比 CE 小。

    用 logits=[3, -3] 讓 ce ≈ 0.0025(可量測),focal 會比這小很多。
    """
    logits = torch.tensor([[3.0, -3.0]])
    target = torch.tensor([0])
    ce = nn.functional.cross_entropy(logits, target).item()
    fl = FocalLoss(gamma=2.0)(logits, target).item()
    assert fl < ce, f"focal {fl:.8f} 應該小於 ce {ce:.8f}"
    # 而且 focal 應該顯著小於 ce(差距 > 一個數量級)
    assert fl < ce * 0.1, f"focal 應該顯著小於 ce(ratio = {fl/ce:.3f})"


def test_focal_loss_gamma_zero_equals_cross_entropy():
    """gamma=0 時應該等於 (un-weighted) cross entropy。"""
    torch.manual_seed(0)
    logits = torch.randn(8, 2)
    target = torch.randint(0, 2, (8,))
    ce = nn.functional.cross_entropy(logits, target)
    fl = FocalLoss(gamma=0.0)(logits, target)
    assert torch.allclose(ce, fl, atol=1e-6)


def test_compute_metrics_full_house():
    """全對 → precision=recall=F1=1。"""
    y_true = torch.tensor([0, 0, 1, 1])
    y_pred = torch.tensor([0, 0, 1, 1])
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0


def test_compute_metrics_baseline_all_zero():
    """全預測為 0 → recall(對 class 1) = 0,F1 = 0。

    這正是 baseline 在 990 vs 10 不平衡資料的典型行為。
    """
    y_true = torch.tensor([0]*99 + [1]*1)
    y_pred = torch.zeros(100, dtype=torch.long)
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == 0.99
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0


def test_simple_mlp_forward_shape():
    model = SimpleMLP()
    out = model(torch.randn(4, 32))
    assert out.shape == (4, 2)


def test_build_loss_each_strategy_returns_callable():
    """確認 4 種策略都能成功建出 loss 物件。"""
    train_ds, _ = make_train_val()
    device = torch.device("cpu")
    for s in ["baseline", "class_weight", "sampler", "focal"]:
        loss_fn = build_loss(s, train_ds.class_counts, device)
        # 跑一次 forward + backward 確認可用
        logits = torch.randn(4, 2, requires_grad=True)
        target = torch.randint(0, 2, (4,))
        loss = loss_fn(logits, target)
        loss.backward()
        assert logits.grad is not None


@pytest.mark.slow
def test_class_weight_improves_recall_over_baseline():
    """端到端驗證:加 class weight 後,少數類 recall 應該明顯 > baseline。"""
    baseline = train_one("baseline", epochs=20, seed=0)
    weighted = train_one("class_weight", epochs=20, seed=0)
    # baseline 通常完全擺爛,recall=0;weighted 至少能抓到一些
    assert weighted["recall"] > baseline["recall"], (
        f"class_weight 沒改善 recall: "
        f"baseline={baseline['recall']:.2f} weighted={weighted['recall']:.2f}"
    )
