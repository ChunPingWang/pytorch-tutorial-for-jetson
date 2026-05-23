"""Ch08:示範 ImageFolder — 最簡單的「自己的照片資料夾 -> DataLoader」寫法。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ch08_custom_dataset.synthetic_dataset import build


def get_loader(root_dir: str, batch_size: int = 8):
    """ImageFolder 一行搞定。"""
    tfm = transforms.Compose([
        transforms.Resize((64, 64)),     # 統一尺寸 — DataLoader 要 batch 起來
        transforms.ToTensor(),
    ])
    ds = datasets.ImageFolder(root_dir, transform=tfm)
    # ds.classes 自動從子資料夾名稱推出
    # ds.class_to_idx 是 {名稱: int} 的對照表
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2)
    return ds, loader


def main():
    target = build()  # 確保資料存在
    train_root = os.path.join(target, "train")
    ds, loader = get_loader(train_root)

    print(f"類別 (按字母排序自動編號): {ds.class_to_idx}")
    print(f"總圖片數: {len(ds)}")
    print(f"每個 batch 包含 {loader.batch_size} 張")

    # 抓一個 batch 看看
    x, y = next(iter(loader))
    print(f"x.shape = {tuple(x.shape)} (應該是 [B, 3, 64, 64])")
    print(f"y.shape = {tuple(y.shape)} (應該是 [B])")
    print(f"x dtype = {x.dtype}, 值域 ~ [{x.min():.2f}, {x.max():.2f}]")
    print(f"y 的前 8 個 label = {y.tolist()}")


if __name__ == "__main__":
    main()
