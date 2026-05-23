"""Ch08:示範自訂 Dataset class — 從 CSV 讀檔路徑與 label。

實作三個 method 就夠了:
    __init__   : 把 CSV 讀進來,記下 (檔路徑, label) 清單
    __len__    : 回傳資料筆數
    __getitem__: 讀第 idx 張圖,回傳 (tensor, label_int)
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ch08_custom_dataset.synthetic_dataset import build


class FruitCSVDataset(Dataset):
    """從 labels.csv 載入水果資料集。

    這份 Dataset 跟 ImageFolder 不同點:
    - 不靠資料夾結構推 class
    - 可以放任何位置的圖,只要 CSV 列得到
    - 之後可以擴充成多 label / bbox / metadata
    """

    def __init__(
        self,
        root_dir: str,
        csv_path: str,
        split: str,                       # "train" 或 "val"
        transform: transforms.Compose | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.transform = transform

        # 讀 CSV,只保留指定 split
        rows = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["relpath"].startswith(f"{split}/"):
                    rows.append(row)
        self.rows = rows

        # 建立 class 名 -> int 的對照(字母排序保證一致)
        labels = sorted({r["label"] for r in rows})
        self.class_to_idx = {name: i for i, name in enumerate(labels)}
        self.classes = labels

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img_path = os.path.join(self.root_dir, row["relpath"])
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.class_to_idx[row["label"]]
        return img, label


def main():
    target = build()
    csv_path = os.path.join(target, "labels.csv")

    tfm = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    train_ds = FruitCSVDataset(target, csv_path, split="train", transform=tfm)
    val_ds = FruitCSVDataset(target, csv_path, split="val", transform=tfm)

    print(f"類別: {train_ds.class_to_idx}")
    print(f"train: {len(train_ds)} 筆,val: {len(val_ds)} 筆")

    loader = DataLoader(train_ds, batch_size=6, shuffle=True, num_workers=2)
    x, y = next(iter(loader))
    print(f"x.shape = {tuple(x.shape)},y = {y.tolist()}")


if __name__ == "__main__":
    main()
