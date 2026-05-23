"""Ch08 測試:ImageFolder 與自訂 Dataset 都能正確產出 batch。"""
from __future__ import annotations

import os
import shutil
import tempfile

import pytest
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from ch08_custom_dataset.custom_dataset import FruitCSVDataset
from ch08_custom_dataset.image_folder_demo import get_loader
from ch08_custom_dataset.synthetic_dataset import CLASS_COLORS, build


@pytest.fixture(scope="module")
def fruit_root():
    """在臨時目錄建一份小型水果資料集,測試完自動刪除。"""
    tmp = tempfile.mkdtemp()
    target = build(data_root=tmp, train_n=5, val_n=2)
    yield target
    shutil.rmtree(tmp)


def test_synthetic_dataset_has_expected_structure(fruit_root):
    for split, n in [("train", 5), ("val", 2)]:
        for cls in CLASS_COLORS:
            d = os.path.join(fruit_root, split, cls)
            assert os.path.isdir(d)
            assert len(os.listdir(d)) == n
    assert os.path.exists(os.path.join(fruit_root, "labels.csv"))


def test_image_folder_loader_yields_correct_batch(fruit_root):
    train_dir = os.path.join(fruit_root, "train")
    ds, loader = get_loader(train_dir, batch_size=4)
    assert sorted(ds.classes) == ["apple", "banana", "cherry"]
    assert ds.class_to_idx == {"apple": 0, "banana": 1, "cherry": 2}

    x, y = next(iter(loader))
    assert x.shape == (4, 3, 64, 64)
    assert y.shape == (4,)
    assert y.dtype == torch.int64
    # ToTensor 後值域應該在 [0, 1]
    assert 0.0 <= x.min() <= x.max() <= 1.0


def test_custom_dataset_round_trips_via_csv(fruit_root):
    csv_path = os.path.join(fruit_root, "labels.csv")
    tfm = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    ds = FruitCSVDataset(fruit_root, csv_path, split="train", transform=tfm)
    assert len(ds) == 5 * 3                        # 5 張 * 3 類
    assert ds.classes == ["apple", "banana", "cherry"]

    img, label = ds[0]
    assert img.shape == (3, 32, 32)
    assert 0 <= label <= 2


def test_custom_dataset_respects_split(fruit_root):
    csv_path = os.path.join(fruit_root, "labels.csv")
    train_ds = FruitCSVDataset(fruit_root, csv_path, split="train")
    val_ds = FruitCSVDataset(fruit_root, csv_path, split="val")
    assert len(train_ds) == 15
    assert len(val_ds) == 6
    # split 不重疊
    train_paths = {r["relpath"] for r in train_ds.rows}
    val_paths = {r["relpath"] for r in val_ds.rows}
    assert train_paths.isdisjoint(val_paths)


def test_custom_dataset_works_with_dataloader(fruit_root):
    csv_path = os.path.join(fruit_root, "labels.csv")
    tfm = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    ds = FruitCSVDataset(fruit_root, csv_path, split="train", transform=tfm)
    loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
    x, y = next(iter(loader))
    assert x.shape == (4, 3, 32, 32)
    assert y.shape == (4,)


def test_invalid_split_yields_empty_dataset(fruit_root):
    """指定不存在的 split 不應該炸,應該回傳空 dataset。"""
    csv_path = os.path.join(fruit_root, "labels.csv")
    ds = FruitCSVDataset(fruit_root, csv_path, split="test")
    assert len(ds) == 0
