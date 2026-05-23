"""Ch07:下載 Hymenoptera 資料集(蜜蜂 vs 螞蟻,PyTorch 官方範例用)。

資料夾結構下載後會是:
    ~/pytorch_tutorial_data/hymenoptera_data/
        train/ants/*.jpg
        train/bees/*.jpg
        val/ants/*.jpg
        val/bees/*.jpg
"""
from __future__ import annotations

import os
import sys
import urllib.request
import zipfile
from pathlib import Path


URL = "https://download.pytorch.org/tutorial/hymenoptera_data.zip"
TARGET_DIR_NAME = "hymenoptera_data"


def download_and_extract(data_root: str | None = None) -> str:
    """下載並解壓 Hymenoptera 資料集,回傳資料夾路徑。"""
    if data_root is None:
        data_root = os.path.expanduser("~/pytorch_tutorial_data")
    os.makedirs(data_root, exist_ok=True)

    target_dir = os.path.join(data_root, TARGET_DIR_NAME)
    if os.path.isdir(target_dir):
        print(f"已存在: {target_dir}")
        return target_dir

    zip_path = os.path.join(data_root, "hymenoptera_data.zip")
    print(f"下載 {URL} -> {zip_path}")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 // total_size)
            sys.stdout.write(f"\r  {pct}% ({downloaded // (1024*1024)} MB)")
            sys.stdout.flush()

    urllib.request.urlretrieve(URL, zip_path, _progress)
    print()
    print(f"解壓到 {data_root}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_root)
    os.remove(zip_path)
    print(f"完成: {target_dir}")
    return target_dir


def dataset_info(target_dir: str) -> dict:
    """數一下每個 class 的圖片數量。"""
    info = {}
    for split in ("train", "val"):
        split_dir = Path(target_dir) / split
        info[split] = {}
        for cls_dir in sorted(split_dir.iterdir()):
            if cls_dir.is_dir():
                info[split][cls_dir.name] = len(list(cls_dir.glob("*.jpg")))
    return info


def main():
    target = download_and_extract()
    info = dataset_info(target)
    print("\n資料集統計:")
    for split, counts in info.items():
        total = sum(counts.values())
        print(f"  {split}: {total} 張 — {counts}")


if __name__ == "__main__":
    main()
