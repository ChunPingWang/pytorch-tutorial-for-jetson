"""Ch08:生成「假水果照片」資料夾,讓本章可在無外部下載時跑。

結構:
    ~/pytorch_tutorial_data/fake_fruits/
        train/apple/{0..29}.png   (紅色方塊 + 隨機噪聲)
        train/banana/{0..29}.png  (黃色)
        train/cherry/{0..29}.png  (深紅)
        val/apple/{0..9}.png
        val/banana/{0..9}.png
        val/cherry/{0..9}.png
    並產生 labels.csv,給自訂 Dataset class 用
"""
from __future__ import annotations

import csv
import os
import random
from pathlib import Path

from PIL import Image


CLASS_COLORS = {
    "apple": (220, 30, 30),     # 紅
    "banana": (240, 220, 60),   # 黃
    "cherry": (130, 10, 30),    # 深紅
}


def _make_image(rgb: tuple[int, int, int], size: int = 64) -> Image.Image:
    """造一張帶噪聲的純色方塊。"""
    img = Image.new("RGB", (size, size), color=rgb)
    px = img.load()
    rng = random.Random(rgb[0] * 1000 + rgb[1])  # 同色但每張不同的噪聲樣式
    for y in range(size):
        for x in range(size):
            r, g, b = px[x, y]
            n = rng.randint(-30, 30)
            px[x, y] = (
                max(0, min(255, r + n)),
                max(0, min(255, g + n)),
                max(0, min(255, b + n)),
            )
    return img


def build(data_root: str | None = None, train_n: int = 30, val_n: int = 10) -> str:
    """建立假水果資料集。若已存在就跳過。"""
    if data_root is None:
        data_root = os.path.expanduser("~/pytorch_tutorial_data")
    target = Path(data_root) / "fake_fruits"
    if target.exists():
        print(f"已存在: {target}")
        return str(target)

    target.mkdir(parents=True)
    for split, n in [("train", train_n), ("val", val_n)]:
        for cls, rgb in CLASS_COLORS.items():
            d = target / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                # 每張圖的 RGB 微擾,讓同 class 圖有變化
                jitter = (
                    rgb[0] + random.randint(-15, 15),
                    rgb[1] + random.randint(-15, 15),
                    rgb[2] + random.randint(-15, 15),
                )
                _make_image(jitter).save(d / f"{i:03d}.png")

    # 另寫一份 CSV,給「自訂 Dataset class」示範用
    csv_path = target / "labels.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "label"])
        for split in ("train", "val"):
            for cls in CLASS_COLORS:
                for img_path in (target / split / cls).glob("*.png"):
                    rel = img_path.relative_to(target).as_posix()
                    w.writerow([rel, cls])

    print(f"建立完成: {target}")
    return str(target)


def main():
    target = build()
    n_train = sum(
        len(list((Path(target) / "train" / c).glob("*.png"))) for c in CLASS_COLORS
    )
    n_val = sum(
        len(list((Path(target) / "val" / c).glob("*.png"))) for c in CLASS_COLORS
    )
    print(f"train: {n_train} 張, val: {n_val} 張, 類別: {list(CLASS_COLORS)}")


if __name__ == "__main__":
    main()
