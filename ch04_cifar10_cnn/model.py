"""Ch04:SmallCNN — 適合 Jetson Orin Nano 的 CIFAR-10 模型。

設計重點(對比 Ch03 的 TinyCNN):
- 3 個 conv block(每個 = Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool)
- BatchNorm 讓訓練收斂更快,允許更大 lr
- channel 進度:32 -> 64 -> 128,3 次 pool 把 32x32 壓成 4x4
- 最後接 GlobalAvgPool + Linear,避免 FC 層參數爆炸
- 參數量 ~300k,Orin Nano 上跑得很順
"""
from __future__ import annotations

import torch
import torch.nn as nn


def conv_block(in_c: int, out_c: int) -> nn.Sequential:
    """Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool(2)。"""
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """輸入 (B, 3, 32, 32) -> 輸出 (B, 10) logits。"""

    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.block1 = conv_block(3, 32)        # 32x32 -> 16x16
        self.block2 = conv_block(32, 64)       # 16x16 -> 8x8
        self.block3 = conv_block(64, 128)      # 8x8 -> 4x4
        self.gap = nn.AdaptiveAvgPool2d(1)     # 4x4 -> 1x1,任意輸入大小都能
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x).flatten(1)             # (B, 128)
        return self.classifier(x)

    @staticmethod
    def count_parameters(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
