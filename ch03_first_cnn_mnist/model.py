"""Ch03:小型 CNN 模型,給 MNIST 用。

設計重點:
- 兩層 conv + pool,把 28x28 壓到 7x7 特徵圖
- channel 數很小(8 -> 16)— Orin Nano 記憶體有限,而且 MNIST 不需要太大模型
- 最後接兩層全連接做 10 類分類
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyCNN(nn.Module):
    """28x28 灰階 -> 10 類 logits。

    輸入 shape: (B, 1, 28, 28)
    輸出 shape: (B, 10)  — 還沒過 softmax 的 logits(交給 CrossEntropyLoss)
    """

    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        # 第 1 層卷積:1 channel -> 8 channel,kernel 3x3,padding 1 保持空間大小
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        # 第 2 層卷積:8 channel -> 16 channel
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        # 兩次 2x2 max pool 後,28 -> 14 -> 7,所以 flatten 後是 16 * 7 * 7 = 784
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))            # (B, 8, 28, 28)
        x = F.max_pool2d(x, 2)               # (B, 8, 14, 14)
        x = F.relu(self.conv2(x))            # (B, 16, 14, 14)
        x = F.max_pool2d(x, 2)               # (B, 16, 7, 7)
        x = x.flatten(1)                     # (B, 784)
        x = F.relu(self.fc1(x))              # (B, 64)
        x = self.fc2(x)                      # (B, 10)
        return x

    @staticmethod
    def count_parameters(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
