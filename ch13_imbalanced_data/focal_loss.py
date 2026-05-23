"""Ch13:Focal Loss (Lin et al. 2017, RetinaNet 論文)。

公式:
    FL = -alpha_t * (1 - p_t)^gamma * log(p_t)
    其中 p_t = 模型對「真實類別」的預測機率。

直覺:
- (1 - p_t)^gamma:模型已經有把握的樣本(p_t 高 -> (1-p_t) 低 -> 整體很小),loss 被縮小
- 模型不確定或預測錯的樣本(p_t 低),loss 接近完整的 cross entropy
- gamma=0 時退化成 weighted cross entropy
- 常用 gamma=2.0
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        # alpha 是 per-class 權重,跟 CrossEntropyLoss 的 weight 用法一樣
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 用 reduction='none' 拿到每筆 ce_loss,再自己加 focal 修正
        ce = F.cross_entropy(logits, target, weight=self.alpha, reduction="none")
        # p_t = exp(-ce) 是「對真實類別的機率」(數學等式)
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma * ce
        return focal.mean()
