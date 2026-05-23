"""Ch13:合成「990 正常 vs 10 瑕疵」二元分類資料集。

正常樣本是低變異的高維特徵,瑕疵樣本特徵被偏移到另一個區塊。
這是一份「可以學會但很容易作弊」的資料 — 讓我們真的看到不平衡的影響。
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset


class ImbalancedSyntheticDataset(Dataset):
    """二元分類:label 0 = 正常(多數),label 1 = 瑕疵(少數)。

    每筆樣本:32 維特徵向量。
    """

    def __init__(
        self,
        n_normal: int = 990,
        n_defect: int = 10,
        feat_dim: int = 32,
        seed: int = 0,
    ) -> None:
        g = torch.Generator().manual_seed(seed)
        # 正常:N(0, 1) 標準常態
        normal_x = torch.randn(n_normal, feat_dim, generator=g)
        # 瑕疵:32 維中只有 5 維有 +1.5 偏移(其餘是純噪聲)
        # 這讓問題接近真實場景 — 瑕疵跟正常分得開但訊號弱,
        # 少數類樣本太少時 baseline 會忽略它,需要技巧才抓得到
        defect_x = torch.randn(n_defect, feat_dim, generator=g)
        signal_dims = 5
        defect_x[:, :signal_dims] += 1.5

        self.x = torch.cat([normal_x, defect_x], dim=0)
        self.y = torch.cat([
            torch.zeros(n_normal, dtype=torch.long),
            torch.ones(n_defect, dtype=torch.long),
        ])
        # shuffle 一次,讓 DataLoader 不需要 shuffle 也是混合的
        perm = torch.randperm(len(self.y), generator=g)
        self.x = self.x[perm]
        self.y = self.y[perm]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]

    @property
    def class_counts(self) -> dict[int, int]:
        return {int(c.item()): int((self.y == c).sum().item()) for c in self.y.unique()}


def make_train_val(seed: int = 0):
    """產生 train 與 val 兩份不平衡資料。"""
    train = ImbalancedSyntheticDataset(n_normal=990, n_defect=10, seed=seed)
    val = ImbalancedSyntheticDataset(n_normal=200, n_defect=20, seed=seed + 1)
    return train, val
