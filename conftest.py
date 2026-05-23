"""共用 pytest fixtures:device、seed、暖機。

教程所有章節都會共用這個檔案 — 它讓每個測試都能拿到 GPU/CPU device,
並且測試結果可重現(固定隨機種子)。
"""
import os
import random

import numpy as np
import pytest
import torch


@pytest.fixture(scope="session")
def device() -> torch.device:
    """整個測試 session 共用的 device。

    在 Jetson Orin Nano 上 CUDA 通常會是 True;若 GPU 不可用就退回 CPU,
    讓測試在純 CPU 環境(例如 CI)也能跑。
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@pytest.fixture(autouse=True)
def _set_seeds():
    """每個測試前固定亂數種子,讓結果可重現。"""
    seed = 1234
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@pytest.fixture(scope="session")
def data_dir() -> str:
    """所有章節共用的資料下載目錄,避免每章重新下載 MNIST/CIFAR10。"""
    path = os.path.expanduser("~/pytorch_tutorial_data")
    os.makedirs(path, exist_ok=True)
    return path
