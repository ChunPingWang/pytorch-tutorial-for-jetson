"""Ch10 測試:SummaryWriter 真的有寫入、scalar 可讀回。"""
from __future__ import annotations

import os
import tempfile

import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from ch10_tensorboard.train_with_tb import log_sample_predictions, run_training


def _read_event_files(log_dir: str) -> list[str]:
    """列出 log_dir 下的 event 檔(TensorBoard 的二進位日誌)。"""
    files = []
    for root, _, names in os.walk(log_dir):
        for n in names:
            if n.startswith("events.out.tfevents"):
                files.append(os.path.join(root, n))
    return files


def test_summary_writer_writes_event_file():
    """寫一個 scalar 並關掉,log_dir 應該出現至少一個 event 檔。"""
    with tempfile.TemporaryDirectory() as tmp:
        writer = SummaryWriter(log_dir=tmp)
        writer.add_scalar("test/value", 1.5, 0)
        writer.flush()
        writer.close()
        events = _read_event_files(tmp)
        assert len(events) >= 1, "SummaryWriter 沒寫出 event 檔"
        # 檔案應該不是空的
        assert os.path.getsize(events[0]) > 0


def test_can_read_scalars_back():
    """寫進去的 scalar 應該能用 EventAccumulator 讀回。"""
    from tensorboard.backend.event_processing import event_accumulator

    with tempfile.TemporaryDirectory() as tmp:
        writer = SummaryWriter(log_dir=tmp)
        for step in range(5):
            writer.add_scalar("train/loss", 1.0 / (step + 1), step)
        writer.flush()
        writer.close()

        ea = event_accumulator.EventAccumulator(tmp)
        ea.Reload()
        assert "train/loss" in ea.Tags()["scalars"]
        events = ea.Scalars("train/loss")
        assert len(events) == 5
        assert events[0].value == pytest.approx(1.0)


def test_log_sample_predictions_writes_image_summary():
    """log_sample_predictions 應該成功寫入 image summary,不該炸。"""
    from ch03_first_cnn_mnist.model import TinyCNN
    from torch.utils.data import DataLoader, TensorDataset

    # 假 MNIST 樣本
    x = torch.randn(16, 1, 28, 28)
    y = torch.randint(0, 10, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN().to(device)

    with tempfile.TemporaryDirectory() as tmp:
        writer = SummaryWriter(log_dir=tmp)
        log_sample_predictions(writer, model, loader, device, epoch=1)
        writer.flush()
        writer.close()

        events = _read_event_files(tmp)
        assert len(events) >= 1


@pytest.mark.slow
def test_full_training_writes_all_expected_tags():
    """跑 1 epoch 完整訓練,確認所有預期的 TB tag 都有出現。"""
    from tensorboard.backend.event_processing import event_accumulator

    with tempfile.TemporaryDirectory() as tmp:
        data_root = os.path.expanduser("~/pytorch_tutorial_data")
        result = run_training(
            log_dir=tmp,
            data_root=data_root,
            epochs=1,
            batch_size=128,
        )
        assert result["final_val_acc"] > 0.5

        ea = event_accumulator.EventAccumulator(tmp)
        ea.Reload()
        tags = ea.Tags()
        # 預期至少這些 scalar
        assert "train/loss_step" in tags["scalars"]
        assert "train/accuracy_epoch" in tags["scalars"]
        assert "val/accuracy_epoch" in tags["scalars"]
        assert "lr" in tags["scalars"]
        # 至少有一張 image summary
        assert len(tags["images"]) >= 1
        # 至少有一個 histogram
        assert len(tags["histograms"]) >= 1
