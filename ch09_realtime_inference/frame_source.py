"""Ch09:幀來源抽象 — 推論程式不該關心幀從哪來。"""
from __future__ import annotations

import math
import os
from typing import Iterator, Protocol

import numpy as np


class FrameSource(Protocol):
    """所有幀來源都符合這個介面。"""

    def frames(self) -> Iterator[np.ndarray]:
        """產出一系列 BGR uint8 影像(OpenCV 慣例)。shape = (H, W, 3)。"""
        ...

    def close(self) -> None:
        ...


class SyntheticFrameSource:
    """合成幀來源 — 不需要實體攝影機。

    產生隨機色塊組成的影像,每幀稍微「動」一下(模擬時間流逝)。
    主要用途:測試、CI、沒接 webcam 的 Jetson dev kit。
    """

    def __init__(self, width: int = 320, height: int = 240, n_frames: int = 100) -> None:
        self.width = width
        self.height = height
        self.n_frames = n_frames

    def frames(self) -> Iterator[np.ndarray]:
        # 用 deterministic seed,測試才能 reproduce
        rng = np.random.default_rng(42)
        for i in range(self.n_frames):
            # 背景:漸層 + 時間相關的偏移
            x = np.linspace(0, 1, self.width)
            y = np.linspace(0, 1, self.height)
            xx, yy = np.meshgrid(x, y)
            phase = i / max(1, self.n_frames) * 2 * math.pi
            r = (np.sin(xx * 6 + phase) * 0.5 + 0.5) * 255
            g = (np.cos(yy * 6 + phase) * 0.5 + 0.5) * 255
            b = (np.sin((xx + yy) * 6) * 0.5 + 0.5) * 255
            frame = np.stack([b, g, r], axis=-1).astype(np.uint8)
            # 加些隨機噪聲,讓推論不會永遠看到同個 pattern
            noise = rng.integers(-15, 16, size=frame.shape, dtype=np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            yield frame

    def close(self) -> None:
        pass


class WebcamFrameSource:
    """OpenCV VideoCapture 包裝。需要 /dev/videoX 存在。"""

    def __init__(self, device_index: int = 0, n_frames: int = 100) -> None:
        import cv2
        self._cv2 = cv2
        self.device_index = device_index
        self.n_frames = n_frames
        self.cap = cv2.VideoCapture(device_index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"無法開啟 webcam {device_index}。"
                f"確認 /dev/video{device_index} 存在、且未被其他程序佔用。"
            )

    def frames(self) -> Iterator[np.ndarray]:
        for _ in range(self.n_frames):
            ok, frame = self.cap.read()
            if not ok:
                break
            yield frame

    def close(self) -> None:
        self.cap.release()


def auto_source(prefer: str = "auto", n_frames: int = 100) -> FrameSource:
    """根據環境自動挑來源。

    - prefer='synthetic' → 一定用合成
    - prefer='webcam'   → 一定用 webcam(找不到會拋例外)
    - prefer='auto'     → 有 webcam 用 webcam,沒就用合成
    """
    if prefer == "synthetic":
        return SyntheticFrameSource(n_frames=n_frames)
    if prefer == "webcam":
        return WebcamFrameSource(n_frames=n_frames)
    if prefer == "auto":
        if any(os.path.exists(f"/dev/video{i}") for i in range(4)):
            try:
                return WebcamFrameSource(n_frames=n_frames)
            except RuntimeError:
                pass
        return SyntheticFrameSource(n_frames=n_frames)
    raise ValueError(f"unknown prefer={prefer!r}")
