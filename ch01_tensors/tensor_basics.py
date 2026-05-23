"""Ch01:Tensor 基礎 — 16 個小範例。

直接執行會印出每個範例的輸出,適合邊讀邊看結果。
"""
from __future__ import annotations

import torch


def section(title: str) -> None:
    print(f"\n--- {title} ---")


def make_tensors():
    """各種建立 tensor 的方法。"""
    a = torch.tensor([1, 2, 3])              # 從 Python list
    b = torch.zeros(2, 3)                    # 全 0
    c = torch.ones(2, 3)                     # 全 1
    d = torch.arange(0, 10, 2)               # 0,2,4,6,8
    e = torch.linspace(0, 1, 5)              # 平均分 5 份
    f = torch.randn(3, 3)                    # 標準常態分佈
    g = torch.eye(3)                         # 單位矩陣
    return a, b, c, d, e, f, g


def basic_attributes(t: torch.Tensor) -> dict:
    """每個 tensor 最重要的三個屬性。"""
    return {"shape": tuple(t.shape), "dtype": t.dtype, "device": str(t.device)}


def dtype_demo() -> torch.Tensor:
    """指定不同 dtype。float32 是預設,fp16 在 Tensor core 上更快(見 Ch05)。"""
    return torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)


def to_device(t: torch.Tensor, device: str) -> torch.Tensor:
    """搬到 GPU(或退回 CPU)。Jetson 是 unified memory,複製不走 PCIe。"""
    return t.to(device)


def reshape_demo() -> tuple[torch.Tensor, torch.Tensor]:
    """view vs reshape:view 要求 contiguous,reshape 必要時會 copy。"""
    x = torch.arange(12)
    a = x.view(3, 4)             # 同一塊記憶體,不複製
    b = x.reshape(2, 6)          # 形狀相容時也不複製
    return a, b


def indexing_demo() -> torch.Tensor:
    """切片、布林遮罩、進階索引。"""
    x = torch.arange(20).view(4, 5)
    # 取第 1 列、所有行
    row = x[1, :]
    # 取大於 10 的元素
    mask = x[x > 10]
    return torch.cat([row, mask])


def broadcasting_demo() -> torch.Tensor:
    """廣播:不同形狀的 tensor 也能逐元素運算。

    規則(從最右往左對齊):兩維度相同,或其中一個是 1,就能廣播。
    """
    a = torch.arange(3).view(3, 1)         # shape (3, 1)
    b = torch.arange(4).view(1, 4)         # shape (1, 4)
    c = a + b                              # shape (3, 4)
    return c


def reduction_demo() -> dict:
    """常見的歸約:sum / mean / max / argmax / norm。"""
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    return {
        "sum":     x.sum().item(),
        "mean":    x.mean().item(),
        "max":     x.max().item(),
        "argmax":  x.argmax().item(),
        "row_sum": x.sum(dim=1).tolist(),  # 沿著「行」加 -> 每列一個值
    }


def matmul_demo(device: str) -> torch.Tensor:
    """矩陣乘法 — 神經網路的核心運算。"""
    a = torch.randn(64, 128, device=device)
    b = torch.randn(128, 32, device=device)
    return a @ b                            # 結果 (64, 32)


def numpy_interop() -> tuple:
    """numpy <-> torch 互轉(共享記憶體!)。"""
    import numpy as np
    n = np.array([1.0, 2.0, 3.0])
    t = torch.from_numpy(n)                # 共享 buffer
    t[0] = 999.0                           # 修改 t 會影響 n
    return n, t


def main() -> None:
    section("1. 建立 tensor")
    for name, t in zip("abcdefg", make_tensors()):
        print(f"  {name}: shape={tuple(t.shape)}, first={t.flatten()[:3].tolist()}")

    section("2. 基本屬性")
    print(" ", basic_attributes(torch.randn(2, 3)))

    section("3. dtype")
    t = dtype_demo()
    print(f"  fp16 tensor: {t.dtype}, values={t.tolist()}")

    section("4. 搬到 GPU(若有)")
    cpu_t = torch.tensor([1.0, 2.0, 3.0])
    print("  CPU:", basic_attributes(cpu_t))
    if torch.cuda.is_available():
        gpu_t = to_device(cpu_t, "cuda")
        print("  GPU:", basic_attributes(gpu_t))

    section("5. reshape / view")
    a, b = reshape_demo()
    print(f"  view(3,4)={a.shape}, reshape(2,6)={b.shape}")

    section("6. 索引")
    print(" ", indexing_demo().tolist())

    section("7. broadcasting")
    print(f"  (3,1) + (1,4) -> {broadcasting_demo().shape}")
    print(broadcasting_demo())

    section("8. reduction")
    print(" ", reduction_demo())

    section("9. matmul")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = matmul_demo(device)
    print(f"  (64,128) @ (128,32) on {device} -> {tuple(r.shape)}")

    section("10. numpy 互轉(共享記憶體)")
    n, t = numpy_interop()
    print(f"  numpy: {n}, torch: {t.tolist()}")


if __name__ == "__main__":
    main()
