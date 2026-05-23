"""Ch02:Autograd 與 SGD。

從手算梯度,到 autograd 自動算,再到完整訓練迴圈 — 一步步揭開「訓練」的真面目。
"""
from __future__ import annotations

import torch


def manual_gradient_example() -> tuple[float, float]:
    """手動算: f(x) = x^2 ,在 x=3 的微分 df/dx = 2x = 6。"""
    x = torch.tensor(3.0)
    f = x ** 2
    manual = 2 * x.item()       # 我們知道答案
    return f.item(), manual


def autograd_gradient_example() -> tuple[float, float]:
    """同樣的 f(x) = x^2,讓 autograd 自己算。"""
    x = torch.tensor(3.0, requires_grad=True)
    f = x ** 2
    f.backward()                # 觸發反向傳播,把梯度寫到 x.grad
    return f.item(), x.grad.item()


def chained_function_grad() -> dict:
    """鏈式法則範例: y = (x^2 + 1)^3,在 x=2 的梯度。

    手算: dy/dx = 3*(x^2+1)^2 * 2x = 6x*(x^2+1)^2
         x=2 -> 6*2*(5)^2 = 300
    """
    x = torch.tensor(2.0, requires_grad=True)
    y = (x ** 2 + 1) ** 3
    y.backward()
    return {"y": y.item(), "dy_dx": x.grad.item(), "expected": 300.0}


def make_dataset(n: int = 200, device: str = "cpu"):
    """製造 y = 2x + 1 + noise 的合成資料。"""
    torch.manual_seed(0)
    x = torch.linspace(-1, 1, n, device=device).unsqueeze(1)   # shape (n, 1)
    noise = 0.1 * torch.randn(n, 1, device=device)
    y = 2.0 * x + 1.0 + noise
    return x, y


def train_linear_regression(
    n_steps: int = 200,
    lr: float = 0.1,
    device: str = "cpu",
) -> dict:
    """1D 線性回歸 — 完整訓練迴圈。

    模型: y_hat = w * x + b
    loss: 均方誤差 mean((y_hat - y)^2)
    """
    x, y = make_dataset(device=device)

    # 兩個可學習的參數,初始給 0
    w = torch.zeros(1, device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)

    optim = torch.optim.SGD([w, b], lr=lr)

    losses: list[float] = []
    for step in range(n_steps):
        y_hat = w * x + b
        loss = ((y_hat - y) ** 2).mean()

        optim.zero_grad()       # 不清零的話,梯度會跟前一步累加
        loss.backward()         # autograd 自動算 dL/dw, dL/db
        optim.step()            # w -= lr * w.grad; b -= lr * b.grad

        losses.append(loss.item())

    return {
        "w": w.item(),
        "b": b.item(),
        "final_loss": losses[-1],
        "loss_history": losses,
    }


def main() -> None:
    print("=== 手算 vs autograd ===")
    f_manual, g_manual = manual_gradient_example()
    f_auto, g_auto = autograd_gradient_example()
    print(f"手算: f(3)={f_manual}, df/dx={g_manual}")
    print(f"auto: f(3)={f_auto}, df/dx={g_auto}")

    print("\n=== 鏈式法則 ===")
    print(chained_function_grad())

    print("\n=== 1D 線性回歸訓練 ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"裝置: {device}")
    out = train_linear_regression(device=device)
    print(f"學到 w = {out['w']:.4f}  (正解 2.0)")
    print(f"學到 b = {out['b']:.4f}  (正解 1.0)")
    print(f"最終 loss = {out['final_loss']:.6f}")


if __name__ == "__main__":
    main()
