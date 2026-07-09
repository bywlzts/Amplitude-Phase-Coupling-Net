"""Debug utilities for NaN/Inf detection and tensor statistics."""

import torch

def check_tensor(name, x, raise_error=True):
    if x is None:
        print(f"[NaN-CHECK] {name} is None")
        return
    if not torch.isfinite(x).all():
        x_detach = x.detach()
        print(f"[NaN DETECTED] {name}")
        print(f"  shape: {tuple(x_detach.shape)}")
        print(f"  min: {x_detach.min().item():.6f}, max: {x_detach.max().item():.6f}")
        if raise_error:
            raise ValueError(f"NaN or Inf found in {name}")

def register_nan_grad_hook(tensor, name: str):
    """在 tensor 上挂一个钩子，一旦它的梯度出现 NaN/Inf 就直接报错定位。"""
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return
    if not tensor.requires_grad:
        return

    def _hook(grad):
        if grad is None:
            return
        if not torch.isfinite(grad).all():
            print(f"[NaN GRAD DETECTED] {name}")
            print(f"  grad shape: {tuple(grad.shape)}")
            print(f"  grad min: {grad.min().item():.6f}, max: {grad.max().item():.6f}")
            # 这里直接抛异常，方便你看到是哪一层
            raise RuntimeError(f"NaN/Inf gradient in {name}")

    tensor.register_hook(_hook)

def debug_stats(name, x):
    if x is None:
        print(f"[APC DEBUG] {name} is None")
        return
    x = x.detach()
    print(f"[APC DEBUG] {name}: "
          f"min={x.min().item():.3e}, max={x.max().item():.3e}, "
          f"mean={x.mean().item():.3e}, std={x.std().item():.3e}")


def check_abnormal_range(
    name,
    x: torch.Tensor,
    abs_max: float = 1e2,
    std_max: float = 1e2,
    raise_error: bool = True,
):
    """
    只在以下情况触发：
      1) 有 NaN / Inf
      2) |x| 的最大值 > abs_max
      3) 标准差 std > std_max
    平时不打印、不打扰。
    """
    if x is None:
        return

    x_detach = x.detach()

    # 1) NaN / Inf
    if not torch.isfinite(x_detach).all():
        x_min = x_detach.min().item()
        x_max = x_detach.max().item()
        x_mean = x_detach.mean().item()
        x_std = x_detach.std().item()
        print(f"[APC ALERT] {name}: contains NaN/Inf")
        print(f"  min={x_min:.3e}, max={x_max:.3e}, mean={x_mean:.3e}, std={x_std:.3e}")
        if raise_error:
            raise ValueError(f"{name} has NaN/Inf")
        return

    # 2) 数值过大 / 过小（按绝对值）
    max_abs = x_detach.abs().max().item()
    std = x_detach.std().item()

    if max_abs > abs_max or std > std_max:
        x_min = x_detach.min().item()
        x_max = x_detach.max().item()
        x_mean = x_detach.mean().item()
        print(f"[APC ALERT] {name}: abnormal range")
        print(f"  max_abs={max_abs:.3e} (limit={abs_max:.3e}), std={std:.3e} (limit={std_max:.3e})")
        print(f"  min={x_min:.3e}, max={x_max:.3e}, mean={x_mean:.3e}")
        if raise_error:
            raise ValueError(f"{name} out of normal range")


