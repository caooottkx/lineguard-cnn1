"""LineGuard CNN 的输入模块。只读观测图，使用 0..16 灰度，无需真实遮挡位置。"""

import numpy as np


def candidate_lines(z, *, raw=True, affine=True, tau=2.5, adjacent=True):
    """对最后一个维度的 8 个像素拟合直线，返回 (样本数, 8) 行标记。"""
    candidates = np.ptp(z, axis=2) <= 2 if raw else np.zeros(z.shape[:2], bool)
    if affine:
        t = np.arange(8, dtype=np.float32) - 3.5
        slope = (z * t).sum(axis=2, keepdims=True) / 42
        # 极差与常数平移无关，可直接省略线性回归的截距。
        candidates |= np.ptp(z - slope * t, axis=2) <= tau
    if not adjacent:
        return candidates
    pair = candidates[:, 1:] & candidates[:, :-1]
    return np.pad(pair, ((0, 0), (1, 0))) | np.pad(pair, ((0, 0), (0, 1)))


def detect(x, affine=True, *, direction="both", raw=True, tau=2.5, adjacent=True):
    if x.ndim != 3 or x.shape[1:] != (8, 8):
        raise ValueError("Expected N x 8 x 8")
    if direction not in ("both", "rows", "cols"):
        raise ValueError(direction)
    settings = {"raw": raw, "affine": affine, "tau": tau, "adjacent": adjacent}
    m = np.zeros(x.shape, bool)
    if direction != "cols":
        m |= candidate_lines(x, **settings)[:, :, None]
    if direction != "rows":
        m |= candidate_lines(x.transpose(0, 2, 1), **settings)[:, None, :]
    return m


def fuse(x, mask, *, replacement=0.5, expose=True):
    """replacement=None 保留灰度，expose=False 将辅助通道置零。"""
    gray = x.astype(np.float32) / 16
    if replacement is not None:
        gray = np.where(mask, replacement, gray).astype(np.float32)
    channel = mask if expose else np.zeros_like(mask)
    return np.stack([gray, channel], axis=-1)


def encode(x, mode="full", affine=True):
    if mode not in ("full", "replace", "mask", "clean_cnn", "aug"):
        raise ValueError(mode)
    mask = detect(x, affine) if mode in ("full", "replace", "mask") else np.zeros_like(x, bool)
    return fuse(x, mask, replacement=None if mode == "mask" else 0.5, expose=mode != "replace")
