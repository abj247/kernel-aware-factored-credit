"""CIELAB change between two images (D65), the preservation measure of the reward and of the evaluation."""
from __future__ import annotations

import torch

_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])


def rgb_to_lab(x: torch.Tensor) -> torch.Tensor:
    """sRGB in [0, 1], [..., 3, H, W] -> Lab."""
    x = x.clamp(0, 1)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum("ij,...jhw->...ihw", _M.to(x), lin) / _WHITE.to(x)[:, None, None]
    eps, kappa = 216 / 24389, 24389 / 27
    f = torch.where(xyz > eps, xyz.clamp_min(1e-8) ** (1 / 3), (kappa * xyz + 16) / 116)
    fx, fy, fz = f[..., 0, :, :], f[..., 1, :, :], f[..., 2, :, :]
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], dim=-3)


def lab_l1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-pixel mean absolute Lab difference, [..., H, W]."""
    return (rgb_to_lab(x) - rgb_to_lab(y)).abs().mean(-3)
