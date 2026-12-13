"""Decoder-step credit: which reward terms each latent token receives (Sec. 4 of the paper).

The reward splits into an edit score, judged on the whole image, and a background change measured in every image cell (one
16 px cell per token, a 32 x 32 grid at 512 px). Both are normalised within a group of candidates, which gives an edit
advantage A_edit and per-cell terms c_p that add up to the background advantage (`cell_terms`, Eq. 8). A credit rule then
chooses, for every token k,

    E_k    whether the token receives A_edit              (edit gate)
    N(k)   which cells' terms c_p the token receives      (support)

and its advantage is  E_k * A_edit + sum_{p in N(k)} c_p  (Eq. 9). The rules:

    kernel          KAFE. N(k) holds the cells with the top `mass` of the measured decoder kernel centred on k, and
                    E_k = 1 when that kernel puts at least `gate` of its mass on edited cells.
    kernel_shifted  Wrong kernel: the same, with the kernel centred half an image away.
    all_cells       Per-token control: every token receives the whole reward.
    box             Box@dec: tokens in the edit box receive the edit term, the others the whole background term.
    3x3, own_cell   fixed supports of 9 cells or 1 cell.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

GRID = 32
RULES = ("all_cells", "box", "3x3", "own_cell", "kernel", "kernel_shifted")


def kernel_support(kernel: np.ndarray, mass: float, shifted: bool = False, grid: int = GRID):
    """kernel: [2W+1, 2W+1] share of a token's response at each offset. Returns, for tokens k and cells p, the support
    keep [k, p] (the largest kernel entries that hold `mass` of the window) and the kernel mass share [k, p], normalised
    over the cells inside the image."""
    k = torch.as_tensor(np.asarray(kernel, np.float32)).clamp_min(0)
    W = k.shape[0] // 2
    flat = k.flatten()
    srt, idx = flat.sort(descending=True)
    top = torch.zeros_like(flat, dtype=torch.bool)
    top[idx[(srt.cumsum(0) - srt) < mass * flat.sum()]] = True
    top = top.view_as(k)
    yy, xx = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    ty, tx = yy.reshape(-1, 1), xx.reshape(-1, 1)
    if shifted:
        ty, tx = (ty + grid // 2) % grid, (tx + grid // 2) % grid
    dy, dx = yy.reshape(1, -1) - ty, xx.reshape(1, -1) - tx
    inside = (dy.abs() <= W) & (dx.abs() <= W)
    iy, ix = dy.clamp(-W, W) + W, dx.clamp(-W, W) + W
    share = torch.where(inside, k[iy, ix], torch.zeros(()))
    return inside & top[iy, ix], share / share.sum(1, keepdim=True).clamp_min(1e-12)


def cell_change(images, sources, masks, grid: int = GRID):
    """images [B, 3, H, W] in [0, 1]; sources: PIL images; masks [B, H, W] (1 = edited). Returns the mean Lab change L of
    each cell outside the mask and the background area w of each cell, both [B, cells]. Cells with at most 5% background
    are dropped (L = w = 0)."""
    from kafe.lab import lab_l1
    L, w = [], []
    for x, src, m in zip(images, sources, masks):
        x = x.float()
        y = torch.from_numpy(np.asarray(src.convert("RGB"))).permute(2, 0, 1).float().div(255).to(x.device)
        out = (m.float().to(x.device) < 0.5).float()
        px = x.shape[-1] // grid
        area = F.avg_pool2d(out[None, None], px).reshape(-1)
        change = F.avg_pool2d((lab_l1(x, y) * out)[None, None], px).reshape(-1) / area.clamp_min(1e-6)
        valid = (area > 0.05).float()
        L.append(change * valid)
        w.append(area * valid)
    return torch.stack(L), torch.stack(w)


def cell_terms(L, w, groups):
    """Per-cell background terms c_p (Eq. 8): centred per cell and group, divided by the group's std of the total."""
    w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
    centred, scale = torch.zeros_like(L), torch.ones(len(L), device=L.device)
    for idx in groups:
        idx = torch.as_tensor(idx, device=L.device)
        centred[idx] = L[idx] - L[idx].mean(0, keepdim=True)
        if len(idx) > 1:
            scale[idx] = (w[idx] * L[idx]).sum(1).std() + 1e-4
    return -(w * centred) / scale[:, None]


def box_tokens(cover, threshold: float = 0.25):
    """Tokens of the edit box: cells with at least 25% mask coverage (the best-covered cell if none reaches it)."""
    box = cover >= threshold
    none = box.sum(1) == 0
    if none.any():
        box[none, cover[none].argmax(1)] = True
    return box


class TokenCredit:
    """advantages() returns one advantage per candidate, step and token, [S, T, K]."""

    def __init__(self, rule: str, kernel: str = "", mass: float = 0.8, gate: float = 0.05):
        assert rule in RULES, rule
        self.rule, self.gate, self.keep, self.share = rule, gate, None, None
        if rule.startswith("kernel"):
            self.keep, self.share = kernel_support(np.load(kernel)["kernel"], mass, shifted=rule == "kernel_shifted")
        elif rule == "own_cell":
            self.keep = torch.eye(GRID * GRID, dtype=torch.bool)
        elif rule == "3x3":
            eye = torch.eye(GRID * GRID).view(-1, 1, GRID, GRID)
            self.keep = F.max_pool2d(eye, 3, 1, 1).flatten(1) > 0

    def spatial(self, A_edit, L, w, groups, cover):
        """E_k * A_edit + sum_{p in N(k)} c_p for every token, [S, K]. cover [S, K]: mask coverage of each cell."""
        c = cell_terms(L, w, groups)
        if self.rule == "all_cells":
            gate, background = torch.ones_like(c), c.sum(1, keepdim=True).expand_as(c)
        elif self.rule == "box":
            box = box_tokens(cover)
            gate, background = box.float(), c.sum(1, keepdim=True) * (~box).float()
        else:
            background = c @ self.keep.to(c).T
            if self.share is not None:
                gate = (((cover > 0.5).float() @ self.share.to(c).T) >= self.gate).float()
            else:
                gate = box_tokens(cover).float()
                if self.rule == "3x3":
                    gate = F.max_pool2d(gate.view(-1, 1, GRID, GRID), 3, 1, 1).flatten(1)
        return gate * A_edit[:, None] + background

    def advantages(self, A_glob, A_edit, L, w, groups, cover, step_share):
        """step_share[t]: share of spatial credit at step t; the rest is the global advantage (Algorithm 1)."""
        spatial = self.spatial(A_edit, L, w, groups, cover)
        return torch.stack([(1 - a) * A_glob[:, None] + a * spatial for a in step_share], 1)


def rms(a) -> float:
    return float(a.pow(2).mean().sqrt())


def warmup(update: int, length: int) -> float:
    """Cosine ramp from 0 to 1 over `length` updates (alpha in Algorithm 1)."""
    t = min(max(update / max(length, 1), 0.0), 1.0)
    return 0.5 * (1 - math.cos(math.pi * t))


def per_token_loss(logratio, adv, clip: float):
    """Clipped objective with one ratio and one advantage per token. logratio, adv: [B, K]."""
    ratio = logratio.exp()
    return torch.maximum(-adv * ratio, -adv * ratio.clamp(1 - clip, 1 + clip)).mean()
