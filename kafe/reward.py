"""Training reward (Eq. 6): R = F / 10 - lam * max(0, L_bg - tol).

F is EditScore-7B's instruction-following score in [0, 10] and L_bg the mean absolute Lab change from the source image outside
the edit mask.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from kafe.editscore import EditScorer
from kafe.lab import lab_l1


def to_pil(x: torch.Tensor) -> Image.Image:
    return Image.fromarray((x.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))


class EditReward:
    def __init__(self, device, lam: float = 0.1, tol: float = 1.5):
        self.scorer, self.lam, self.tol = EditScorer(device=device), lam, tol

    @torch.no_grad()
    def __call__(self, images, sources, masks, prompts) -> dict[str, np.ndarray]:
        """images [B, 3, H, W] in [0, 1]; sources: PIL images; masks [B, H, W] (1 = edited). Returns, per image, the edit
        score in [0, 1], the background change L_bg and the reward."""
        edit = self.scorer.follow(sources, [to_pil(x) for x in images], list(prompts)) / 10
        change = []
        for x, src, m in zip(images, sources, masks):
            x = x.float()
            y = torch.from_numpy(np.asarray(src.convert("RGB"))).permute(2, 0, 1).float().div(255).to(x.device)
            out = m.to(x.device) < 0.5
            change.append(float((lab_l1(x, y) * out).sum() / out.sum().clamp_min(1)))
        change = np.array(change)
        return {"edit": edit, "background": change, "reward": edit - self.lam * np.maximum(0.0, change - self.tol)}

    def park(self, on_gpu: bool):
        self.scorer.park(on_gpu)
