"""Box@all: region credit at every step, our adaptation of SpatialFlow-GRPO to dataset masks and to our reward.

Each region r (edit box, background) has one ratio, the exponential of the mean token log-ratio inside it, and one advantage,
the region's standardised reward mixed with the global advantage. Region losses are weighted by (n_r + 0.01)^0.7, with n_r the
number of tokens in the region. SpatialFlow's third region, other instances, is empty here because MagicBrush has a single
mask per edit; it keeps its small weight, a uniform token average and the global advantage.
"""
from __future__ import annotations

import torch

from kafe.credit import box_tokens


def box_credit_loss(logratio, cover, A_regions, A_glob, share: float, clip: float, clip_adv: float,
                    power: float = 0.7, offset: float = 1e-2):
    """logratio [B, K]; cover [B, K] mask coverage; A_regions [B, 2] (edit, background); A_glob [B]; share: regional part
    of the advantage at this step."""
    box = box_tokens(cover).float()
    member = torch.stack([box, torch.zeros_like(box), 1 - box], -1)                      # [B, K, 3]
    size = member.sum(1)
    empty = torch.full_like(member, 1 / member.shape[1])
    member = torch.where(size[:, None] > 1e-9, member / size[:, None].clamp_min(1e-9), empty)
    A_glob = A_glob[:, None]
    A = torch.cat([A_regions[:, :1], A_glob, A_regions[:, 1:]], 1)
    A = torch.clamp((1 - share) * A_glob + share * A, -clip_adv, clip_adv)
    ratio = (member * logratio[..., None]).sum(1).div(member.sum(1).clamp_min(1e-6)).exp()
    term = torch.minimum(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A)
    weight = (size + offset) ** power
    return -(weight / weight.sum(1, keepdim=True) * term).sum(1).mean()
