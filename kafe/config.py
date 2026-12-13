"""Training settings of the paper and one entry per arm.

Every arm shares the settings in `Config`; `ARMS` lists the few fields in which an arm differs. `make_config` applies the
arm, the seed and any command-line overrides, in that order.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, fields, replace

from kafe import DATA, KERNELS


@dataclass
class Config:
    # editor and data
    model: str = "black-forest-labs/FLUX.2-klein-4B"
    dataset: str = str(DATA / "magicbrush_512_sub1500")   # 1,500 MagicBrush training edits, 517 dev edits
    resolution: int = 512
    max_sequence_length: int = 512

    # sampling: T = 4 steps, all of them stochastic during training
    steps: int = 4
    group_size: int = 8                # G candidates per instruction
    groups_per_epoch: int = 8          # instructions per epoch
    noise: float = 0.5                 # eta_t at the transformer steps
    noise_decoder: float = 0.2         # eta_T at the decoder step (s_T = 0.27)

    # credit
    credit: str = "kernel"             # decoder-step rule: global | box_all | all_cells | box | 3x3 | own_cell | kernel | kernel_shifted
    credit_steps: tuple = (0, 0, 0, 1)  # share of spatial credit at each step after the warm-up
    warmup: int = 100                  # updates of the cosine warm-up from global to spatial credit
    kernel: str = str(KERNELS / "flux2_klein_fp32.npz")
    kernel_mass: float = 0.8           # f: kernel mass kept in each token's support (55 cells)
    edit_gate: float = 0.05            # tau: kernel mass on edited cells that opens a token's edit gate
    match_rms_to: str = ""             # "kernel": rescale decoder-step advantages to KAFE's RMS on the same batch

    # reward: R = EditScore / 10 - lam * max(0, Lab change outside the mask - tol)
    lam: float = 0.1
    tol: float = 1.5

    # optimisation
    lora_rank: int = 64
    lora_alpha: int = 128
    lr: float = 1e-4
    weight_decay: float = 1e-4
    kl: float = 0.004                  # beta: KL weight towards the base editor
    clip_ratio: float = 1e-4
    clip_adv: float = 5.0
    max_grad_norm: float = 1.0
    updates_per_epoch: int = 2
    step_weight: tuple = (1, 1, 1, 0.1)   # omega_t: loss weight of each step
    max_updates: int = 301             # 300 updates; the paper evaluates the checkpoint of update 280

    # logging and checkpoints, in epochs of 2 updates
    eval_every: int = 10
    eval_edits: int = 256
    eval_batch: int = 8
    save_every: int = 20
    state_every: int = 4
    seed: int = 42                     # seed 1 of the paper; see make_config


#: arm -> (name in the paper, fields that differ from Config)
ARMS: dict[str, tuple[str, dict]] = {
    # Table 1 and Table 2
    "flow_grpo":         ("Flow-GRPO", dict(credit="global")),
    "box_all":           ("Box@all", dict(credit="box_all", credit_steps=(0.5, 0.5, 0.5, 0.5))),
    "box_dec":           ("Box@dec", dict(credit="box")),
    "wrong_kernel":      ("Wrong kernel", dict(credit="kernel_shifted")),
    "control":           ("Per-token control", dict(credit="all_cells")),
    "dec_3x3":           ("3x3@dec", dict(credit="3x3")),
    "kafe":              ("KAFE", dict()),
    # Table 3, ablations
    "kernel50":          ("Kernel-50%", dict(kernel_mass=0.5)),
    "own_cell":          ("Own cell@dec", dict(credit="own_cell")),
    "kafe_all_steps":    ("KAFE at all steps", dict(credit_steps=(1, 1, 1, 1))),
    "kafe_w1":           ("KAFE, omega_T = 1", dict(step_weight=(1, 1, 1, 1))),
    # Supplement, gain at matched update size
    "control_rescaled":  ("Rescaled control", dict(credit="all_cells", match_rms_to="kernel")),
    "control_lowweight": ("Low-weight control", dict(credit="all_cells", step_weight=(1, 1, 1, 0.01))),
}


def make_config(arm: str, seed: int = 1, overrides: list[str] = ()) -> Config:
    """seed: the paper's seed number (seed s sets every random generator to 41 + s). overrides: ["lr=3e-5", ...]."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose one of {', '.join(ARMS)}")
    cfg = replace(Config(), **ARMS[arm][1], seed=41 + seed)
    types = {f.name: type(getattr(cfg, f.name)) for f in fields(cfg)}
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or key not in types:
            raise ValueError(f"bad override {item!r}; fields: {', '.join(types)}")
        value = value if types[key] is str else types[key](ast.literal_eval(value))
        cfg = replace(cfg, **{key: value})
    assert len(cfg.credit_steps) == len(cfg.step_weight) == cfg.steps
    return cfg


def to_dict(cfg: Config) -> dict:
    return asdict(cfg)
