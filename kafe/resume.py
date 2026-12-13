"""Full training-state checkpoints, so one training run can be split into short Slurm jobs.

When long GPU jobs queue for days, an arm can run as a chain of short jobs (slurm/chain.sh). Each job stops itself before the wall clock, saving the LoRA weights, the optimizer moments,
the epoch / update counters and every RNG state; the next job loads the newest state and continues the same run. The
prompt order is a function of the epoch, so a resumed run sees the same data.

  st = load_latest(save_dir, peft_model, optimizer)          # None when nothing was saved yet
  save_state(save_dir, peft_model, optimizer, epoch, global_step, {"last_eval_epoch": e})
"""
from __future__ import annotations

import glob
import os
import random
import shutil

import numpy as np
import torch


def state_dirs(save_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(save_dir, "state", "epoch_*")), key=lambda p: int(p.rsplit("_", 1)[1]))


def save_state(save_dir: str, model, optimizer, epoch: int, global_step: int, extra: dict | None = None, keep: int = 2) -> str:
    from peft import get_peft_model_state_dict
    root = os.path.join(save_dir, "state")
    os.makedirs(root, exist_ok=True)
    tmp, final = os.path.join(root, f"tmp_epoch_{epoch}"), os.path.join(root, f"epoch_{epoch}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    lora = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()}
    rng = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    torch.save({"lora": lora, "optimizer": optimizer.state_dict(), "epoch": epoch, "global_step": global_step, "rng": rng,
                **(extra or {})}, os.path.join(tmp, "trainer.pt"))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)                                    # a job killed mid-save leaves only a tmp_ folder behind
    for d in state_dirs(save_dir)[:-keep]:
        shutil.rmtree(d, ignore_errors=True)
    return final


def load_latest(save_dir: str, model, optimizer):
    from peft import set_peft_model_state_dict
    ds = state_dirs(save_dir)
    if not ds:
        return None
    st = torch.load(os.path.join(ds[-1], "trainer.pt"), map_location="cpu", weights_only=False)
    res = set_peft_model_state_dict(model, st["lora"])
    unexpected = getattr(res, "unexpected_keys", [])
    assert not unexpected, f"LoRA state does not match the model: {unexpected[:5]}"
    optimizer.load_state_dict(st["optimizer"])
    torch.set_rng_state(st["rng"]["torch"])
    np.random.set_state(st["rng"]["numpy"])
    random.setstate(st["rng"]["python"])
    if st["rng"]["cuda"]:
        torch.cuda.set_rng_state_all(st["rng"]["cuda"])
    st["path"] = ds[-1]
    return st
