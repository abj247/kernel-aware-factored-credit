"""Shared pieces of the two benchmarks: run names, deterministic generation, background metrics, paired bootstrap.

A run is named <arm>_s<seed>_u<update>, for example kafe_s1_u280; its weights are read from
store/outputs/runs/<arm>_s<seed>/checkpoints/checkpoint-<update>/lora. `base` is the editor without training.
"""
from __future__ import annotations

import re
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from kafe import OUTPUTS

MODEL = "black-forest-labs/FLUX.2-klein-4B"


def lora_path(run: str) -> Path | None:
    if run == "base":
        return None
    m = re.fullmatch(r"(.+)_u(\d+)", run)
    assert m, f"{run!r} is not 'base' or <run>_u<update>"
    path = OUTPUTS / "runs" / m[1] / "checkpoints" / f"checkpoint-{m[2]}" / "lora"
    assert path.exists(), f"{path} not found; train it with: python scripts/train.py --name {m[1]} ..."
    return path


def generate(run: str, jobs, out: Path, seed: int = 0):
    """jobs: (file stem, source image path, instruction). Four deterministic steps, one image at a time, the same initial noise
    for every edit and run. Edits that exist are skipped. Runs in its own process, so that the editor's GPU memory is free again
    afterwards."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in jobs if not (out / f"{j[0]}.png").exists()]
    if jobs:
        process = get_context("spawn").Process(target=_generate, args=(run, lora_path(run), jobs, out, seed))
        process.start()
        process.join()
        if process.exitcode:
            raise SystemExit(f"generation failed for {run}")


def _generate(run, lora, jobs, out, seed):
    from diffusers import Flux2KleinPipeline
    from PIL import Image
    pipe = Flux2KleinPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    if lora:
        from peft import PeftModel
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora).merge_and_unload()
    pipe.set_progress_bar_config(disable=True)
    t0 = time.time()
    for n, (stem, source, prompt) in enumerate(jobs, 1):
        src = Image.open(source).convert("RGB")
        pipe(prompt=prompt, image=[src], height=src.height, width=src.width, num_inference_steps=4, guidance_scale=1.0,
             generator=torch.Generator("cuda").manual_seed(seed)).images[0].save(out / f"{stem}.png")
        if n % 100 == 0:
            print(f"{run}: {n}/{len(jobs)} edits, {time.time() - t0:.0f}s", flush=True)


def to_tensor(im):
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1).cuda()


def background_metrics(edit, source, mask, lpips_net) -> dict:
    """Change from the source outside the mask: PSNR, SSIM and LPIPS with the mask region set to zero in both images (the
    PIE-Bench protocol), and the mean Lab change. edit, source [3, H, W]; mask bool [H, W]."""
    from skimage.metrics import structural_similarity
    from kafe.lab import lab_l1
    keep = (~mask).float()
    e, s, area = edit * keep, source * keep, keep.sum().clamp_min(1)
    mse = ((e - s) ** 2).sum() / (3 * area)
    ssim = structural_similarity(e.permute(1, 2, 0).cpu().numpy(), s.permute(1, 2, 0).cpu().numpy(), channel_axis=2, data_range=1.0)
    return {"PSNR": float(10 * torch.log10(1 / mse.clamp_min(1e-10))), "SSIM": float(ssim),
            "LPIPS": float(lpips_net(e[None] * 2 - 1, s[None] * 2 - 1)), "Lab": float((lab_l1(edit, source) * keep).sum() / area)}


def bootstrap(x, n: int = 2000):
    """Mean of paired differences with its 95% percentile interval over edits."""
    x, rng = np.asarray(x), np.random.default_rng(0)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), *(float(v) for v in np.percentile(means, [2.5, 97.5]))
