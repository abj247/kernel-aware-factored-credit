"""Measure the decoder kernel: the mean response of the decoded image to one final-latent token (Eq. 7 with t = T and Eq. 8).

Runs the editor without noise on the calibration edits, perturbs one token of the final latent at a time with the decoder step's
exploration noise, decodes, and averages the share of the response per cell over a 21 x 21 window centred on the token. Only
tokens whose window lies inside the image enter the kernel.

  python scripts/probes/kernel.py --editor klein                 # KAFE's kernel: 80% of the window mass in 55 cells
  python scripts/probes/kernel.py --editor klein --decoder bf16   # Fig. S1b
  python scripts/probes/kernel.py --editor kontext                # Fig. S1c

Writes store/outputs/kernels/<editor>_<decoder>.npz and a .json summary. The kernels of the paper are in data/kernels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

from kafe import DATA, OUTPUTS
from kafe.editors import Editor, load_edits, load_images, noise_scale

NOISE = {"klein": 0.2, "kontext": 0.9}                            # exploration noise of the decoder step, eta_T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--editor", choices=list(NOISE), default="klein")
    ap.add_argument("--model", default="", help="local folder with the weights; default: the Hugging Face Hub")
    ap.add_argument("--decoder", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--data", type=Path, default=DATA / "magicbrush_512")
    ap.add_argument("--split", choices=["test", "train"], default="test", help="test: MagicBrush dev edits, as in the paper")
    ap.add_argument("--n", type=int, default=16, help="number of calibration edits")
    ap.add_argument("--half_width", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3, help="probe every third token in each direction")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUTPUTS / "kernels")
    args = ap.parse_args()
    editor, edits = Editor(args.editor, args.model, fp32=False), load_edits(args.data, args.split)[: args.n]
    dev, W, N = editor.dev, args.half_width, 32
    vae = editor.vae32 if args.decoder == "fp32" else editor.pipe.vae
    images = [load_images(args.data, r, dev) for r in edits]
    conditions = editor.encode([s for s, _ in images], [r["prompt"] for r in edits])
    line = range(W % args.stride, N, args.stride)
    tokens = [(y, x) for y in line for x in line]
    inner = [(y, x) for y, x in tokens if W <= y < N - W and W <= x < N - W]
    shares, t0 = [], time.time()
    with torch.no_grad():
        for i, ((source, _), cond) in enumerate(zip(images, conditions)):
            z, velocity, sigmas = editor.start(cond, source, torch.Generator(dev).manual_seed(i))
            for k in range(editor.spec.steps):
                z = z + (sigmas[k + 1] - sigmas[k]) * velocity(z, k)
            std = noise_scale(sigmas, editor.spec.steps - 1, NOISE[args.editor])[1]
            gen = torch.Generator(dev).manual_seed(4321 + i)
            noise = {t: std * torch.randn(z.shape[-1], generator=gen, device=dev) for t in tokens}
            for b in range(0, len(inner), args.batch):
                batch = inner[b:b + args.batch]
                zb = z.repeat(len(batch) + 1, 1, 1)
                for j, (y, x) in enumerate(batch):
                    zb[j + 1, y * N + x] += noise[y, x]
                img = editor.decode(zb, vae)
                cells = F.avg_pool2d((img[1:] - img[:1]).abs().mean(1, keepdim=True), 512 // N)[:, 0].double()
                for r, (y, x) in zip(cells, batch):
                    shares.append((r / r.sum())[y - W:y + W + 1, x - W:x + W + 1].cpu().numpy())
            print(f"{i + 1}/{len(edits)} edits, {len(shares)} tokens, {time.time() - t0:.0f}s", flush=True)
    kernel = np.mean(shares, 0)
    mass = np.cumsum(np.sort(kernel.flatten())[::-1]) / kernel.sum()
    summary = {"editor": args.editor, "decoder": args.decoder, "edits": len(edits), "tokens": len(shares), "std": round(std, 3),
               "window_share": round(float(kernel.sum()), 3), "cells_for_mass": {f: int(np.searchsorted(mass, f) + 1) for f in (0.5, 0.8, 0.9)}}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / f"{args.editor}_{args.decoder}.npz", kernel=kernel.astype(np.float32))
    (args.out / f"{args.editor}_{args.decoder}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
