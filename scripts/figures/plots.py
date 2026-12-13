"""Plots of the paper from measured data; each is skipped if its input is missing.

  python scripts/figures/plots.py

  locality.pdf   share of a token group's response in its own block, per step and editor (Sec. 5.2, Table S1)
  kernels.pdf    the decoder kernels and their cumulative mass (Fig. 2b, Fig. S1)
  gains.pdf      per-edit PSNR gain of KAFE over the control (Fig. S2)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from kafe import KERNELS, OUTPUTS, REPO

plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
ORANGE, BLUE, GREY = "#D55E00", "#0072B2", "#8a8a8a"


def locality(out: Path):
    runs = [(n, f) for n, f in (("FLUX.2-klein, 4 steps", "klein"), ("FLUX.2-klein base, 20 steps", "klein_base"), ("FLUX.1-Kontext", "kontext"),
                                ("Qwen-Image-Edit", "qwen")) if (OUTPUTS / "locality" / f / "summary.json").exists()]
    if not runs:
        return print("locality: run scripts/probes/locality.py first")
    fig, axes = plt.subplots(1, len(runs), figsize=(1.8 * len(runs), 1.6), sharey=True, squeeze=False)
    for ax, (name, f) in zip(axes[0], runs):
        s = json.loads((OUTPUTS / "locality" / f / "summary.json").read_text())
        ax.bar(list(s), [v["own_block_share"] for v in s.values()], color=[BLUE] * (len(s) - 1) + [ORANGE])
        ax.axhline(100 / 64, color="k", lw=0.5, ls=":")
        ax.set_title(name, fontsize=7)
        ax.set_xlabel("step (orange: decoder step)")
    axes[0, 0].set_ylabel("own-block share (%)")
    fig.savefig(out / "locality.pdf", bbox_inches="tight")


def kernels(out: Path):
    files = [("klein, fp32 decoder", "flux2_klein_fp32", "#333333"), ("klein, bf16 decoder", "flux2_klein_bf16", GREY), ("Kontext, fp32 decoder", "flux1_kontext_fp32", BLUE)]
    fig, axes = plt.subplots(1, 4, figsize=(7, 1.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.5], "wspace": 0.35})
    for ax, (name, f, color) in zip(axes, files):
        k = np.load(KERNELS / f"{f}.npz")["kernel"].astype(float)
        k /= k.sum()
        W, order = len(k) // 2, np.argsort(k.flatten())[::-1]
        cum = np.cumsum(k.flatten()[order])
        support = np.zeros(k.size)
        support[order[cum - k.flatten()[order] < 0.8]] = 1
        ax.imshow(k, cmap="magma", norm=LogNorm(k.max() * 1e-3, k.max()), extent=(-W - .5, W + .5, W + .5, -W - .5))
        ax.contour(range(-W, W + 1), range(-W, W + 1), support.reshape(k.shape), levels=[0.5], colors="#56B4E9", linewidths=0.7)
        ax.set_title(f"{name}\n80% of the mass: {int(support.sum())} cells", fontsize=6.5)
        axes[3].plot(range(1, k.size + 1), 100 * cum, color=color, lw=1, label=name)
    axes[3].set(xscale="log", xlabel="cells, largest first", ylabel="kernel mass (%)", ylim=(0, 100))
    axes[3].legend(fontsize=5.5, frameon=False)
    fig.savefig(out / "kernels.pdf", bbox_inches="tight")


def gains(out: Path, results: Path):
    a, b = (pd.read_csv(results / "magicbrush" / f"{r}_s1_u280.csv").set_index("edit").PSNR for r in ("kafe", "control"))
    g = (a - b).dropna()
    fig, ax = plt.subplots(figsize=(3.3, 1.5))
    ax.hist(g.clip(-12, 20), bins=np.arange(-12, 20.5), color=ORANGE, alpha=0.85)
    ax.axvline(0, color="k", lw=0.6)
    ax.axvline(g.median(), color="k", lw=0.6, ls=":")
    ax.set(xlabel="PSNR outside the mask, KAFE $-$ Per-token control (dB)", ylabel="edits",
           title=f"median {g.median():+.1f} dB; KAFE better on {100 * (g > 0).mean():.0f}% of {len(g)} edits")
    fig.savefig(out / "gains.pdf", bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    locality(args.out)
    kernels(args.out)
    gains(args.out, args.results)
    print("wrote", *sorted(p.name for p in args.out.glob("*.pdf")), "to", args.out)


if __name__ == "__main__":
    main()
