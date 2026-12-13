"""Grids of edits with the background PSNR and the change outside the mask (Figs. 1, 4 and S3 to S5).

  python scripts/figures/qualitative.py --figure main        # the edits of Fig. 4
  python scripts/figures/qualitative.py --bench piebench --edits 724000000003 614000000001 --runs base kafe_s1_u280

Needs the edited images written by scripts/eval. --figure: teaser (Fig. 1), main (Fig. 4), random, magicbrush, piebench (supplement).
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
from PIL import Image

from kafe import DATA, OUTPUTS

LABEL = {"base": "Base", "flow_grpo": "Flow-GRPO", "box_all": "Box@all", "control": "Per-token control", "box_dec": "Box@dec",
         "wrong_kernel": "Wrong kernel", "dec_3x3": "3×3@dec", "kafe": "KAFE (ours)"}
ALL = ["base", "flow_grpo_s1_u40", "box_all_s1_u40", "control_s1_u280", "box_dec_s1_u280", "wrong_kernel_s1_u280", "dec_3x3_s1_u280", "kafe_s1_u280"]
FIGURES = {
    "teaser": ("magicbrush", ["234956_1", "177572_1"], ["control_s1_u280", "kafe_s1_u280"]),
    "main": ("magicbrush", ["369969_1", "29324_1", "49_3", "178928_1"], ["base", "flow_grpo_s1_u40", "box_all_s1_u40", "control_s1_u280", "kafe_s1_u280"]),
    "random": ("magicbrush", "random", ALL),
    "magicbrush": ("magicbrush", ["177572_1", "475195_1", "7730_1", "429011_1", "80932_1", "209923_1"], ALL),
    "piebench": ("piebench", ["724000000003", "614000000001", "712000000004", "421000000003", "324000000006", "424000000004"], ALL),
}


def load_rows(bench):
    root = DATA / {"magicbrush": "magicbrush_512", "piebench": "piebench_pp"}[bench]
    rows = [json.loads(line) for line in open(root / ("test_metadata.jsonl" if bench == "magicbrush" else "metadata.jsonl"))]
    return root, {r["id"] if bench == "piebench" else f"{r['img_id']}_{r['turn_index']}": r for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", choices=list(FIGURES), default=None)
    ap.add_argument("--bench", choices=["magicbrush", "piebench"], default="magicbrush")
    ap.add_argument("--edits", nargs="+", default=[])
    ap.add_argument("--runs", nargs="+", default=ALL)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    bench, edits, runs = FIGURES[args.figure] if args.figure else (args.bench, args.edits, args.runs)
    root, rows = load_rows(bench)
    if edits == "random":                                                      # six dev edits, uniformly at random with a fixed seed
        ids = sorted(rows)
        edits = [ids[i] for i in sorted(np.random.default_rng(517).choice(len(ids), 6, replace=False))]
    read = lambda p: np.asarray(Image.open(p).convert("RGB").resize((512, 512)), np.float32) / 255
    cmap = matplotlib.colormaps["inferno"].copy()
    cmap.set_bad("#cfe9ec")
    target = bench == "magicbrush"
    n = 1 + len(runs) + target
    fig, axes = plt.subplots(len(edits), n, figsize=(1.1 * n, 1.1 * len(edits)), squeeze=False, gridspec_kw={"wspace": 0.02, "hspace": 0.02})
    for line, edit in zip(axes, edits):
        row = rows[edit]
        src = read(root / row["image"])
        mask = np.asarray(Image.open(root / row["mask"]).convert("L").resize((512, 512))) > 127
        line[0].imshow(src)
        line[0].contour(mask.astype(float), levels=[0.5], colors="#00b7c7", linewidths=0.7)
        line[0].text(0.03, 0.03, row.get("instruction") or row["prompt"], transform=line[0].transAxes, fontsize=4.5, color="w", wrap=True, bbox=dict(fc="k", ec="none", alpha=0.6, pad=1))
        for ax, run in zip(line[1:], runs):
            img = read(OUTPUTS / "edits" / bench / run / f"{edit}.png")
            psnr = 10 * np.log10(1 / max(((img - src) ** 2)[~mask].mean(), 1e-10))
            ax.imshow(img)
            ax.text(0.03, 0.97, f"{psnr:.1f}", transform=ax.transAxes, fontsize=5, color="w", va="top", bbox=dict(fc="k", ec="none", alpha=0.55, pad=1))
            inset = ax.inset_axes([0.6, 0, 0.4, 0.4])
            inset.imshow(np.where(mask, np.nan, np.abs(img - src).mean(-1)), cmap=cmap, vmin=0, vmax=0.25)
            inset.set(xticks=[], yticks=[])
        if target:
            line[-1].imshow(read(root / row["target"]))
    for ax, name in zip(axes[0], ["Source", *(LABEL.get(r.rsplit("_s", 1)[0], r) for r in runs), *(["Target"] if target else [])]):
        ax.set_title(name, fontsize=6)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.axis("off")
    out = args.out or OUTPUTS / "figures" / f"qualitative_{args.figure or bench}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=250)
    print("wrote", out)


if __name__ == "__main__":
    main()
