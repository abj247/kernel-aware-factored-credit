"""Print Tables 1, 2, 3 and S3 from per-edit scores, with the training runs behind every row.

  python scripts/eval/tables.py                          # the scores of the paper, shipped in results/
  python scripts/eval/tables.py --results store/outputs/eval   # your own runs

Missing runs are skipped. Intervals: 95% paired bootstrap over edits, 2,000 resamples. They measure the variation over edits
for fixed trained models, not the variation over training seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from kafe import OUTPUTS, REPO
from kafe.evaluation import bootstrap

SEEDS = (1, 2, 6)
MB = ["L1", "CLIP-I", "DINO", "PSNR", "SSIM", "LPIPS", "Lab"]
PIE = ["Struct", "PSNR", "SSIM", "LPIPS", "Lab"]
LOWER = {"L1", "LPIPS", "Lab", "Struct"}


class Scores:
    def __init__(self, root: Path, bench: str):
        self.dir = root / bench

    def __call__(self, run: str) -> pd.DataFrame | None:
        f = self.dir / f"{run}.csv"
        return pd.read_csv(f, dtype={"edit": str}).set_index("edit") if f.exists() else None

    def mean(self, runs, cols):
        d = [self(r) for r in runs]
        return None if any(x is None for x in d) else np.mean([x[cols].mean().to_numpy() for x in d], 0)

    def gain(self, run, ref, col):
        """Paired per-edit improvement of run over ref; positive is better."""
        a, b = self(run), self(ref)
        if a is None or b is None:
            return None
        return ((a[col] - b[col]) * (-1 if col in LOWER else 1)).dropna().to_numpy()


def at(arm, seeds, update=280):
    return [f"{arm}_s{s}_u{update}" for s in seeds]


def show(title, rows, cols):
    rows = [r for r in rows if r]
    print(f"\n{title}")
    if not rows:
        return print("  (no scores found)")
    print(pd.DataFrame(rows, columns=cols).fillna("").to_string(index=False))


def row(name, runs, values, digits):
    return None if values is None else [name, runs, *(f"{v:.{d}f}" for v, d in zip(values, digits))]


def interval(x, digits=2):
    if x is None:
        return None
    m, lo, hi = bootstrap(x)
    return f"{m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def label(seeds, update):
    return f"seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}; update {update}"


def table1(mb):
    digits = (4, 3, 3, 2, 3, 4, 2)
    rows = [row("Base", "no training", mb.mean(["base"], MB), digits)]
    for name, arm, seeds, u in (("Flow-GRPO", "flow_grpo", (1,), 40), ("Box@all", "box_all", (1,), 40), ("Box@dec", "box_dec", (1,), 280),
                                ("Wrong kernel", "wrong_kernel", (1,), 280), ("Per-token control", "control", SEEDS, 280),
                                ("3x3@dec", "dec_3x3", SEEDS, 280), ("KAFE", "kafe", SEEDS, 280)):
        rows.append(row(name, label(seeds, u), mb.mean(at(arm, seeds, u), MB), digits))
    for name, arm in (("KAFE - control", "control"), ("KAFE - 3x3@dec", "dec_3x3")):
        a, b = mb.mean(at("kafe", SEEDS), MB), mb.mean(at(arm, SEEDS), MB)
        if a is not None and b is not None:
            sign = [-1 if c in LOWER else 1 for c in MB]
            rows.append([name, "same seeds, + is better", *(f"{v:+.{d}f}" for v, d in zip((a - b) * sign, (4, 4, 4, 2, 4, 4, 2)))])
    show("Table 1. MagicBrush, 517 dev edits", rows, ["arm", "runs", *MB])


def table2(pie):
    digits = (1, 2, 3, 4, 2)
    arms = (("Flow-GRPO", "flow_grpo", 40), ("Box@all", "box_all", 40), ("Per-token control", "control", 280), ("Box@dec", "box_dec", 280),
            ("Wrong kernel", "wrong_kernel", 280), ("3x3@dec", "dec_3x3", 280), ("KAFE", "kafe", 280))
    rows = [row("Base", "no training", pie.mean(["base"], PIE), digits)]
    rows += [row(n, label((1,), u), pie.mean(at(a, (1,), u), PIE), digits) for n, a, u in arms]
    for name, ref in (("KAFE - control", "control_s1_u280"), ("KAFE - 3x3@dec", "dec_3x3_s1_u280"), ("KAFE - Base", "base")):
        g = [pie.gain("kafe_s1_u280", ref, c) for c in PIE]
        if all(x is not None for x in g):
            rows.append([name, "seed 1, + is better", *(interval(x, d) for x, d in zip(g, (1, 2, 3, 3, 2)))])
    show("Table 2. PIE-Bench++; Struct on 700 edits, the rest on the 171 edits with a partial mask", rows, ["arm", "runs", *PIE])


def heldout(root: Path, arm, seeds, lo, hi):
    """Held-out reward averaged over the evaluations of updates lo to hi, then over seeds."""
    f, out = root / "heldout_reward.csv", []
    log = pd.read_csv(f) if f.exists() else None
    for s in seeds:
        run = f"{arm}_s{s}"
        own = OUTPUTS / "runs" / run / "heldout.jsonl"
        d = log[log.run == run] if log is not None else pd.DataFrame(map(json.loads, open(own))) if own.exists() else pd.DataFrame()
        d = d[d["update"].between(lo, hi)].drop_duplicates("update", keep="last") if len(d) else d
        if len(d) < 5:
            return "--"
        out.append(d.reward.mean())
    return f"{np.mean(out):.3f}"


def table3(mb, root):
    rows = []
    for name, steps, cells, arm, seeds, u in (
            ("Per-token control", "T", 1024, "control", SEEDS, 280), ("KAFE", "T", 55, "kafe", SEEDS, 280), ("3x3@dec", "T", 9, "dec_3x3", SEEDS, 280),
            ("Box@all", "all", "box", "box_all", (1,), 40), ("Box@dec", "T", "box", "box_dec", (1,), 280), ("Wrong kernel", "T", 55, "wrong_kernel", (1,), 280),
            ("Kernel-50%", "T", 5, "kernel50", (1,), 280), ("Own cell@dec", "T", 1, "own_cell", (1,), 280),
            ("KAFE at all steps", "all", 55, "kafe_all_steps", (1,), 280), ("KAFE, omega_T = 1", "T", 55, "kafe_w1", (1,), 280), ("KAFE", "T", 55, "kafe", (1,), 280)):
        g = [mb.gain(r, f"control_s{s}_u280", "PSNR") for r, s in zip(at(arm, seeds, u), seeds)]
        if any(x is None for x in g):
            continue
        gain = "--" if arm == "control" else interval(g[0]) if len(seeds) == 1 else f"{np.mean([x.mean() for x in g]):+.2f}"
        rows.append([name, steps, cells, label(seeds, u), gain, heldout(root, arm, seeds, 20, 100), heldout(root, arm, seeds, 220, 300)])
    show("Table 3. Ablations: PSNR gain over the control of the same seed (dB), and held-out reward", rows,
         ["arm", "steps", "cells", "runs", "PSNR gain", "reward 20-100", "reward 220-300"])


def table_s3(mb):
    rows = []
    for name, arm in (("Rescaled control", "control_rescaled"), ("Low-weight control", "control_lowweight"), ("Wrong kernel", "wrong_kernel"), ("KAFE", "kafe")):
        g, k = mb.gain(f"{arm}_s1_u280", "control_s1_u280", "PSNR"), mb.gain("kafe_s1_u280", f"{arm}_s1_u280", "PSNR")
        rows.append([name, "seed 1; update 280", interval(g), "--" if arm == "kafe" else interval(k)] if g is not None and k is not None else None)
    show("Table S3. PSNR gain at matched update size (dB)", rows, ["arm", "runs", "over the control", "KAFE minus arm"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    mb, pie = Scores(args.results, "magicbrush"), Scores(args.results, "piebench")
    table1(mb)
    table2(pie)
    table3(mb, args.results)
    table_s3(mb)


if __name__ == "__main__":
    main()
