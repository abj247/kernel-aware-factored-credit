"""Where does a token's action land? Fig. 2a, Sec. 5.2 and Table S1.

For each of 64 groups of 4 x 4 tokens and each step t, adds the step's own exploration noise to the group's tokens in z_t, runs
the remaining steps without noise, decodes, and records where the image changes (Eq. 7). The unperturbed state sits in the
same batch, so numerical batch effects cancel.

  python scripts/probes/locality.py --editor klein --n 8
  python scripts/probes/locality.py --editor klein_base --n 6 --states 1 10 16 18 19 20
  python scripts/probes/locality.py --editor kontext --n 32
  python scripts/probes/locality.py --editor qwen --n 32
A long probe can be split with --skip and --out and joined with --merge <folder> <folder> ...

Writes store/outputs/locality/<editor>/: rows.csv (one row per edit, step and group), maps_<edit>.npz (responses on the 32 x 32
cell grid) and summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from kafe import DATA, OUTPUTS
from kafe.editors import RES, SPECS, Editor, load_edits, load_images, noise_scale

SIDE, BLOCK = 8, 64                                               # 8 x 8 groups, each covering a 64 px block


def summarise(rows: pd.DataFrame, out: Path):
    """Own-block share: median over groups. From outside the box: per edit, the part of the response inside the edit mask that
    comes from groups with less than 25% mask coverage; median over edits."""
    table = {}
    for t, d in rows.groupby("step"):
        outside = d[d.cover < 0.25].groupby("edit").in_mask.sum() / d.groupby("edit").in_mask.sum()
        table[int(t)] = {"own_block_share": round(100 * d.own_block.median(), 1), "from_outside_box": round(100 * outside.median(), 1),
                         "edits": int(d.edit.nunique())}
    rows.to_csv(out / "rows.csv", index=False)
    (out / "summary.json").write_text(json.dumps(table, indent=1) + "\n")
    print(pd.DataFrame(table).T.rename_axis("step").to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--editor", choices=list(SPECS), default="klein")
    ap.add_argument("--model", default="", help="local folder with the weights; default: the Hugging Face Hub")
    ap.add_argument("--data", type=Path, default=DATA / "magicbrush_512")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n", type=int, default=8, help="number of dev edits")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--states", type=int, nargs="+", default=None, help="steps to probe; default all")
    ap.add_argument("--merge", type=Path, nargs="+", default=None, help="only join the rows of these folders")
    args = ap.parse_args()
    out = args.out or OUTPUTS / "locality" / args.editor
    out.mkdir(parents=True, exist_ok=True)
    if args.merge:
        return summarise(pd.concat([pd.read_csv(d / "rows.csv") for d in args.merge], ignore_index=True), out)

    editor, edits, rows, t0 = Editor(args.editor, args.model), load_edits(args.data)[args.skip: args.skip + args.n], [], time.time()
    spec, dev = editor.spec, editor.dev
    images = [load_images(args.data, r, dev) for r in edits]
    conditions = editor.encode([s for s, _ in images], [r["prompt"] for r in edits])
    tokens = torch.arange(32 * 32, device=dev).view(32, 32)
    groups = [tokens[y * 4:y * 4 + 4, x * 4:x * 4 + 4].reshape(-1) for y in range(SIDE) for x in range(SIDE)]
    T = spec.steps
    for i, (row, (source, mask), cond) in enumerate(zip(edits, images, conditions)):
        name, maps = f"{row['img_id']}_{row['turn_index']}", {}
        with torch.no_grad():
            x, velocity, sigmas = editor.start(cond, source, torch.Generator(dev).manual_seed(args.skip + i))
            states = [x]
            for k in range(T):
                states.append(states[-1] + (sigmas[k + 1] - sigmas[k]) * velocity(states[-1], k))
            noise = torch.randn(x.shape, generator=torch.Generator(dev).manual_seed(1234 + args.skip + i), device=dev)
            cover = F.avg_pool2d(mask[None, None].float(), BLOCK).flatten().tolist()
            for t in args.states or range(1, T + 1):
                std = noise_scale(sigmas, t - 1 if t < T else T + spec.decoder_noise_step, spec.noise)[1]
                response = []
                for b in range(0, len(groups), spec.batch):
                    z = states[t].repeat(spec.batch + 1, 1, 1)               # row 0 stays unperturbed
                    for j, idx in enumerate(groups[b:b + spec.batch]):
                        z[j + 1, idx] += std * noise[0, idx]
                    for k in range(t, T):
                        z = z + (sigmas[k + 1] - sigmas[k]) * velocity(z, k)
                    y = editor.decode(z)
                    response.append((y[1:] - y[:1]).abs().mean(1)[: len(groups) - b])
                response = torch.cat(response)
                total = response.sum((1, 2)).clamp_min(1e-9)
                blocks = F.avg_pool2d(response[:, None], BLOCK).flatten(1) * BLOCK**2
                for g in range(len(groups)):
                    rows.append({"edit": name, "step": t, "group": g, "cover": cover[g], "std": std, "total": float(total[g]),
                                 "in_mask": float((response[g] * mask).sum()), "own_block": float(blocks[g, g] / total[g])})
                maps[f"step{t}"] = F.avg_pool2d(response[:, None], RES // 32)[:, 0].cpu().numpy().astype(np.float16)
        np.savez_compressed(out / f"maps_{name}.npz", mask=F.avg_pool2d(mask[None, None].float(), RES // 32)[0, 0].cpu().numpy(), **maps)
        print(f"{i + 1}/{len(edits)} {name} {time.time() - t0:.0f}s", flush=True)
    summarise(pd.DataFrame(rows), out)


if __name__ == "__main__":
    main()
