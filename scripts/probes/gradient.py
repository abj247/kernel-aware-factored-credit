"""How close is each credit rule's gradient to the exact background gradient? Sec. 5.3 and Table S2.

For each dev edit, runs the transformer steps once and draws M decoder-step actions z_i = mu + s * eps_i. The objective is the
differentiable part of the reward, J = -lam * sum_p w_p L_p.
  reference   g = E[dJ/dz], by backpropagation through the fp32 decoder at K fresh actions (equal to dE[J]/dmu by Stein's lemma)
  estimate    for token k, the group mean of eps_ik * A_ik / s, with A_ik = -lam * sum_{p in N(k)} w_p (L_ip - group mean)
Reports, per rule and group size G, the cosine and the relative error |g_hat - g| / |g|, averaged over disjoint groups and then
over edits, and the share of edits on which the rule beats the Per-token control.

  python scripts/probes/gradient.py --editor klein
  python scripts/probes/gradient.py --editor klein --bf16_rewards   # also estimates from rewards decoded in bf16, as in training
  python scripts/probes/gradient.py --editor kontext

Writes store/outputs/gradient/<editor>/per_edit.csv and summary.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from kafe import DATA, KERNELS, OUTPUTS
from kafe.credit import GRID, box_tokens, kernel_support
from kafe.editors import Editor, load_edits, load_images, sde_mean
from kafe.lab import lab_l1

SETTINGS = {  # kernel, exploration noise at the transformer steps and at the decoder step
    "klein": ("flux2_klein_fp32.npz", 0.9, 0.2),
    "kontext": ("flux1_kontext_fp32.npz", 0.9, 0.9),
}
NAMES = {"control": "Per-token control", "box_dec": "Box@dec", "wrong_kernel": "Wrong kernel", "dec_3x3": "3x3@dec",
         "own_cell": "Own cell@dec", "kernel50": "Kernel-50%", "kafe": "KAFE"}


def supports(kernel):
    eye = torch.eye(GRID * GRID)
    return {"control": torch.ones(GRID**2, GRID**2), "wrong_kernel": kernel_support(kernel, 0.8, shifted=True)[0].float(),
            "dec_3x3": F.max_pool2d(eye.view(-1, 1, GRID, GRID), 3, 1, 1).flatten(1), "own_cell": eye,
            "kernel50": kernel_support(kernel, 0.5)[0].float(), "kafe": kernel_support(kernel, 0.8)[0].float()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--editor", choices=list(SETTINGS), default="klein")
    ap.add_argument("--model", default="", help="local folder with the weights; default: the Hugging Face Hub")
    ap.add_argument("--data", type=Path, default=DATA / "magicbrush_512")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n", type=int, default=48, help="number of dev edits")
    ap.add_argument("--m", type=int, default=256, help="decoder-step actions per edit")
    ap.add_argument("--k", type=int, default=16, help="backpropagated actions for the reference")
    ap.add_argument("--groups", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--bf16_rewards", action="store_true")
    args = ap.parse_args()
    out = args.out or OUTPUTS / "gradient" / args.editor
    out.mkdir(parents=True, exist_ok=True)
    kernel, noise, noise_T = SETTINGS[args.editor]
    editor, edits = Editor(args.editor, args.model, fp32=False), load_edits(args.data, probe_only=False)[: args.n]
    dev, T = editor.dev, editor.spec.steps
    rules = {k: v.to(dev) for k, v in supports(np.load(KERNELS / kernel)["kernel"]).items()}
    images = [load_images(args.data, r, dev) for r in edits]
    conditions = editor.encode([s for s, _ in images], [r["prompt"] for r in edits])

    # decoder-step mean and noise scale of every edit; the transformer then makes room for the decoder's backward pass
    actions = []
    for i, ((source, _), cond) in enumerate(zip(images, conditions)):
        gen = torch.Generator(dev).manual_seed(i)
        with torch.no_grad():
            x, velocity, sigmas = editor.start(cond, source, gen)
            for t in range(T - 1):
                mean, s = sde_mean(x, velocity(x, t), sigmas, t, noise)
                x = mean + s * torch.randn(x.shape, generator=gen, device=dev)
            actions.append((*sde_mean(x, velocity(x, T - 1), sigmas, T - 1, noise_T), gen))
        del velocity
    editor.pipe.transformer.to("cpu")
    torch.cuda.empty_cache()

    cos = lambda a, b: F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    records, t0 = [], time.time()
    for i, (row, (source, mask), (mu, s, gen)) in enumerate(zip(edits, images, actions)):
        src = torch.from_numpy(np.asarray(source).copy()).permute(2, 0, 1).float().div(255).to(dev)
        bg = (~mask).float()
        px = 512 // GRID
        area = F.avg_pool2d(bg[None, None], px).flatten()
        valid = (area > 0.05).float()
        w = area * valid / (area * valid).sum()
        cover = F.avg_pool2d(mask[None, None].float(), px).flatten(1)
        keep = rules | {"box_dec": (~box_tokens(cover)[0])[:, None].float().expand(GRID**2, GRID**2)}

        def cell_lab(z, vae=None):
            lab = lab_l1(editor.decode(z, vae), src.expand(len(z), -1, -1, -1))
            return F.avg_pool2d((lab * bg)[:, None], px).flatten(1) / area.clamp_min(1e-6) * valid

        with torch.no_grad():
            eps = torch.randn((args.m, *mu.shape[1:]), generator=gen, device=dev)
            chunks = [mu + s * e for e in eps.split(args.batch)]
            L = {"": torch.cat([cell_lab(z) for z in chunks])}
            if args.bf16_rewards:
                L["_bf16"] = torch.cat([cell_lab(z.bfloat16(), editor.pipe.vae) for z in chunks])
        grads = []
        for e in torch.randn((args.k, *mu.shape[1:]), generator=gen, device=dev):
            z = (mu + s * e[None]).detach().requires_grad_(True)
            grads.append(torch.autograd.grad(-args.lam * (cell_lab(z) * w).sum(), z)[0][0])
        grads = torch.stack(grads)
        g = grads.mean(0)
        rec = {"edit": f"{row['img_id']}_{row['turn_index']}", "reference_split_half_cos": cos(*(h.mean(0) for h in grads.chunk(2)))}
        values, order = defaultdict(list), torch.randperm(args.m, generator=torch.Generator().manual_seed(i)).to(dev)
        for G in args.groups:
            for idx in order[: args.m // G * G].view(-1, G):
                A = {}
                for src_name, cells in L.items():
                    terms = -args.lam * w * (cells[idx] - cells[idx].mean(0)) * G / (G - 1)       # unbiased group baseline
                    for rule, N in keep.items():
                        A[rule + src_name] = terms @ N.T
                        est = (eps[idx] * A[rule + src_name][..., None]).mean(0) / s
                        values[f"cos{src_name}_{rule}_G{G}"].append(cos(est, g))
                        values[f"err{src_name}_{rule}_G{G}"].append(((est - g).norm() / g.norm()).item())
                if args.bf16_rewards:
                    values[f"advantage_corr_bf16_G{G}"].append(torch.corrcoef(torch.stack([A["kafe"].flatten(), A["kafe_bf16"].flatten()]))[0, 1].item())
        records.append(rec | {k: float(np.mean(v)) for k, v in values.items()})
        print(f"{i + 1}/{len(edits)} {time.time() - t0:.0f}s cos G{args.groups[0]}: "
              + " ".join(f"{r}={records[-1][f'cos_{r}_G{args.groups[0]}']:.3f}" for r in keep), flush=True)
        del eps, grads

    df = pd.DataFrame(records)
    df.to_csv(out / "per_edit.csv", index=False)
    table = []
    for rule, name in NAMES.items():
        for G in args.groups:
            c, e = df[f"cos_{rule}_G{G}"], df[f"err_{rule}_G{G}"]
            table.append({"rule": name, "G": G, "cosine": c.mean(), "relative_error": e.mean(),
                          "cosine_beats_control": (c > df[f"cos_control_G{G}"]).mean(), "error_beats_control": (e < df[f"err_control_G{G}"]).mean()}
                         | ({"cosine_bf16": df[f"cos_bf16_{rule}_G{G}"].mean()} if args.bf16_rewards else {}))
    table = pd.DataFrame(table)
    table.to_csv(out / "summary.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"split-half cosine of the reference: {df.reference_split_half_cos.mean():.3f}")


if __name__ == "__main__":
    main()
