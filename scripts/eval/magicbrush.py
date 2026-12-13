"""MagicBrush, Table 1: edit the 517 dev images and score them.

Against the human-edited target: L1, CLIP-I (ViT-B/32) and DINO (ViT-S/16). Against the source, outside the mask: PSNR, SSIM,
LPIPS (AlexNet) and Lab change.

  python scripts/eval/magicbrush.py base kafe_s1_u280 control_s1_u280

Images go to store/outputs/edits/magicbrush/<run>/, per-edit scores to store/outputs/eval/magicbrush/<run>.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from kafe import DATA, OUTPUTS
from kafe.evaluation import background_metrics, generate, to_tensor

ROOT = DATA / "magicbrush_512"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="base, or <arm>_s<seed>_u<update>")
    ap.add_argument("--limit", type=int, default=0, help="score only the first edits")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(ROOT / "test_metadata.jsonl")][: args.limit or None]
    for r in rows:
        r["stem"] = f"{r['img_id']}_{r['turn_index']}"
    for run in args.runs:
        generate(run, [(r["stem"], ROOT / r["image"], r["prompt"]) for r in rows], OUTPUTS / "edits" / "magicbrush" / run)

    import lpips
    import open_clip
    import timm
    clip, _, clip_pre = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai", device="cuda")
    dino = timm.create_model("vit_small_patch16_224.dino", pretrained=True, num_classes=0).cuda().eval()
    dino_pre = timm.data.create_transform(**timm.data.resolve_data_config({}, model=dino))
    alex = lpips.LPIPS(net="alex", verbose=False).cuda()
    clip.eval()
    out = OUTPUTS / "eval" / "magicbrush"
    out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        scores = []
        with torch.no_grad():
            for r in rows:
                edit, src, tgt = (Image.open(p).convert("RGB") for p in (OUTPUTS / "edits" / "magicbrush" / run / f"{r['stem']}.png", ROOT / r["image"], ROOT / r["target"]))
                edit = edit if edit.size == src.size else edit.resize(src.size, Image.BICUBIC)
                mask = torch.from_numpy(np.asarray(Image.open(ROOT / r["mask"]).convert("L")) > 127).cuda()
                a, b = clip.encode_image(torch.stack([clip_pre(edit), clip_pre(tgt)]).cuda()).float()
                c, d = dino(torch.stack([dino_pre(edit), dino_pre(tgt)]).cuda()).float()
                scores.append({"edit": r["stem"], "L1": float((to_tensor(edit) - to_tensor(tgt)).abs().mean()),
                               "CLIP-I": float(F.cosine_similarity(a, b, dim=0)), "DINO": float(F.cosine_similarity(c, d, dim=0)),
                               **background_metrics(to_tensor(edit), to_tensor(src), mask, alex)})
        df = pd.DataFrame(scores)
        df.to_csv(out / f"{run}.csv", index=False)
        print(f"{run}: {len(df)} edits  " + "  ".join(f"{k} {v:.4f}" for k, v in df.mean(numeric_only=True).items()), flush=True)


if __name__ == "__main__":
    main()
