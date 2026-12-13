"""PIE-Bench++, Table 2: preservation on images, instructions and masks not seen in training.

Struct is the structure distance to the source (x 1000), the mean squared difference between the key self-similarity matrices
of DINO ViT-B/8, on all 700 edits. 529 of the masks cover the whole image, so PSNR, SSIM, LPIPS and Lab change outside the mask,
and CLIP-T inside it, use the 171 edits with a partial mask.

  python scripts/eval/piebench.py base kafe_s1_u280 control_s1_u280

Images go to store/outputs/edits/piebench/<run>/, per-edit scores to store/outputs/eval/piebench/<run>.csv.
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

ROOT = DATA / "piebench_pp"


class Structure:
    """Key self-similarity of the last DINO ViT-B/8 block at 224 px."""

    def __init__(self):
        import timm
        self.net = timm.create_model("vit_base_patch8_224.dino", pretrained=True, num_classes=0).cuda().eval()
        attn = self.net.blocks[-1].attn
        attn.qkv.register_forward_hook(lambda _, __, out: setattr(
            self, "keys", out.reshape(*out.shape[:2], 3, attn.num_heads, -1)[:, :, 1].flatten(2)))
        self.mean, self.std = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))

    def __call__(self, x):
        self.net((F.interpolate(x[None], size=(224, 224), mode="bilinear", align_corners=False) - self.mean) / self.std)
        k = F.normalize(self.keys[0], dim=-1)
        return k @ k.T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="base, or <arm>_s<seed>_u<update>")
    ap.add_argument("--limit", type=int, default=0, help="score only the first edits")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(ROOT / "metadata.jsonl")][: args.limit or None]
    for run in args.runs:
        generate(run, [(r["id"], ROOT / r["image"], r["instruction"]) for r in rows], OUTPUTS / "edits" / "piebench" / run)

    import lpips
    import open_clip
    clip, _, clip_pre = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai", device="cuda")
    tokenize, structure, alex = open_clip.get_tokenizer("ViT-L-14-quickgelu"), Structure(), lpips.LPIPS(net="alex", verbose=False).cuda()
    clip.eval()

    def clip_t(x, text):
        x = Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
        return float(100 * (F.normalize(clip.encode_image(clip_pre(x)[None].cuda()).float(), dim=-1) @ text.T).clamp_min(0))

    out = OUTPUTS / "eval" / "piebench"
    out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        scores = []
        with torch.no_grad():
            for r in rows:
                src, edit = (Image.open(p).convert("RGB") for p in (ROOT / r["image"], OUTPUTS / "edits" / "piebench" / run / f"{r['id']}.png"))
                edit = edit if edit.size == src.size else edit.resize(src.size, Image.BICUBIC)
                e, s = to_tensor(edit), to_tensor(src)
                text = F.normalize(clip.encode_text(tokenize([r["target_prompt"]]).cuda()).float(), dim=-1)
                row = {"edit": r["id"], "Struct": float(1e3 * F.mse_loss(structure(e), structure(s))), "CLIP-T": clip_t(e, text)}
                if r["partial"]:
                    mask = torch.from_numpy(np.asarray(Image.open(ROOT / r["mask"]).convert("L")) > 127).cuda()
                    row |= {"CLIP-T edit": clip_t(e * mask, text), **background_metrics(e, s, mask, alex)}
                scores.append(row)
        df = pd.DataFrame(scores)
        df.to_csv(out / f"{run}.csv", index=False)
        print(f"{run}: {len(df)} edits  " + "  ".join(f"{k} {v:.4f}" for k, v in df.mean(numeric_only=True).items()), flush=True)


if __name__ == "__main__":
    main()
