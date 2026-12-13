"""Download MagicBrush and export it as editing datasets at 512 px.

Writes two folders under store/data:
  magicbrush_512           all training edits that pass the mask filter, and the 517 dev edits used for evaluation
  magicbrush_512_sub1500   the 1,500 training edits of the paper (data/splits/magicbrush_train1500.txt) and the same dev edits
Each folder has {train,test}_metadata.jsonl with the instruction and the paths of the source image, the edit mask (255 =
edited) and the human-edited target. Images are centre-cropped to a square; the edited region is the transparent part of
MagicBrush's mask image; edits whose mask covers less than 0.5% or more than 60% of the image are left out. Each turn of a
multi-turn session counts as its own edit.

  python scripts/data/prepare_magicbrush.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image

from kafe import DATA, REPO


def square(img: Image.Image, res: int, resample=Image.BICUBIC) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((res, res), resample)


def export(split: str, raw: Path, out: Path, res: int):
    from datasets import load_dataset
    ds = load_dataset("parquet", data_files=sorted(str(p) for p in raw.glob(f"data/{split}-*.parquet")), split="train")
    for sub in ("images", "masks", "targets"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    name, rows = {"train": "train", "dev": "test"}[split], []
    for r in ds:
        mask = r["mask_img"]
        if mask.mode != "RGBA":
            continue
        source, target = r["source_img"].convert("RGB"), r["target_img"].convert("RGB")
        mask = Image.fromarray(((np.asarray(mask)[..., 3] < 128) * 255).astype(np.uint8)).resize(source.size, Image.NEAREST)
        target = target if target.size == source.size else target.resize(source.size, Image.BICUBIC)
        mask = np.asarray(square(mask, res, Image.BILINEAR)) > 127
        if not 0.005 <= mask.mean() <= 0.6:
            continue
        stem = f"{r['img_id']}_{r['turn_index']}"
        square(source, res).save(out / "images" / f"{stem}.png")
        square(target, res).save(out / "targets" / f"{stem}.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / "masks" / f"{stem}.png")
        rows.append({"prompt": r["instruction"], "image": f"images/{stem}.png", "mask": f"masks/{stem}.png",
                     "target": f"targets/{stem}.png", "img_id": r["img_id"], "turn_index": int(r["turn_index"]),
                     "mask_frac": float(mask.mean()), "split": name})
    write(out / f"{name}_metadata.jsonl", rows)


def write(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows):5d} edits -> {path}")


def subset(full: Path, out: Path, keys: Path):
    keep = set(keys.read_text().split())
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "masks", "targets"):
        if not (out / sub).exists():
            (out / sub).symlink_to((full / sub).resolve())
    rows = [json.loads(line) for line in open(full / "train_metadata.jsonl")]
    rows = [r for r in rows if f"{r['img_id']}_{r['turn_index']}" in keep]
    assert len(rows) == len(keep), f"{len(rows)} of {len(keep)} training edits found"
    write(out / "train_metadata.jsonl", rows)
    write(out / "test_metadata.jsonl", [json.loads(line) for line in open(full / "test_metadata.jsonl")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=None, help="local copy of osunlp/MagicBrush; downloaded if not given")
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--res", type=int, default=512)
    args = ap.parse_args()
    if args.raw is None:
        from huggingface_hub import snapshot_download
        args.raw = Path(snapshot_download("osunlp/MagicBrush", repo_type="dataset", allow_patterns="data/*"))
    full = args.out / "magicbrush_512"
    for split in ("train", "dev"):
        export(split, args.raw, full, args.res)
    subset(full, args.out / "magicbrush_512_sub1500", REPO / "data" / "splits" / "magicbrush_train1500.txt")


if __name__ == "__main__":
    main()
