"""Download PIE-Bench++ (700 edits) and attach the editing instructions used in the paper.

PIE-Bench++ describes each edit by a source and a target caption. We turned every caption pair into one instruction with
Qwen2.5-VL-7B-Instruct and use the same instructions for every model; they are in data/splits/piebench_instructions.jsonl.

  python scripts/data/prepare_piebench.py

Writes store/data/piebench_pp: images, masks and metadata.jsonl.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from PIL import Image

from kafe import DATA, REPO

HUB = ("UB-CVML-Group/PIE_Bench_pp", "734a53b065f9e7140489558c5d0633b241c58b24")      # dataset and revision


def decode_mask(runs: list[int]) -> np.ndarray:
    """Run-length mask, (start, length) pairs; the image border counts as edited, as in the PIE-Bench code."""
    m = np.zeros(512 * 512, dtype=np.uint8)
    for start, length in zip(runs[0::2], runs[1::2]):
        m[start:start + length] = 1
    m = m.reshape(512, 512)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = 1
    return m


def main():
    from huggingface_hub import snapshot_download
    out = DATA / "piebench_pp"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    instructions = {r["id"]: r["instruction"] for r in map(json.loads, open(REPO / "data" / "splits" / "piebench_instructions.jsonl"))}
    rows = []
    for f in sorted(Path(snapshot_download(HUB[0], repo_type="dataset", revision=HUB[1])).glob("*/V1-*.parquet")):
        for _, r in pd.read_parquet(f).iterrows():
            runs = [int(v) for v in r["mask"].split()]
            share = sum(runs[1::2]) / 512**2
            Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(out / "images" / f"{r['id']}.png")
            Image.fromarray(decode_mask(runs) * 255).save(out / "masks" / f"{r['id']}.png")
            rows.append({"id": r["id"], "category": f.parent.name, "target_prompt": r["target_prompt"].replace("[", "").replace("]", ""),
                         "partial": share <= 0.99, "image": f"images/{r['id']}.png", "mask": f"masks/{r['id']}.png", "instruction": instructions[r["id"]]})
    (out / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} edits, {sum(r['partial'] for r in rows)} with a partial mask -> {out}")


if __name__ == "__main__":
    main()
