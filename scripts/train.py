"""Train one arm of the paper on one GPU (48 GB).

  python scripts/train.py --arm kafe --seed 1
  python scripts/train.py --arm control --seed 1 --set lr=3e-5 max_updates=101

Arms and settings are in kafe/config.py. Everything is written to store/outputs/runs/<name>, <name> defaulting to <arm>_s<seed>:
LoRA checkpoints every 40 updates, heldout.jsonl with the held-out reward every 20 updates, and the full training state. A
run that stops, or that is given --time_budget, continues from that state when the same command is run again.

Structure and hyper-parameters follow Flow-GRPO's trainer (github.com/yifan123/flow_grpo, MIT).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import Flux2KleinPipeline
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from kafe import OUTPUTS, resume
from kafe.box_credit import box_credit_loss
from kafe.config import ARMS, make_config, to_dict
from kafe.credit import GRID, TokenCredit, cell_change, per_token_loss, rms, warmup
from kafe.reward import EditReward
from kafe.sampler import sample, score_actions

LORA_TARGETS = (r".*\.attn\.(to_q|to_k|to_v|add_q_proj|add_k_proj|add_v_proj|to_add_out|to_qkv_mlp_proj)"
                r"|.*\btransformer_blocks\.\d+\.attn\.to_out\.0"
                r"|.*single_transformer_blocks\.\d+\.attn\.to_out"
                r"|.*\.ff(_context)?\.linear_(in|out)")


class EditDataset(Dataset):
    """Rows of <root>/<split>_metadata.jsonl: instruction, source image and edit mask (scripts/data/prepare_magicbrush.py)."""

    def __init__(self, root: str, split: str, limit: int = 0, resolution: int = 512):
        self.root, self.res = Path(root), resolution
        self.rows = [json.loads(line) for line in open(self.root / f"{split}_metadata.jsonl")]
        self.rows = self.rows[:limit] if limit else self.rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        source = Image.open(self.root / r["image"]).convert("RGB").resize((self.res, self.res))
        mask = torch.from_numpy(np.asarray(Image.open(self.root / r["mask"]).convert("L"))).float() / 255
        return {"prompt": r["prompt"], "key": f'{r["prompt"]}_{r["image"]}', "source": source, "mask": mask}

    @staticmethod
    def collate(items):
        return {k: torch.stack([x[k] for x in items]) if k == "mask" else [x[k] for x in items] for k in items[0]}


class GroupSampler(Sampler):
    """Endless batches of one instruction repeated group_size times. The instruction depends only on the batch counter, so
    every arm and seed sees the same instructions in the same order."""

    def __init__(self, n: int, group_size: int):
        self.n, self.group_size, self.batch = n, group_size, 0

    def __iter__(self):
        while True:
            g = torch.Generator()
            g.manual_seed(42 + self.batch)
            yield [torch.randperm(self.n, generator=g)[0].item()] * self.group_size


def standardise(x, groups):
    """Centre and scale within each group of candidates; a constant group gets zeros."""
    x, out = np.asarray(x, dtype=np.float64), np.zeros(len(x))
    for idx in groups:
        out[idx] = (x[idx] - x[idx].mean()) / (x[idx].std() + 1e-4)
    return out


class Trainer:
    def __init__(self, cfg, out: Path):
        self.cfg, self.out = cfg, out
        micro = cfg.groups_per_epoch * cfg.steps                               # backward passes per epoch
        self.acc = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=micro // cfg.updates_per_epoch)
        set_seed(cfg.seed, device_specific=True)
        self.dev = self.acc.device

        pipe = Flux2KleinPipeline.from_pretrained(cfg.model, low_cpu_mem_usage=False, torch_dtype=torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)
        # dtype= also casts the buffers (the text encoder's rotary frequencies), as in the runs of the paper
        pipe.vae.requires_grad_(False).to(self.dev, dtype=torch.bfloat16)
        pipe.vae.enable_slicing()
        pipe.text_encoder.requires_grad_(False).to(self.dev, dtype=torch.bfloat16)
        pipe.transformer.requires_grad_(False).to(self.dev)
        pipe.transformer = get_peft_model(pipe.transformer, LoraConfig(
            r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
        pipe.transformer.enable_gradient_checkpointing()
        params = [p for p in pipe.transformer.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()                                            # fp32 adapter on a bf16 base
        torch.backends.cuda.matmul.allow_tf32 = True
        opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.999), weight_decay=cfg.weight_decay, eps=1e-8)

        train = EditDataset(cfg.dataset, "train", resolution=cfg.resolution)
        self.sampler = GroupSampler(len(train), cfg.group_size)
        test = EditDataset(cfg.dataset, "test", cfg.eval_edits, cfg.resolution)
        self.transformer, self.opt, loader, self.test_loader = self.acc.prepare(
            pipe.transformer, opt, DataLoader(train, batch_sampler=self.sampler, collate_fn=EditDataset.collate),
            DataLoader(test, batch_size=cfg.eval_batch, collate_fn=EditDataset.collate, num_workers=2))
        self.pipe, self.batches = pipe, iter(loader)
        self.reward = EditReward(self.dev, cfg.lam, cfg.tol)

        self.per_token = cfg.credit != "global"                                # Flow-GRPO uses one ratio per candidate
        self.credit = TokenCredit(cfg.credit, cfg.kernel, cfg.kernel_mass, cfg.edit_gate) if cfg.credit not in ("global", "box_all") else None
        self.reference = TokenCredit(cfg.match_rms_to, cfg.kernel, cfg.kernel_mass, cfg.edit_gate) if cfg.match_rms_to else None
        self.epoch, self.update, self.last_eval = 0, 0, -1
        state = resume.load_latest(str(out), self.transformer, self.opt)
        if state:
            self.epoch, self.update, self.last_eval = state["epoch"], state["global_step"], state["last_eval"]
            print(f"resumed {state['path']} at update {self.update}", flush=True)

    # ---------------------------------------------------------------- sampling
    def encode(self, prompts):
        with torch.no_grad():
            return self.pipe.encode_prompt(prompt=prompts, device=self.dev, max_sequence_length=self.cfg.max_sequence_length)

    def generate(self, batch, noise, noise_decoder):
        embeds, ids = self.encode(batch["prompt"])
        return sample(self.pipe, batch["source"], embeds, ids, self.cfg.steps, self.cfg.resolution, noise, noise_decoder, self.per_token)

    def evaluate(self):
        """Held-out reward: deterministic sampling on the first eval_edits dev edits."""
        scores = defaultdict(list)
        for batch in tqdm(self.test_loader, desc=f"held-out evaluation, update {self.update}", leave=False):
            images, _ = self.generate(batch, 0.0, 0.0)
            for k, v in self.reward(images, batch["source"], batch["mask"], batch["prompt"]).items():
                scores[k].extend(v)
        row = {"update": self.update, **{k: float(np.mean(v)) for k, v in scores.items()}}
        with open(self.out / "heldout.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        wandb.log({f"heldout/{k}": v for k, v in row.items() if k != "update"}, step=self.update)
        print("held-out " + " ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)

    def rollout(self):
        """One epoch of candidates with their rewards, per-cell background change and edit-mask coverage."""
        cfg, parts, keys, rewards = self.cfg, [], [], defaultdict(list)
        for i in tqdm(range(cfg.groups_per_epoch), desc=f"epoch {self.epoch}: sampling", leave=False):
            self.sampler.batch = self.epoch * cfg.groups_per_epoch + i
            batch = next(self.batches)
            images, rec = self.generate(batch, cfg.noise, cfg.noise_decoder)
            for k, v in self.reward(images, batch["source"], batch["mask"], batch["prompt"]).items():
                rewards[k].extend(v)
            mask = batch["mask"].to(self.dev)
            rec["cell_change"], rec["cell_area"] = cell_change(images, batch["source"], mask)
            rec["cover"] = torch.nn.functional.adaptive_avg_pool2d(mask[:, None], (GRID, GRID)).flatten(1)
            parts.append(rec)
            keys += batch["key"]
        data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        groups = [np.flatnonzero([k == key for k in keys]) for key in dict.fromkeys(keys)]
        return data, {k: np.array(v) for k, v in rewards.items()}, groups

    # ---------------------------------------------------------------- credit
    def assign(self, data, rewards, groups):
        """Adds the advantages of this epoch to `data` (Algorithm 1)."""
        cfg = self.cfg
        A_glob = standardise(rewards["reward"], groups)
        A_edit, A_bg = (standardise(s * rewards[k], groups) for s, k in ((1, "edit"), (-1, "background")))
        A_edit, A_bg = (A_glob if a.std() < 1e-6 else a for a in (A_edit, A_bg))
        A_glob, A_edit, A_bg = (torch.as_tensor(a, device=self.dev).float() for a in (A_glob, A_edit, A_bg))
        data["A_glob"], data["A_regions"] = A_glob, torch.stack([A_edit, A_bg], 1)
        ramp = warmup(self.update, cfg.warmup)
        self.share = [ramp * s for s in cfg.credit_steps]
        log = {f"train/{k}": v.mean() for k, v in rewards.items()} | {"train/warmup": ramp, "epoch": self.epoch}
        if self.credit:
            args = (A_glob, A_edit, data["cell_change"], data["cell_area"], groups, data["cover"], self.share)
            A = self.credit.advantages(*args)
            if self.reference:                                                 # supplement: control at KAFE's advantage size
                A[:, -1] *= rms(self.reference.advantages(*args)[:, -1]) / max(rms(A[:, -1]), 1e-8)
            data["A_token"] = A
            log |= {"train/decoder_step_advantage_rms": rms(A[:, -1])}
        wandb.log(log, step=self.update)

    def policy_loss(self, batch, log_prob, t):
        cfg = self.cfg
        logratio = (log_prob - batch["log_probs"][:, t]).float()
        if cfg.credit == "global":
            A = batch["A_glob"].clamp(-cfg.clip_adv, cfg.clip_adv)
            return per_token_loss(logratio[:, None], A[:, None], cfg.clip_ratio)
        if cfg.credit == "box_all":
            return box_credit_loss(logratio, batch["cover"], batch["A_regions"], batch["A_glob"], self.share[t], cfg.clip_ratio, cfg.clip_adv)
        return per_token_loss(logratio, batch["A_token"][:, t].clamp(-cfg.clip_adv, cfg.clip_adv), cfg.clip_ratio)

    # ---------------------------------------------------------------- optimisation
    def drop_constant_groups(self, data):
        """Leaves out candidates with a zero global advantage (groups whose rewards are all equal), as Flow-GRPO does, but
        keeps enough of them that the rest still splits into groups_per_epoch equal batches."""
        keep = data["A_glob"] != 0
        idle, missing = torch.where(~keep)[0], -int(keep.sum()) % self.cfg.groups_per_epoch
        keep[idle[torch.randperm(len(idle))[:missing]]] = True
        return {k: v[keep] for k, v in data.items()}

    def optimise(self, data):
        cfg, data = self.cfg, self.drop_constant_groups(data)
        n = len(data["A_glob"])
        order = torch.randperm(n, device=self.dev).view(cfg.groups_per_epoch, -1)
        batches = [{k: v[idx] for k, v in data.items()} for idx in order]
        noise = [cfg.noise] * (cfg.steps - 1) + [cfg.noise_decoder]
        # Old log-probabilities from the training forward pass. The sampler batches tokens differently, and at the low noise
        # of the decoder step that rounding difference alone puts every ratio outside the clip range.
        with torch.no_grad():
            for b in batches:
                for t in range(cfg.steps):
                    b["log_probs"][:, t] = score_actions(self.transformer, self.pipe, b, t, noise[t], self.per_token)[0]
        self.transformer.train()
        info = defaultdict(list)
        for b in tqdm(batches, desc=f"epoch {self.epoch}: training", leave=False):
            for t in range(cfg.steps):
                with self.acc.accumulate(self.transformer):
                    log_prob, mean, g = score_actions(self.transformer, self.pipe, b, t, noise[t], self.per_token)
                    with torch.no_grad(), self.transformer.disable_adapter():
                        _, mean_ref, _ = score_actions(self.transformer, self.pipe, b, t, noise[t], self.per_token)
                    policy = self.policy_loss(b, log_prob, t)
                    kl = (((mean - mean_ref) ** 2).mean((1, 2), keepdim=True) / (2 * g**2)).mean()   # as in Flow-GRPO's code
                    loss = (policy + cfg.kl * kl) * cfg.step_weight[t]
                    self.acc.backward(loss)
                    if self.acc.sync_gradients:
                        self.acc.clip_grad_norm_(self.transformer.parameters(), cfg.max_grad_norm)
                    self.opt.step()
                    self.opt.zero_grad()
                for k, v in (("policy_loss", policy), ("kl", kl), ("loss", loss)):
                    info[k].append(v.detach())
                if self.acc.sync_gradients:
                    row = {k: float(torch.stack(v).mean()) for k, v in info.items()}
                    wandb.log({f"train/{k}": v for k, v in row.items()}, step=self.update)
                    print(f"[update {self.update}] " + " ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
                    self.update += 1
                    info.clear()

    # ---------------------------------------------------------------- main loop
    def save_lora(self):
        self.transformer.save_pretrained(self.out / "checkpoints" / f"checkpoint-{self.update}" / "lora")

    def save_state(self):
        return resume.save_state(str(self.out), self.transformer, self.opt, self.epoch, self.update, {"last_eval": self.last_eval})

    def train(self, time_budget: float = 0):
        cfg, start, first, longest = self.cfg, time.time(), self.epoch, 0.0
        while True:
            if self.update >= cfg.max_updates:
                self.save_lora()
                self.save_state()
                print(f"done: {self.update} updates", flush=True)
                return
            if time_budget and self.epoch > first and time.time() - start + 1.3 * longest + 120 > time_budget:
                print(f"time budget reached, saved {self.save_state()}", flush=True)
                return
            t0 = time.time()
            self.transformer.eval()
            self.pipe.text_encoder.to(self.dev)
            self.reward.park(True)
            if self.epoch % cfg.eval_every == 0 and self.epoch != self.last_eval:
                self.evaluate()
                self.last_eval = self.epoch
            if self.epoch % cfg.save_every == 0:
                self.save_lora()
            if self.epoch > first and self.epoch % cfg.state_every == 0:
                self.save_state()
            data, rewards, groups = self.rollout()
            self.assign(data, rewards, groups)
            self.pipe.text_encoder.to("cpu")                                   # room for the backward pass on 48 GB
            self.reward.park(False)
            self.optimise(data)
            self.epoch += 1
            longest = max(longest, time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=1, help="seed number of the paper (1, 2, 6)")
    ap.add_argument("--name", default="", help="run folder; default <arm>_s<seed>")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="override fields of kafe/config.py")
    ap.add_argument("--time_budget", type=float, default=0, help="save the state and exit before this many seconds (short jobs)")
    args = ap.parse_args()
    cfg = make_config(args.arm, args.seed, args.set)
    name = args.name or f"{args.arm}_s{args.seed}"
    out = OUTPUTS / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"arm": args.arm, **to_dict(cfg)}, indent=1) + "\n")
    wandb.init(project=os.environ.get("WANDB_PROJECT", "kafe"), name=name, id=name, resume="allow", config=to_dict(cfg),
               mode=os.environ.get("WANDB_MODE", "disabled"))
    Trainer(cfg, out).train(args.time_budget)


if __name__ == "__main__":
    main()
