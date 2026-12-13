"""The four editors measured in the paper behind one interface, for the probes in scripts/probes.

    editor = Editor("klein")                     # klein | klein_base | kontext | qwen
    conditions = editor.encode(sources, prompts)   # text (and image) conditions; frees the text encoder afterwards
    x, velocity, sigmas = editor.start(conditions[i], source, generator)
    images = editor.decode(latents)                # fp32 decoder, differentiable, [B, 3, 512, 512] in [0, 1]

All of them pack 512 px images into a 32 x 32 grid of tokens, 16 px each. The decoder always runs in fp32: in bf16, rounding
alone spreads the effect of one token over the whole image (Fig. S1b).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch

RES, GRID = 512, 32


@dataclass(frozen=True)
class Spec:
    model: str
    steps: int
    noise: float            # exploration noise of the probe at every step
    batch: int              # perturbed copies per forward pass on a 48 GB GPU
    guidance: float = 1.0
    fp32: bool = False      # transformer in fp32 as well; the larger editors only fit in bf16
    # step whose noise scale perturbs the decoder state: -1 the decoder step's own, -2 the last transformer step's
    decoder_noise_step: int = -1


SPECS = {
    "klein": Spec("black-forest-labs/FLUX.2-klein-4B", steps=4, noise=0.5, batch=8, fp32=True, decoder_noise_step=-2),
    "klein_base": Spec("black-forest-labs/FLUX.2-klein-base-4B", steps=20, noise=0.5, batch=8, guidance=4.0, fp32=True, decoder_noise_step=-2),
    "kontext": Spec("black-forest-labs/FLUX.1-Kontext-dev", steps=6, noise=0.9, batch=8, guidance=2.5),
    "qwen": Spec("Qwen/Qwen-Image-Edit-2511", steps=4, noise=0.5, batch=2),      # with the 4-step Lightning LoRA
}


class Editor:
    def __init__(self, name: str, model: str = "", fp32: bool | None = None, device: str = "cuda"):
        self.name, self.spec, self.dev = name, SPECS[name], device
        self.dtype = torch.float32 if (self.spec.fp32 if fp32 is None else fp32) else torch.bfloat16
        self.family = "klein" if name.startswith("klein") else name
        getattr(self, f"_load_{self.family}")(model or self.spec.model)
        self.pipe.set_progress_bar_config(disable=True)
        self.vae32 = copy.deepcopy(self.pipe.vae).float().eval().requires_grad_(False)
        self.vae32.enable_slicing()

    # ---------------------------------------------------------------- FLUX.2-klein, 4 steps or base with 20 steps
    def _load_klein(self, model):
        from diffusers import Flux2KleinPipeline
        self.pipe = Flux2KleinPipeline.from_pretrained(model, torch_dtype=self.dtype).to(self.dev)

    def _encode_klein(self, source, prompt):
        out = [self.pipe.encode_prompt(prompt=[p], device=self.dev, max_sequence_length=512)
               for p in ([prompt, ""] if self.spec.guidance > 1 else [prompt])]
        return [t for pair in out for t in pair]

    def _start_klein(self, cond, source, gen):
        from kafe.sampler import encode_sources, timesteps
        tr, embeds = self.pipe.transformer, cond[0]
        src, src_ids = encode_sources(self.pipe, [source], RES, self.dev, gen)
        src = src.to(self.dtype)
        x, ids = self.pipe.prepare_latents(1, tr.config.in_channels // 4, RES, RES, embeds.dtype, self.dev, gen, None)
        ts = timesteps(self.pipe, self.spec.steps, x.shape[1], self.dev)
        self._ids = ids

        def velocity(xb, k):
            B = len(xb)
            kw = dict(hidden_states=torch.cat([xb, src.expand(B, -1, -1)], 1).to(self.dtype), guidance=None,
                      timestep=ts[k].expand(B).to(self.dtype) / 1000, img_ids=torch.cat([ids, src_ids], 1).expand(B, -1, -1), return_dict=False)
            out = [tr(encoder_hidden_states=cond[i].expand(B, -1, -1), txt_ids=cond[i + 1].expand(B, -1, -1), **kw)[0][:, : xb.shape[1]].float()
                   for i in range(0, len(cond), 2)]
            return out[0] if len(out) == 1 else out[1] + self.spec.guidance * (out[0] - out[1])
        return x, velocity

    def _decode_klein(self, latents, vae):
        from kafe.sampler import decode
        return decode(self.pipe, latents, self._ids.expand(len(latents), -1, -1), vae)

    # ---------------------------------------------------------------- FLUX.1-Kontext
    def _load_kontext(self, model):
        from diffusers import FluxKontextPipeline
        self.pipe = FluxKontextPipeline.from_pretrained(model, torch_dtype=self.dtype).to(self.dev)

    def _encode_kontext(self, source, prompt):
        return list(self.pipe.encode_prompt(prompt=[prompt], prompt_2=None, device=self.dev, max_sequence_length=128))

    def _start_kontext(self, cond, source, gen):
        embeds, pooled, text_ids = cond
        tr, proc = self.pipe.transformer, self.pipe.image_processor
        px = proc.preprocess(proc.resize(source, RES, RES), RES, RES).float()
        x, src, ids, src_ids = self.pipe.prepare_latents(px, 1, tr.config.in_channels // 4, RES, RES, self.dtype, self.dev, gen, None)
        ts, ids = self._shifted_timesteps(x.shape[1]), torch.cat([ids, src_ids], 0)
        guidance = torch.full([1], self.spec.guidance, device=self.dev, dtype=torch.float32)

        def velocity(xb, k):
            B = len(xb)
            return tr(hidden_states=torch.cat([xb.to(self.dtype), src.to(self.dtype).expand(B, -1, -1)], 1),
                      timestep=ts[k].expand(B).to(self.dtype) / 1000, guidance=guidance.expand(B), pooled_projections=pooled.expand(B, -1),
                      encoder_hidden_states=embeds.expand(B, -1, -1), txt_ids=text_ids, img_ids=ids, return_dict=False)[0][:, : xb.shape[1]].float()
        return x, velocity

    def _decode_kontext(self, latents, vae):
        out = self.pipe._unpack_latents(latents.float(), RES, RES, self.pipe.vae_scale_factor)
        return vae.decode((out / vae.config.scaling_factor + vae.config.shift_factor).to(vae.dtype), return_dict=False)[0]

    # ---------------------------------------------------------------- Qwen-Image-Edit with the 4-step Lightning LoRA
    def _load_qwen(self, model):
        from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
        shift = math.log(3)                                                     # the scheduler settings published with the LoRA
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(dict(
            base_image_seq_len=256, max_image_seq_len=8192, base_shift=shift, max_shift=shift, num_train_timesteps=1000, shift=1.0,
            shift_terminal=None, time_shift_type="exponential", use_dynamic_shifting=True))
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(model, scheduler=scheduler, torch_dtype=self.dtype)
        self.pipe.text_encoder.to(self.dev)                                      # the transformer follows after the prompts: 20B
        self.pipe.vae.to(self.dev)

    def _encode_qwen(self, source, prompt):
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
        w, h = calculate_dimensions(CONDITION_IMAGE_SIZE, 1.0)
        return list(self.pipe.encode_prompt(prompt=[prompt], image=[self.pipe.image_processor.resize(source, h, w)], device=self.dev))

    def _ready_qwen(self):
        self.pipe.load_lora_weights("lightx2v/Qwen-Image-Edit-2511-Lightning", weight_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")
        self.pipe.transformer.to(self.dev)
        self.pipe.fuse_lora()
        self.pipe.unload_lora_weights()

    def _start_qwen(self, cond, source, gen, ref: int = 1024):
        embeds, mask = cond
        tr = self.pipe.transformer
        px = self.pipe.image_processor.preprocess(source, ref, ref).unsqueeze(2)
        x, src = self.pipe.prepare_latents([px], 1, tr.config.in_channels // 4, RES, RES, self.dtype, self.dev, gen, None)
        ts, shapes = self._shifted_timesteps(x.shape[1]), [(1, GRID, GRID), (1, ref // 16, ref // 16)]

        def velocity(xb, k):
            B = len(xb)
            return tr(hidden_states=torch.cat([xb.to(self.dtype), src.to(self.dtype).expand(B, -1, -1)], 1),
                      timestep=ts[k].expand(B).to(self.dtype) / 1000, guidance=None, encoder_hidden_states=embeds.to(self.dtype).expand(B, -1, -1),
                      encoder_hidden_states_mask=None if mask is None else mask.expand(B, -1), img_shapes=[shapes] * B,
                      return_dict=False)[0][:, : xb.shape[1]].float()
        return x, velocity

    def _decode_qwen(self, latents, vae):
        out = self.pipe._unpack_latents(latents.float(), RES, RES, self.pipe.vae_scale_factor)
        mean, std = (torch.tensor(v).view(1, -1, 1, 1, 1).to(out) for v in (vae.config.latents_mean, vae.config.latents_std))
        out = (out * std + mean).to(vae.dtype)
        return torch.cat([vae.decode(out[i:i + 1], return_dict=False)[0][:, :, 0] for i in range(len(out))])

    # ---------------------------------------------------------------- shared
    def _shifted_timesteps(self, tokens):
        from diffusers.pipelines.flux.pipeline_flux_kontext import calculate_shift, retrieve_timesteps
        c = self.pipe.scheduler.config
        mu = calculate_shift(tokens, c.get("base_image_seq_len", 256), c.get("max_image_seq_len", 4096), c.get("base_shift", 0.5), c.get("max_shift", 1.15))
        return retrieve_timesteps(self.pipe.scheduler, self.spec.steps, self.dev, sigmas=np.linspace(1.0, 1 / self.spec.steps, self.spec.steps), mu=mu)[0]

    @torch.no_grad()
    def encode(self, sources, prompts):
        out = [[None if t is None else t.cpu() for t in getattr(self, f"_encode_{self.family}")(s, p)] for s, p in zip(sources, prompts)]
        for part in ("text_encoder", "text_encoder_2"):
            if getattr(self.pipe, part, None) is not None:
                getattr(self.pipe, part).to("cpu")
        torch.cuda.empty_cache()
        if self.family == "qwen":
            self._ready_qwen()
        return out

    @torch.no_grad()
    def start(self, cond, source, gen):
        """Initial noise x, the velocity function v(x, k) at step k, and the noise levels sigma_0 ... sigma_T = 0."""
        cond = [None if t is None else t.to(self.dev) for t in cond]
        x, velocity = getattr(self, f"_start_{self.family}")(cond, source, gen)
        return x.float(), velocity, self.pipe.scheduler.sigmas.to(self.dev).float()

    def decode(self, latents, vae=None):
        return ((getattr(self, f"_decode_{self.family}")(latents, vae or self.vae32).float() + 1) / 2).clamp(0, 1)


def noise_scale(sigmas, k: int, level: float) -> tuple[float, float]:
    """g_t and s_t of step k (k = 0 ... T-1) at exploration noise `level` (Eq. 2)."""
    s, nxt = float(sigmas[k]), float(sigmas[k + 1])
    g = level * math.sqrt(s / (1 - (float(sigmas[1]) if s == 1 else s)))
    return g, g * math.sqrt(s - nxt)


def sde_mean(x, v, sigmas, k: int, level: float):
    g, s = noise_scale(sigmas, k, level)
    sig, dt = float(sigmas[k]), float(sigmas[k + 1] - sigmas[k])
    return x * (1 + g**2 / (2 * sig) * dt) + v * (1 + g**2 * (1 - sig) / (2 * sig)) * dt, s


def load_edits(root, split="test", probe_only=True):
    """Rows of a prepared MagicBrush folder. probe_only keeps edits whose mask covers 3 to 35% of the image."""
    import json
    from pathlib import Path
    rows = [json.loads(line) for line in open(Path(root) / f"{split}_metadata.jsonl")]
    return [r for r in rows if 0.03 <= r["mask_frac"] <= 0.35] if probe_only else rows


def load_images(root, row, device="cuda"):
    """Source image (PIL) and edit mask (bool [512, 512])."""
    from pathlib import Path
    from PIL import Image
    src = Image.open(Path(root) / row["image"]).convert("RGB").resize((RES, RES))
    mask = Image.open(Path(root) / row["mask"]).convert("L").resize((RES, RES), Image.NEAREST)
    return src, torch.from_numpy(np.asarray(mask) > 127).to(device)
