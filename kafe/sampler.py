"""Stochastic sampling for FLUX.2-klein with per-token log-probabilities.

`sde_step` is Flow-GRPO's SDE step (Eq. 2; github.com/yifan123/flow_grpo, MIT) with an option to keep one log-probability
per token (Eq. 3). `sample` follows diffusers' Flux2KleinPipeline, takes one source image per sample, and gives the decoder
step its own, smaller noise level.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
from diffusers.utils.torch_utils import randn_tensor


def sde_step(scheduler, velocity, timestep, latents, noise_level: float, next_latents=None, per_token: bool = True):
    """One step z_{t-1} -> z_t. With next_latents given, scores that action instead of sampling one.
    Returns (z_t, log-probability [B, K] or [B], mean, g_t)."""
    velocity, latents = velocity.float(), latents.float()                  # bf16 overflows in the mean
    index = [scheduler.index_for_timestep(t) for t in timestep]
    shape = (-1, *([1] * (latents.ndim - 1)))
    sigma = scheduler.sigmas[index].view(shape)
    dt = scheduler.sigmas[[i + 1 for i in index]].view(shape) - sigma
    g = torch.sqrt(sigma / (1 - torch.where(sigma == 1, scheduler.sigmas[1].item(), sigma))) * noise_level
    mean = latents * (1 + g**2 / (2 * sigma) * dt) + velocity * (1 + g**2 * (1 - sigma) / (2 * sigma)) * dt
    std = g * torch.sqrt(-1 * dt)
    if next_latents is None:
        next_latents = mean + std * randn_tensor(velocity.shape, device=velocity.device, dtype=velocity.dtype)
    next_latents = next_latents.float()
    log_prob = (-((next_latents.detach() - mean) ** 2) / (2 * std**2) - torch.log(std)
                - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi))))
    log_prob = log_prob.mean(-1) if per_token else log_prob.mean(tuple(range(1, log_prob.ndim)))
    return next_latents, log_prob, mean, g


def encode_sources(pipe, images, size: int, device, generator=None):
    """PIL images, one per sample -> reference tokens [B, N, C] and their position ids."""
    px = torch.cat([pipe.image_processor.preprocess(im, height=size, width=size, resize_mode="crop") for im in images])
    lat = pipe._encode_vae_image(px.to(device=device, dtype=pipe.vae.dtype), generator=generator)
    ids = pipe._prepare_image_ids([lat[:1]]).to(device).repeat(lat.shape[0], 1, 1)
    return pipe._pack_latents(lat), ids


def decode(pipe, latents, latent_ids, vae=None):
    """Final latents -> image in [-1, 1], with `vae` in place of the pipeline's decoder if given."""
    vae = vae or pipe.vae
    out = pipe._unpack_latents_with_ids(latents, latent_ids)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(out.device, out.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(out.device, out.dtype)
    return vae.decode(pipe._unpatchify_latents(out * std + mean).to(vae.dtype), return_dict=False)[0]


def timesteps(pipe, steps: int, tokens: int, device):
    sigmas = np.linspace(1.0, 1 / steps, steps)
    ts, _ = retrieve_timesteps(pipe.scheduler, steps, device, sigmas=sigmas, mu=compute_empirical_mu(image_seq_len=tokens, num_steps=steps))
    return ts


@torch.no_grad()
def sample(pipe, sources, prompt_embeds, text_ids, steps: int, size: int, noise: float, noise_decoder: float, per_token: bool = True):
    """Returns the images in [0, 1] and everything the trainer needs to score the same actions again. noise_decoder = 0
    makes the decoder step deterministic (evaluation)."""
    device = next(pipe.transformer.parameters()).device
    B = prompt_embeds.shape[0]
    latents, latent_ids = pipe.prepare_latents(B, pipe.transformer.config.in_channels // 4, size, size, prompt_embeds.dtype, device, None, None)
    source_latents, source_ids = encode_sources(pipe, sources, size, device)
    source_latents = source_latents.to(prompt_embeds.dtype)
    ts = timesteps(pipe, steps, latents.shape[1], device)
    pipe.scheduler.set_begin_index(0)
    trajectory, log_probs = [latents], []
    for i, t in enumerate(ts):
        velocity = pipe.transformer(
            hidden_states=torch.cat([latents, source_latents], 1).to(pipe.transformer.dtype),
            timestep=t.expand(B).to(latents.dtype) / 1000, guidance=None, encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids, img_ids=torch.cat([latent_ids, source_ids], 1), return_dict=False)[0][:, : latents.size(1)]
        dtype, level = latents.dtype, noise_decoder if i == steps - 1 else noise
        if i == steps - 1 and level == 0:
            k = pipe.scheduler.index_for_timestep(t)
            latents = latents.float() + (pipe.scheduler.sigmas[k + 1] - pipe.scheduler.sigmas[k]) * velocity.float()
            lp = torch.zeros(latents.shape[:2] if per_token else latents.shape[:1], device=device)
        else:
            latents, lp, _, _ = sde_step(pipe.scheduler, velocity.float(), t.unsqueeze(0).repeat(B), latents, level, per_token=per_token)
        latents = latents.to(dtype)
        trajectory.append(latents)
        log_probs.append(lp)
    images = pipe.image_processor.postprocess(decode(pipe, latents, latent_ids), output_type="pt")
    batch = {"latents": torch.stack(trajectory[:-1], 1), "next_latents": torch.stack(trajectory[1:], 1), "log_probs": torch.stack(log_probs, 1),
             "timesteps": ts.repeat(B, 1), "latent_ids": latent_ids.contiguous(), "source_latents": source_latents,
             "source_ids": source_ids.contiguous(), "prompt_embeds": prompt_embeds, "text_ids": text_ids.contiguous()}
    return images, batch


def score_actions(transformer, pipe, batch, t: int, noise_level: float, per_token: bool = True):
    """Log-probability, mean and g_t of the stored action of step t under the current weights."""
    z = batch["latents"][:, t]
    velocity = transformer(
        hidden_states=torch.cat([z, batch["source_latents"]], 1), timestep=batch["timesteps"][:, t] / 1000, guidance=None,
        encoder_hidden_states=batch["prompt_embeds"], txt_ids=batch["text_ids"],
        img_ids=torch.cat([batch["latent_ids"], batch["source_ids"]], 1), return_dict=False)[0][:, : z.size(1)]
    _, log_prob, mean, g = sde_step(pipe.scheduler, velocity, batch["timesteps"][:, t], z, noise_level,
                                    next_latents=batch["next_latents"][:, t], per_token=per_token)
    return log_prob, mean, g
