"""Arms, box credit, the SDE step and resuming."""
import math
from types import SimpleNamespace

import pytest
import torch

from kafe import resume
from kafe.box_credit import box_credit_loss
from kafe.config import ARMS, Config, make_config, to_dict
from kafe.sampler import sde_step


def test_arms_differ_only_in_the_listed_fields():
    ref = to_dict(Config())
    for arm, (_, changes) in ARMS.items():
        cfg = to_dict(make_config(arm))
        assert {k for k in cfg if cfg[k] != ref[k]} == {k for k in changes if changes[k] != ref[k]}
        assert set(changes) <= {"credit", "credit_steps", "kernel_mass", "step_weight", "match_rms_to"}


def test_paper_settings_and_overrides():
    cfg = make_config("kafe", seed=6, overrides=["lr=3e-5", "step_weight=1,1,1,1", "max_updates=10"])
    assert (cfg.seed, cfg.lr, cfg.step_weight, cfg.max_updates) == (47, 3e-5, (1, 1, 1, 1), 10)
    cfg = make_config("kafe")
    assert (cfg.seed, cfg.kl, cfg.lam, cfg.tol, cfg.noise, cfg.noise_decoder, cfg.step_weight) == (42, 0.004, 0.1, 1.5, 0.5, 0.2, (1, 1, 1, 0.1))
    with pytest.raises(ValueError):
        make_config("kafe", overrides=["learning_rate=1"])


def test_box_credit_without_regional_share_is_global_credit():
    """With a zero regional share every region carries the global advantage, so equal log-ratios give the global loss."""
    cover = torch.zeros(2, 64)
    cover[:, :16] = 1
    A = torch.tensor([1.0, -2.0])
    logratio = torch.full((2, 64), 1e-3)
    loss = box_credit_loss(logratio, cover, torch.randn(2, 2), A, 0.0, 0.2, 5.0)
    assert math.isclose(loss.item(), -(A * math.exp(1e-3)).mean().item(), rel_tol=1e-5)


def test_sde_step_scores_its_own_action():
    sigmas = torch.tensor([1.0, 0.9, 0.7, 0.4, 0.0])
    scheduler = SimpleNamespace(sigmas=sigmas, index_for_timestep=lambda t: int((sigmas == t).nonzero()[0]))
    z, v, t = torch.randn(2, 16, 8), torch.randn(2, 16, 8), torch.full((2,), 0.4)
    torch.manual_seed(0)
    nxt, lp, mean, g = sde_step(scheduler, v, t, z, 0.2)
    _, again, mean2, _ = sde_step(scheduler, v, t, z, 0.2, next_latents=nxt)
    assert lp.shape == (2, 16) and torch.allclose(lp, again) and torch.allclose(mean, mean2)
    std = g * math.sqrt(0.4)
    assert torch.allclose(std.flatten(), torch.full((2,), 0.2 * math.sqrt(0.4 / 0.6) * math.sqrt(0.4)))
    expected = torch.distributions.Normal(mean, std).log_prob(nxt).mean(-1)
    assert torch.allclose(lp, expected, atol=1e-5)


def test_resume_round_trip(tmp_path):
    from peft import LoraConfig, get_peft_model

    def build():
        torch.manual_seed(0)
        model = get_peft_model(torch.nn.Sequential(torch.nn.Linear(4, 4)), LoraConfig(r=2, target_modules=["0"]))
        return model, torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1)

    model, opt = build()
    for _ in range(2):
        model(torch.ones(1, 4)).sum().backward()
        opt.step()
    for epoch in (4, 8, 12):
        resume.save_state(str(tmp_path), model, opt, epoch, 2 * epoch, {"last_eval": 10})
    draw = torch.rand(3)
    other, other_opt = build()
    state = resume.load_latest(str(tmp_path), other, other_opt)
    assert (state["epoch"], state["global_step"], state["last_eval"]) == (12, 24, 10)
    assert len(resume.state_dirs(str(tmp_path))) == 2                     # only the newest two states are kept
    assert torch.equal(torch.rand(3), draw)                               # the random state continues
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), other.state_dict().values()))
