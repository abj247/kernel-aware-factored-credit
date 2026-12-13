"""The credit rules do what the equations of the paper say."""
import numpy as np
import pytest
import torch

from kafe import KERNELS
from kafe.credit import RULES, TokenCredit, cell_terms, kernel_support, per_token_loss, rms, warmup

KERNEL = str(KERNELS / "flux2_klein_fp32.npz")
G, K = 8, 1024


@pytest.fixture
def batch():
    """Two groups of eight candidates with a box mask over cells 8 to 15 in both directions."""
    torch.manual_seed(0)
    cover = torch.zeros(2 * G, 32, 32)
    cover[:, 8:16, 8:16] = 1
    cover = cover.flatten(1)
    w = 1 - cover
    return dict(A_edit=torch.randn(2 * G), L=torch.rand(2 * G, K) * w, w=w, groups=[np.arange(G), np.arange(G, 2 * G)], cover=cover)


def token(y, x):
    return 32 * y + x


def test_paper_kernel_support_sizes():
    kernel = np.load(KERNEL)["kernel"]
    inner = token(16, 16)                                        # a token whose window lies inside the image
    assert kernel.shape == (21, 21)
    assert int(kernel_support(kernel, 0.8)[0][inner].sum()) == 55
    assert int(kernel_support(kernel, 0.5)[0][inner].sum()) == 5
    assert int(kernel_support(np.load(KERNELS / "flux1_kontext_fp32.npz")["kernel"], 0.8)[0][inner].sum()) == 19


def test_cell_terms_add_up_to_the_background_advantage(batch):
    c = cell_terms(batch["L"], batch["w"], batch["groups"]).sum(1)
    total = (batch["w"] / batch["w"].sum(1, keepdim=True) * batch["L"]).sum(1)
    for idx in batch["groups"]:
        z = -(total[idx] - total[idx].mean()) / (total[idx].std() + 1e-4)
        assert torch.allclose(c[idx], z, atol=1e-5)


def test_kafe_is_the_control_minus_the_dropped_terms(batch):
    """Eq. 10: A = A_control - (1 - E_k) A_edit - sum of the terms outside the support."""
    credit = TokenCredit("kernel", KERNEL)
    a, full = credit.spatial(**batch), TokenCredit("all_cells").spatial(**batch)
    c = cell_terms(batch["L"], batch["w"], batch["groups"])
    gate = ((batch["cover"] > 0.5).float() @ credit.share.T >= 0.05).float()
    dropped = (1 - gate) * batch["A_edit"][:, None] + c @ (~credit.keep).float().T
    assert torch.allclose(a, full - dropped, atol=1e-5)
    assert gate[0, token(12, 12)] == 1 and gate[0, token(28, 28)] == 0


def test_distant_damage_does_not_reach_a_token(batch):
    far, near = token(30, 30), token(2, 2)
    changed = dict(batch, L=batch["L"].clone())
    changed["L"][:, far] += torch.rand(2 * G)
    c0, c1 = (cell_terms(b["L"], b["w"], b["groups"]) for b in (batch, changed))
    scale = (c1[:, near] / c0[:, near])[:, None]                # the shared denominator is the only thing that changes
    keep = TokenCredit("kernel", KERNEL).keep.float()
    assert torch.allclose((c1 @ keep.T)[:, [near]], (c0 @ keep.T)[:, [near]] * scale, atol=1e-5)
    assert not torch.allclose(c1.sum(1), c0.sum(1) * scale[:, 0], atol=1e-3)


def test_wrong_kernel_is_the_same_support_half_an_image_away():
    k = np.load(KERNEL)["kernel"]
    right, wrong = kernel_support(k, 0.8)[0], kernel_support(k, 0.8, shifted=True)[0]
    assert torch.equal(wrong[token(0, 0)], right[token(16, 16)]) and torch.equal(wrong[token(20, 5)], right[token(4, 21)])
    assert torch.equal(wrong.sum(1).sort()[0], right.sum(1).sort()[0])


def test_step_share_mixes_global_and_spatial_credit(batch):
    A_glob, credit = torch.randn(2 * G), TokenCredit("kernel", KERNEL)
    a = credit.advantages(A_glob, step_share=[0, 0, 0, 0.25], **batch)
    assert a.shape == (2 * G, 4, K)
    assert torch.allclose(a[:, 0], A_glob[:, None].expand(-1, K))
    assert torch.allclose(a[:, 3], 0.75 * A_glob[:, None] + 0.25 * credit.spatial(**batch))
    assert warmup(0, 100) == 0 and abs(warmup(50, 100) - 0.5) < 1e-9 and warmup(250, 100) == 1


@pytest.mark.parametrize("rule", RULES)
def test_every_rule_runs(rule, batch):
    assert torch.isfinite(TokenCredit(rule, KERNEL).spatial(**batch)).all()


def test_kafe_advantages_are_smaller_than_the_controls(batch):
    assert rms(TokenCredit("kernel", KERNEL).spatial(**batch)) < rms(TokenCredit("all_cells").spatial(**batch))


def test_loss_gradient_at_ratio_one_is_minus_the_advantage():
    adv, logratio = torch.randn(4, K), torch.zeros(4, K, requires_grad=True)
    (per_token_loss(logratio, adv, 10.0) * adv.numel()).backward()
    assert torch.allclose(logratio.grad, -adv)
