"""Unit tests for subjective-logic EvidentialHead, discounting, Dempster fusion, and conflict inflation."""

import torch

from tricmednet.models.evidential import EvidentialHead, dempster, discount
from tricmednet.models.fusion import ConflictAwareFusion


def test_evidential_head_belief_plus_uncertainty_is_one():
    head = EvidentialHead(in_dim=128, num_classes=2)
    z = torch.randn(16, 128)
    b, u, alpha = head(z)
    assert b.shape == (16, 2)
    assert u.shape == (16, 1)
    assert alpha.shape == (16, 2)
    assert torch.all(alpha >= 1.0)
    assert torch.allclose(b.sum(dim=-1, keepdim=True) + u, torch.ones(16, 1), atol=1e-5)


def test_discount_and_dempster_invariants_and_conflict_behavior():
    # Agreeing opinions vs strongly conflicting opinions
    b_agree_1 = torch.tensor([[0.85, 0.05]])
    u_agree_1 = torch.tensor([[0.10]])
    b_agree_2 = torch.tensor([[0.80, 0.10]])
    u_agree_2 = torch.tensor([[0.10]])
    b_a, u_a, C_a = dempster(b_agree_1, u_agree_1, b_agree_2, u_agree_2)

    b_conf_1 = torch.tensor([[0.90, 0.02]])
    u_conf_1 = torch.tensor([[0.08]])
    b_conf_2 = torch.tensor([[0.02, 0.90]])
    u_conf_2 = torch.tensor([[0.08]])
    b_c, u_c, C_c = dempster(b_conf_1, u_conf_1, b_conf_2, u_conf_2)

    assert C_c.item() > C_a.item()
    assert torch.allclose(b_a.sum() + u_a.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(b_c.sum() + u_c.sum(), torch.tensor(1.0), atol=1e-5)

    b_disc, u_disc = discount(b_agree_1, torch.tensor([[0.5]]))
    assert torch.allclose(b_disc.sum() + u_disc.sum(), torch.tensor(1.0), atol=1e-5)
    assert u_disc.item() > u_agree_1.item()


def test_conflict_aware_fusion_gradients_and_normalization():
    fusion = ConflictAwareFusion(num_classes=2)
    b_T = torch.tensor([[0.7, 0.1], [0.2, 0.6]], requires_grad=True)
    u_T = 1.0 - b_T.sum(dim=-1, keepdim=True)
    b_E = torch.tensor([[0.6, 0.2], [0.7, 0.1]], requires_grad=True)
    u_E = 1.0 - b_E.sum(dim=-1, keepdim=True)
    b_C = torch.tensor([[0.5, 0.1], [0.3, 0.4]], requires_grad=True)
    u_C = 1.0 - b_C.sum(dim=-1, keepdim=True)
    rho = torch.tensor([[0.9, 0.8, 0.7], [0.6, 0.5, 0.9]], requires_grad=True)
    kappa = torch.tensor([0.1, 0.8], requires_grad=True)

    out = fusion(b_T, u_T, b_E, u_E, b_C, u_C, rho, kappa)
    assert torch.allclose(out["belief"].sum(dim=-1, keepdim=True) + out["uncertainty"], torch.ones(2, 1), atol=1e-5)
    assert torch.allclose(out["probs"].sum(dim=-1), torch.ones(2), atol=1e-5)

    loss = out["probs"][:, 1].sum() + out["uncertainty"].sum()
    loss.backward()
    assert rho.grad is not None and torch.isfinite(rho.grad).all()
    assert kappa.grad is not None and torch.isfinite(kappa.grad).all()
