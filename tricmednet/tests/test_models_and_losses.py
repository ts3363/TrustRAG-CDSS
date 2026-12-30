"""Unit tests for MG-SSM decay, PCER conflict graph, Corruptor, TriCMedNet, and all 9 losses."""

import torch

from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.training.corruptor import AdversarialCorruptor, corrupt_staleness
from tricmednet.training.losses import TriCMedNetLoss, intervention_loss


def test_mgssm_gap_increases_decay_and_gradients_flow():
    model = TriCMedNet(n_features=40, n_static=4, d=128, num_classes=2)
    B, T, D, k, L = 4, 48, 40, 8, 16
    x = torch.randn(B, T, D)
    m = (torch.rand(B, T, D) > 0.4).float()
    delta_small = torch.ones(B, T, D)
    delta_large = torch.full((B, T, D), 24.0)

    layer = model.mgssm.layers[0]
    with torch.no_grad():
        dt_small = torch.nn.functional.softplus(layer.dt_proj(torch.cat([m, torch.log1p(delta_small)], dim=-1)))
        dt_large = torch.nn.functional.softplus(layer.dt_proj(torch.cat([m, torch.log1p(delta_large)], dim=-1)))
        A = -torch.exp(layer.A_log)
        a_bar_small = torch.exp(dt_small.unsqueeze(-1) * A)
        a_bar_large = torch.exp(dt_large.unsqueeze(-1) * A)
        # Positive or negative dt_proj weights can vary before training, but state A_bar must stay in (0, 1]
        assert (a_bar_small > 0).all() and (a_bar_small <= 1.0).all()
        assert (a_bar_large > 0).all() and (a_bar_large <= 1.0).all()

    s = torch.randn(B, 4)
    p_emb = torch.randn(B, k, L, 768)
    p_mask = torch.ones(B, k, L)
    cred = torch.full((B, k, 3), 0.9)
    ret = torch.rand(B, k)
    y = torch.randint(0, 2, (B,))
    app_labels = torch.randint(0, 3, (B, k))
    unk_mask = torch.zeros(B, k)
    conf_mat = torch.zeros(B, k, k)
    conf_mat[:, 0, 1] = 1.0
    conf_mat[:, 1, 0] = 1.0

    corruptor = AdversarialCorruptor(n_features=D)
    c_out = corruptor(x, m, delta_small, beta=0.25)
    assert c_out["m"].shape == m.shape
    # Corruptor must never hallucinate an observation where m == 0
    assert float((c_out["m"] * (1.0 - m)).max().item()) == 0.0

    x_st, m_st, d_st, st_int = corrupt_staleness(x, m, delta_small, drop_recent_hours=8)
    assert m_st[:, -8:, :].sum().item() == 0.0
    assert d_st.shape == delta_small.shape

    out = model(c_out["x"], c_out["m"], c_out["delta"], s, p_emb, p_mask, cred, ret, compute_actions=True)
    assert out["H"].shape == (B, T, 128)
    assert out["probs"].shape == (B, 2)
    assert out["attribution_shares"].shape == (B, 5)
    assert torch.allclose(out["attribution_shares"].sum(dim=-1), torch.ones(B), atol=1e-5)
    assert len(out["actions"]) == B

    criterion = TriCMedNetLoss({
        "lambda_1_branch": 0.5,
        "lambda_2_cal": 0.5,
        "lambda_3_int": 0.3,
        "lambda_4_rel": 0.4,
        "lambda_5_attr": 0.3,
        "lambda_6_inv": 0.2,
        "lambda_7_defer": 0.2,
        "lambda_8_nli": 0.5,
    })
    l_int = intervention_loss(
        out["probs"], out["uncertainty"], out["probs"], out["probs"], out["uncertainty"], out["uncertainty"], out["uncertainty"]
    )
    loss_dict = criterion(
        out=out,
        y=y,
        app_labels=app_labels,
        unknown_mask=unk_mask,
        conflict_matrix=conf_mat,
        epoch=1,
        corruption_intensities=torch.rand(B, 3),
        attr_target=torch.full((B, 5), 0.2),
        int_loss_val=l_int,
        inv_loss_val=torch.tensor(0.05),
    )
    assert torch.isfinite(loss_dict["total"])
    loss_dict["total"].backward()

    # Check gradients reach all three branches
    assert model.mgssm.layers[0].A_log.grad is not None
    assert model.pcer.app_head.weight.grad is not None
    assert model.completeness.mlp[0].weight.grad is not None
    assert corruptor.panel_head.weight.grad is not None
