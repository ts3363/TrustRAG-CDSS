"""Stage 2: Freeze TriC-MedNet backbone and train VoI + Tier-3 Re-Retrieval Bandit heads."""

from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.training.corruptor import (
    compute_delta_torch,
    corrupt_evidence_irrelevant,
)


def train_voi_and_bandit_stage2(
    model: TriCMedNet,
    train_loader: DataLoader,
    epochs: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    action_costs: tuple[float, float, float] = (0.03, 0.01, 0.02),
    device: torch.device = torch.device("cpu"),
    checkpoint_path: Optional[str | Path] = None,
) -> Dict[str, list]:
    """
    Freeze core TriC-MedNet weights and train:
      1) VoIHead self-supervised: mask an observed feature d -> target delta_u = u'(masked) - u'(full)
      2) ReRetrievalBandit: estimate reward = u'(before) - u'(after_action) - cost
    """
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.voi_head.parameters():
        p.requires_grad = True
    for p in model.re_retrieval_bandit.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW(
        list(model.voi_head.parameters()) + list(model.re_retrieval_bandit.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    history = {"voi_mse": [], "bandit_mse": []}
    cost_tensor = torch.tensor(action_costs, device=device, dtype=torch.float32)

    for _ in range(epochs):
        model.eval()
        model.voi_head.train()
        model.re_retrieval_bandit.train()

        ep_voi, ep_ban, cnt = 0.0, 0.0, 0
        for batch in train_loader:
            x = batch["x"].to(device)
            m = batch["m"].to(device)
            delta = batch["delta"].to(device)
            s = batch["s"].to(device)
            p_emb = batch["passage_tok_emb"].to(device)
            p_mask = batch["passage_tok_mask"].to(device)
            cred = batch["cred_feats"].to(device)
            ret_scores = batch["ret_scores"].to(device)
            B, T, D = x.shape

            with torch.no_grad():
                full_out = model(x, m, delta, s, p_emb, p_mask, cred, ret_scores)
                u_full = full_out["uncertainty"].squeeze(-1)

                # Sample up to 3 features per batch to construct self-supervised VoI targets
                feat_sample = torch.randperm(D, device=device)[:4]
                voi_targets = torch.zeros((B, D), device=device)
                voi_mask = torch.zeros((B, D), device=device)

                for d_idx in feat_sample:
                    was_obs = (m[:, :, d_idx].sum(dim=1) > 0).float()
                    m_masked = m.clone()
                    m_masked[:, :, d_idx] = 0.0
                    d_masked = compute_delta_torch(m_masked)
                    x_masked = x * m_masked
                    u_masked = model(x_masked, m_masked, d_masked, s, p_emb, p_mask, cred, ret_scores)[
                        "uncertainty"
                    ].squeeze(-1)
                    voi_targets[:, d_idx] = u_masked - u_full
                    voi_mask[:, d_idx] = was_obs

                # Simulate degraded retrieval state -> evaluate 3 Tier-3 recovery actions
                emb_deg, msk_deg, cred_deg, ret_deg = corrupt_evidence_irrelevant(p_emb, p_mask, cred, ret_scores)
                deg_out = model(x, m, delta, s, emb_deg, msk_deg, cred_deg, ret_deg)
                u_deg = deg_out["uncertainty"].squeeze(-1)

                # Action 0 (widen k): restores full clean evidence
                r0 = (u_deg - u_full) - cost_tensor[0]
                # Action 1 (rerank credibility): partially restores high-credibility subset
                cred_hi = cred.clone()
                cred_hi[:, :4, :] = torch.clamp(cred_hi[:, :4, :] + 0.05, max=1.0)
                u_a1 = model(x, m, delta, s, p_emb, p_mask, cred_hi, ret_scores)["uncertainty"].squeeze(-1)
                r1 = (u_deg - u_a1) - cost_tensor[1]
                # Action 2 (reformulate query): restores top-half passages
                emb_a2 = p_emb.clone()
                emb_a2[:, 4:] = emb_deg[:, 4:]
                u_a2 = model(x, m, delta, s, emb_a2, p_mask, cred, ret_scores)["uncertainty"].squeeze(-1)
                r2 = (u_deg - u_a2) - cost_tensor[2]
                bandit_targets = torch.stack([r0, r1, r2], dim=-1)  # [B, 3]

            opt.zero_grad(set_to_none=True)
            voi_pred = model.voi_head(
                full_out["z_T"].detach(),
                full_out["z_C"].detach(),
                (m.mean(dim=1)).detach(),
                torch.log1p(delta[:, -1, :].clamp(min=0.0)).detach(),
                u_full.detach(),
            )
            loss_voi = (((voi_pred - voi_targets) ** 2) * voi_mask).sum() / voi_mask.sum().clamp(min=1.0)

            top1_deg = deg_out["top1_ret"].detach()
            bandit_pred = model.re_retrieval_bandit(
                deg_out["attribution_shares"].detach(),
                deg_out["kappa"].detach(),
                top1_deg,
                u_deg.detach(),
            )
            loss_bandit = F.mse_loss(bandit_pred, bandit_targets)

            loss = loss_voi + loss_bandit
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.voi_head.parameters()) + list(model.re_retrieval_bandit.parameters()),
                grad_clip,
            )
            opt.step()

            ep_voi += float(loss_voi.item()) * B
            ep_ban += float(loss_bandit.item()) * B
            cnt += B

        history["voi_mse"].append(ep_voi / max(1, cnt))
        history["bandit_mse"].append(ep_ban / max(1, cnt))

    # Restore requires_grad on full model
    for p in model.parameters():
        p.requires_grad = True

    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)

    return history
