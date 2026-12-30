"""Doubt-driven policy: Value-of-Information (VoI) head, Tier-3 Re-retrieval Bandit, and abstention."""

from typing import Dict, List, Optional
import torch
import torch.nn as nn

from tricmednet.data.harmonize import FEATURE_NAMES


RE_RETRIEVAL_ACTIONS = ["widen_k_16", "rerank_credibility", "reformulate_query"]


class VoIHead(nn.Module):
    """
    Predicts expected uncertainty reduction delta_u_pred [B, D] from observing each feature d.
    Trained self-supervised on observed stays where masking feature d creates target u'(masked) - u'(full).
    """

    def __init__(self, d: int = 128, n_features: int = 40, hidden_dim: int = 128):
        super().__init__()
        in_dim = d * 2 + n_features * 2 + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_features),
        )

    def forward(
        self,
        z_T: torch.Tensor,
        z_C: torch.Tensor,
        obs_rate: torch.Tensor,
        last_delta: torch.Tensor,
        u_final: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([z_T, z_C, obs_rate, last_delta, u_final.view(-1, 1)], dim=-1)
        return self.net(x)  # [B, D]

    def rank_missing_features(
        self,
        voi_scores: torch.Tensor,
        m: torch.Tensor,
        top_n: int = 3,
    ) -> List[List[Dict[str, float | str]]]:
        """Rank currently missing features (at final hour or never observed) by predicted uncertainty gain."""
        # Consider features unobserved in recent 6 hours or never observed
        recent_obs = (m[:, -6:, :].sum(dim=1) > 0).float()  # [B, D]
        missing_mask = 1.0 - recent_obs
        masked_scores = voi_scores * missing_mask - 1e6 * (1.0 - missing_mask)
        B = voi_scores.shape[0]
        recommendations: List[List[Dict[str, float | str]]] = []
        for i in range(B):
            row = masked_scores[i]
            valid_indices = torch.where(missing_mask[i] > 0.5)[0]
            if len(valid_indices) == 0:
                recommendations.append([])
                continue
            vals, idx = torch.topk(row, k=min(top_n, len(valid_indices)))
            recommendations.append([
                {"feature": FEATURE_NAMES[int(j)], "predicted_delta_u": float(v)}
                for v, j in zip(vals.detach().cpu(), idx.detach().cpu())
            ])
        return recommendations


class ReRetrievalBandit(nn.Module):
    """
    Contextual bandit over Tier-3 re-retrieval actions:
      0: widen_k_16, 1: rerank_credibility, 2: reformulate_query
    Predicts expected reward = delta_u' - action_cost for each action.
    """

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        # Context: [attribution_shares (5), kappa (1), top1_ret (1), u_final (1)] -> dim 8
        self.net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(RE_RETRIEVAL_ACTIONS)),
        )

    def forward(
        self,
        attribution_shares: torch.Tensor,
        kappa: torch.Tensor,
        top1_ret: torch.Tensor,
        u_final: torch.Tensor,
    ) -> torch.Tensor:
        ctx = torch.cat(
            [
                attribution_shares,
                kappa.view(-1, 1),
                top1_ret.view(-1, 1),
                u_final.view(-1, 1),
            ],
            dim=-1,
        )
        return self.net(ctx)  # [B, 3]


def decide_clinical_actions(
    u_final: torch.Tensor,
    attribution_shares: torch.Tensor,
    voi_scores: torch.Tensor,
    bandit_q: torch.Tensor,
    m: torch.Tensor,
    abstention_thresholds: Optional[torch.Tensor] = None,
    default_abstain_u: float = 0.45,
) -> List[Dict[str, object]]:
    """
    Derive concrete structured decision policy per stay:
      - abstain if u' exceeds Mondrian conformal threshold
      - re_retrieve if retrieval or conflict share dominates
      - order_test if missing or stale share dominates
      - predict otherwise
    """
    B = u_final.shape[0]
    actions: List[Dict[str, object]] = []
    recent_obs = (m[:, -6:, :].sum(dim=1) > 0).float()
    missing_mask = 1.0 - recent_obs

    for i in range(B):
        u_val = float(u_final[i].item())
        thr = float(abstention_thresholds[i].item()) if abstention_thresholds is not None else default_abstain_u
        shares = attribution_shares[i].detach().cpu().tolist()
        # [missing, stale, conflict, retrieval, inherent]
        miss_stale_share = shares[0] + shares[1]
        ret_conf_share = shares[2] + shares[3]

        # Top missing feature by VoI
        valid_idx = torch.where(missing_mask[i] > 0.5)[0]
        top_test = None
        if len(valid_idx) > 0:
            sub_scores = voi_scores[i, valid_idx]
            best_pos = int(torch.argmax(sub_scores).item())
            top_test = FEATURE_NAMES[int(valid_idx[best_pos].item())]

        best_ret_action = RE_RETRIEVAL_ACTIONS[int(torch.argmax(bandit_q[i]).item())]

        if u_val > thr:
            action_type = "abstain"
            detail = f"Uncertainty {u_val:.3f} > threshold {thr:.3f}; defer to clinician"
            if top_test and miss_stale_share >= ret_conf_share:
                detail += f" (recommended test: {top_test})"
        elif ret_conf_share > 0.45 and u_val > 0.25:
            action_type = "re_retrieve"
            detail = best_ret_action
        elif miss_stale_share > 0.45 and u_val > 0.25 and top_test is not None:
            action_type = "order_test"
            detail = top_test
        else:
            action_type = "predict"
            detail = "confident_evidence_grounded"

        actions.append({
            "action": action_type,
            "detail": detail,
            "top_voi_test": top_test,
            "re_retrieval_strategy": best_ret_action,
            "uncertainty": u_val,
            "threshold": thr,
        })
    return actions
