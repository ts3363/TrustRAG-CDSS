"""Doubt attribution head decomposing total epistemic uncertainty across 5 causal sources."""

from typing import Dict
import torch
import torch.nn as nn


ATTRIBUTION_COMPONENTS = ["missing", "stale", "conflict", "retrieval", "inherent"]


class DoubtAttributionHead(nn.Module):
    """
    Predicts a 5-way softmax attribution distribution over:
      [missing, stale, conflict, retrieval, inherent]
    from [rho (3), kappa (1), missing_rate (1), staleness (1), u_T (1), u_E (1), u_C (1), top1_ret (1)].
    Reports share_c * u'.
    """

    def __init__(self, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(ATTRIBUTION_COMPONENTS)),
        )

    def forward(
        self,
        rho: torch.Tensor,
        kappa: torch.Tensor,
        missing_rate: torch.Tensor,
        mean_staleness: torch.Tensor,
        u_T: torch.Tensor,
        u_E: torch.Tensor,
        u_C: torch.Tensor,
        top1_ret: torch.Tensor,
        u_final: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x = torch.cat(
            [
                rho,
                kappa.view(-1, 1),
                missing_rate.view(-1, 1),
                mean_staleness.view(-1, 1),
                u_T.view(-1, 1),
                u_E.view(-1, 1),
                u_C.view(-1, 1),
                top1_ret.view(-1, 1),
            ],
            dim=-1,
        )
        logits = self.net(x)
        shares = torch.softmax(logits, dim=-1)             # [B, 5]
        doubt_breakdown = shares * u_final                 # [B, 5]
        return {
            "attribution_logits": logits,
            "attribution_shares": shares,
            "doubt_breakdown": doubt_breakdown,
        }
