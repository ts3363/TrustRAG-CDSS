"""Missingness-aware Completeness branch learning ordering & staleness patterns."""

from typing import Dict
import torch
import torch.nn as nn

from tricmednet.models.evidential import EvidentialHead


class CompletenessBranch(nn.Module):
    """
    Input summary derived from masks m [B, T, D], staleness delta [B, T, D], and static s [B, S]:
      - per-feature observed rate [B, D]
      - per-feature mean log-staleness [B, D]
      - per-feature final time since last observation [B, D]
      - static patient variables s [B, S]
    Outputs z_C [B, d] and evidential opinion (b_C, u_C, alpha_C).
    """

    def __init__(self, n_features: int = 40, n_static: int = 4, d: int = 128, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        in_dim = n_features * 3 + n_static
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.evidential_head = EvidentialHead(d, num_classes=num_classes)

    def forward(
        self,
        m: torch.Tensor,
        delta: torch.Tensor,
        s: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        obs_rate = m.mean(dim=1)                                    # [B, D]
        delta_log = torch.log1p(delta.clamp(min=0.0))
        mean_staleness = delta_log.mean(dim=1)                      # [B, D]
        last_delta = delta_log[:, -1, :]                            # [B, D]

        feats = torch.cat([obs_rate, mean_staleness, last_delta, s], dim=-1)
        z_C = self.mlp(feats)
        b_C, u_C, alpha_C = self.evidential_head(z_C)

        missing_rate = 1.0 - obs_rate.mean(dim=-1, keepdim=True)    # [B, 1]
        global_staleness = mean_staleness.mean(dim=-1, keepdim=True)

        return {
            "z_C": z_C,
            "b_C": b_C,
            "u_C": u_C,
            "alpha_C": alpha_C,
            "obs_rate": obs_rate,
            "last_delta": last_delta,
            "missing_rate": missing_rate,
            "mean_staleness": global_staleness,
        }
