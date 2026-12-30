"""Branch reliability estimator predicting rho in [0, 1]^3."""

import torch
import torch.nn as nn


class ReliabilityEstimator(nn.Module):
    """
    Reads [missing_rate, mean_staleness, kappa, top1_ret, ret_entropy, u_T, u_E, u_C] ([B, 8])
    and predicts per-branch reliability discounts rho = [rho_T, rho_E, rho_C] in [0, 1]^3.
    """

    def __init__(self, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        # Bias slightly positive so early training starts with high branch trust
        nn.init.constant_(self.net[-1].bias, 1.0)

    def forward(
        self,
        missing_rate: torch.Tensor,
        mean_staleness: torch.Tensor,
        kappa: torch.Tensor,
        top1_ret: torch.Tensor,
        ret_entropy: torch.Tensor,
        u_T: torch.Tensor,
        u_E: torch.Tensor,
        u_C: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [
                missing_rate.view(-1, 1),
                mean_staleness.view(-1, 1),
                kappa.view(-1, 1),
                top1_ret.view(-1, 1),
                ret_entropy.view(-1, 1),
                u_T.view(-1, 1),
                u_E.view(-1, 1),
                u_C.view(-1, 1),
            ],
            dim=-1,
        )
        return torch.sigmoid(self.net(x))  # [B, 3]
