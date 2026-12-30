"""Conflict-aware evidential fusion with reliability discounting and conflict inflation."""

from typing import Dict
import torch
import torch.nn as nn

from tricmednet.models.evidential import dempster, discount


class ConflictAwareFusion(nn.Module):
    """
    Sequentially fuses discounted opinions from Temporal (T), Evidence (E), and Completeness (C)
    branches via Dempster's rule, followed by learned conflict inflation:
      gamma = sigmoid(MLP([C_max, kappa]))
      b' = (1 - gamma) * b
      u' = 1 - b'.sum(-1, keepdim=True)
      p  = b' + u' / K
    """

    def __init__(self, num_classes: int = 2, hidden_dim: int = 32):
        super().__init__()
        self.num_classes = num_classes
        self.conflict_net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Start with mild conflict inflation bias
        nn.init.constant_(self.conflict_net[-1].bias, -2.0)

    def forward(
        self,
        b_T: torch.Tensor,
        u_T: torch.Tensor,
        b_E: torch.Tensor,
        u_E: torch.Tensor,
        b_C: torch.Tensor,
        u_C: torch.Tensor,
        rho: torch.Tensor,
        kappa: torch.Tensor,
        use_reliability_discount: bool = True,
        use_conflict_inflation: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if use_reliability_discount:
            b_Td, u_Td = discount(b_T, rho[:, 0:1])
            b_Ed, u_Ed = discount(b_E, rho[:, 1:2])
            b_Cd, u_Cd = discount(b_C, rho[:, 2:3])
        else:
            b_Td, u_Td = b_T, u_T
            b_Ed, u_Ed = b_E, u_E
            b_Cd, u_Cd = b_C, u_C

        b_12, u_12, C_12 = dempster(b_Td, u_Td, b_Ed, u_Ed)
        b_fused, u_fused, C_23 = dempster(b_12, u_12, b_Cd, u_Cd)

        C_max = torch.maximum(C_12, C_23)  # [B, 1]
        if use_conflict_inflation:
            gamma = torch.sigmoid(self.conflict_net(torch.cat([C_max, kappa.view(-1, 1)], dim=-1)))
            b_final = (1.0 - gamma) * b_fused
        else:
            gamma = torch.zeros_like(C_max)
            b_final = b_fused

        u_final = (1.0 - b_final.sum(dim=-1, keepdim=True)).clamp(min=0.0, max=1.0)
        probs = b_final + u_final / float(self.num_classes)

        # Derive effective Dirichlet concentration alpha_fused from (b_final, u_final)
        S_eff = float(self.num_classes) / u_final.clamp(min=1e-4)
        alpha_final = b_final * S_eff + 1.0

        return {
            "belief": b_final,
            "uncertainty": u_final,
            "probs": probs,
            "alpha": alpha_final,
            "C_12": C_12,
            "C_23": C_23,
            "C_max": C_max,
            "gamma": gamma,
        }
