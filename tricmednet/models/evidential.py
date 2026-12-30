"""Subjective-logic evidential head, reliability discounting, and Dempster fusion."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialHead(nn.Module):
    """Maps latent representation z [B, d] to Dirichlet opinion (b, u, alpha)."""

    def __init__(self, in_dim: int, num_classes: int = 2):
        super().__init__()
        self.num_classes = num_classes
        self.proj = nn.Linear(in_dim, num_classes)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        evidence = F.softplus(self.proj(z))          # [B, K]
        alpha = evidence + 1.0                        # [B, K]
        strength = alpha.sum(dim=-1, keepdim=True)    # [B, 1]
        belief = evidence / strength                  # [B, K]
        uncertainty = self.num_classes / strength     # [B, 1]
        return belief, uncertainty, alpha


def discount(belief: torch.Tensor, rho: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Reliability discounting (Shafer):
      b2 = rho * b
      u2 = 1 - b2.sum(-1, keepdim=True)
    Ensures b2.sum(-1, keepdim=True) + u2 == 1.0.
    """
    rho_clamped = rho.clamp(0.0, 1.0)
    b2 = rho_clamped * belief
    u2 = (1.0 - b2.sum(dim=-1, keepdim=True)).clamp(min=0.0, max=1.0)
    return b2, u2


def dempster(
    b1: torch.Tensor,
    u1: torch.Tensor,
    b2: torch.Tensor,
    u2: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Dempster's rule of combination for two subjective-logic opinions (b1, u1) and (b2, u2).
    Returns: (fused_belief [B, K], fused_uncertainty [B, 1], conflict [B, 1]).
    """
    prod = b1.unsqueeze(2) * b2.unsqueeze(1)  # [B, K, K]
    C = prod.sum(dim=(1, 2)) - prod.diagonal(dim1=1, dim2=2).sum(dim=-1)  # [B]
    C = C.clamp(min=0.0, max=1.0 - 1e-4)

    denom = (1.0 - C.unsqueeze(-1) + eps)
    b = (b1 * b2 + b1 * u2 + b2 * u1) / denom
    # Normalize slight numerical overflow while preserving b.sum + u == 1
    b_sum = b.sum(dim=-1, keepdim=True)
    u = (u1 * u2) / denom
    total = b_sum + u + eps
    b = b / total
    u = (1.0 - b.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    return b, u, C.unsqueeze(-1)
