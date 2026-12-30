"""Missingness-Gated State Space Model (MG-SSM) for irregular clinical time series."""

import math
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from tricmednet.models.evidential import EvidentialHead


class MGSSMLayer(nn.Module):
    """
    Single continuous-time missingness-gated diagonal SSM layer over T=48 hourly steps:
      u_t   = in_proj(cat[x_t * m_t, m_t, log1p(delta_t)])          [B, d]
      dt    = softplus(dt_proj(cat[m_t, log1p(delta_t)]))             [B, d]
      A     = -exp(A_log)                                             [d, N]
      A_bar = exp(dt.unsqueeze(-1) * A)                               [B, d, N]
      B_t   = B_proj(u_t) * sigmoid(write_gate(m_t)) * obs_any        [B, N]
      h     = A_bar * h + dt.unsqueeze(-1) * B_t.unsqueeze(1) * u_t.unsqueeze(-1)
      y_t   = (h * C_proj(u_t).unsqueeze(1)).sum(-1) + D_skip * u_t
    """

    def __init__(self, d_in: int, d: int = 128, n_features: int = 40, state_dim: int = 16):
        super().__init__()
        self.d = d
        self.n_features = n_features
        self.state_dim = state_dim

        self.in_proj = nn.Linear(d_in, d)
        self.dt_proj = nn.Linear(n_features * 2, d)
        # Initialize dt bias slightly negative so step sizes start well-scaled
        nn.init.constant_(self.dt_proj.bias, -1.0)

        # Diagonal state decay matrix A = -exp(A_log)
        a_init = torch.log(torch.linspace(0.5, 4.0, state_dim)).unsqueeze(0).repeat(d, 1)
        self.A_log = nn.Parameter(a_init)

        self.B_proj = nn.Linear(d, state_dim)
        self.C_proj = nn.Linear(d, state_dim)
        self.write_gate = nn.Linear(n_features, 1)
        self.D_skip = nn.Parameter(torch.ones(d))
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        seq_in: torch.Tensor,
        m: torch.Tensor,
        delta_log: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
          seq_in:    [B, T, d_in]
          m:         [B, T, D]
          delta_log: [B, T, D] (log1p(delta))
          residual:  optional [B, T, d]
        Returns:
          out: [B, T, d]
        """
        B, T, _ = seq_in.shape
        u = self.in_proj(seq_in)                                     # [B, T, d]
        dt_in = torch.cat([m, delta_log], dim=-1)                    # [B, T, 2D]
        dt = F.softplus(self.dt_proj(dt_in)).clamp(max=5.0)          # [B, T, d]

        A = -torch.exp(self.A_log.clamp(-6.0, 2.5))                  # [d, N]
        A_bar_all = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # [B, T, d, N]

        B_all = self.B_proj(u)                                       # [B, T, N]
        C_all = self.C_proj(u)                                       # [B, T, N]
        obs_any = (m.sum(dim=-1, keepdim=True) > 0).float()          # [B, T, 1]
        gates = torch.sigmoid(self.write_gate(m)) * obs_any          # [B, T, 1]
        B_gated = B_all * gates                                      # [B, T, N]

        h = torch.zeros((B, self.d, self.state_dim), device=u.device, dtype=u.dtype)
        ys = []
        for t in range(T):
            u_t = u[:, t, :]                                         # [B, d]
            dt_t = dt[:, t, :]                                       # [B, d]
            A_bar_t = A_bar_all[:, t, :, :]                          # [B, d, N]
            B_t = B_gated[:, t, :]                                   # [B, N]
            C_t = C_all[:, t, :]                                     # [B, N]

            h = A_bar_t * h + dt_t.unsqueeze(-1) * B_t.unsqueeze(1) * u_t.unsqueeze(-1)
            y_t = (h * C_t.unsqueeze(1)).sum(dim=-1) + self.D_skip * u_t
            ys.append(y_t)

        out = torch.stack(ys, dim=1)                                 # [B, T, d]
        if residual is not None:
            out = out + residual
        return self.norm(out)


class MGSSM(nn.Module):
    """
    Stacked Missingness-Gated State Space Model (temporal branch).
    Produces H [B, T, d], pooled state z_T [B, d], evidential opinion (b_T, u_T, alpha_T),
    and masked reconstruction predictions x_hat [B, T, D] for Stage 0a pretraining.
    """

    def __init__(
        self,
        n_features: int = 40,
        d: int = 128,
        state_dim: int = 16,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.d = d
        self.dropout = nn.Dropout(dropout)

        layers = []
        for layer_idx in range(num_layers):
            d_in = n_features * 3 if layer_idx == 0 else d
            layers.append(MGSSMLayer(d_in=d_in, d=d, n_features=n_features, state_dim=state_dim))
        self.layers = nn.ModuleList(layers)

        # Temporal pooling combines last state and attention-pooled trajectory
        self.attn_pool = nn.Linear(d, 1)
        self.state_proj = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.evidential_head = EvidentialHead(d, num_classes=num_classes)
        # Stage 0a masked reconstruction head
        self.recon_head = nn.Linear(d, n_features)

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        delta: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        delta_log = torch.log1p(delta.clamp(min=0.0))
        seq_in = torch.cat([x * m, m, delta_log], dim=-1)  # [B, T, 3D]

        h_seq = self.layers[0](seq_in, m, delta_log, residual=None)
        for layer in self.layers[1:]:
            h_seq = layer(self.dropout(h_seq), m, delta_log, residual=h_seq)

        attn_w = torch.softmax(self.attn_pool(h_seq), dim=1)         # [B, T, 1]
        pooled_mean = (h_seq * attn_w).sum(dim=1)                    # [B, d]
        last_state = h_seq[:, -1, :]                                 # [B, d]
        z_T = self.state_proj(torch.cat([last_state, pooled_mean], dim=-1))

        b_T, u_T, alpha_T = self.evidential_head(z_T)
        x_recon = self.recon_head(h_seq)

        return {
            "H": h_seq,
            "z_T": z_T,
            "b_T": b_T,
            "u_T": u_T,
            "alpha_T": alpha_T,
            "x_recon": x_recon,
        }
