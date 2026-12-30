"""Adversarial corruptor: differentiable panel/contiguous missingness, staleness, and hard-negative evidence."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tricmednet.data.harmonize import LAB_PANELS, NUM_FEATURES


def compute_delta_torch(m: torch.Tensor) -> torch.Tensor:
    """
    Differentiable-safe exact delta recomputation in PyTorch for tensor m [B, T, D].
      delta[:, 0, :] = 0.0
      for t >= 1:
        delta[:, t, :] = 1.0 if m[:, t-1, :] == 1 else delta[:, t-1, :] + 1.0
    """
    B, T, D = m.shape
    deltas = [torch.zeros((B, D), device=m.device, dtype=m.dtype)]
    for t in range(1, T):
        obs_prev = m[:, t - 1, :]
        prev_d = deltas[-1]
        d_t = obs_prev * 1.0 + (1.0 - obs_prev) * (prev_d + 1.0)
        deltas.append(d_t)
    return torch.stack(deltas, dim=1)


class AdversarialCorruptor(nn.Module):
    """
    Differentiable missingness adversary reading (x, m, delta) and producing panel-aware &
    temporally contiguous drop probabilities pi [B, T, D] with straight-through Gumbel-sigmoid.
    """

    def __init__(self, n_features: int = NUM_FEATURES, hidden_dim: int = 64):
        super().__init__()
        self.n_features = n_features
        self.n_panels = len(LAB_PANELS)

        # Build panel-to-feature binary assignment matrix [P, D]
        panel_mat = torch.zeros((self.n_panels, n_features), dtype=torch.float32)
        for p_idx, (_, col_indices) in enumerate(LAB_PANELS.items()):
            for c in col_indices:
                panel_mat[p_idx, c] = 1.0
        self.register_buffer("panel_mat", panel_mat)

        # Temporal conv + linear producing panel-level and cell-level drop logits
        self.enc = nn.Sequential(
            nn.Linear(n_features * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # 1D temporal smoothing conv over time (kernel=5) for contiguous drops
        self.temporal_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=1)
        self.panel_head = nn.Linear(hidden_dim, self.n_panels)
        self.cell_head = nn.Linear(hidden_dim, n_features)

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        delta: torch.Tensor,
        beta: float = 0.25,
        tau: float = 0.5,
        hard: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Sample adversarial drop mask over observed cells (m == 1).
        Returns corrupted (x_corr, m_corr, delta_corr) plus drop probs, budget penalty, and entropy.
        """
        delta_log = torch.log1p(delta.clamp(min=0.0))
        inp = torch.cat([x * m, m, delta_log], dim=-1)  # [B, T, 3D]
        h = self.enc(inp)                                # [B, T, H]
        # Smooth temporally for contiguous block missingness
        h_smooth = self.temporal_conv(h.transpose(1, 2)).transpose(1, 2)

        panel_logits = self.panel_head(h_smooth)         # [B, T, P]
        cell_logits = self.cell_head(h_smooth)           # [B, T, D]
        # Combine panel-level and cell-level drop logits for clinical plausibility
        logits = 0.65 * (panel_logits @ self.panel_mat) + 0.35 * cell_logits
        # Shift negative so initial drop probability starts moderate
        logits = logits - 1.2

        if self.training:
            u = torch.rand_like(logits).clamp(1e-5, 1.0 - 1e-5)
            gumbel_noise = torch.log(u) - torch.log(1.0 - u)
            pi_soft = torch.sigmoid((logits + gumbel_noise) / tau)
        else:
            pi_soft = torch.sigmoid(logits)

        if hard:
            drop_hard = (pi_soft > 0.5).float()
            drop = drop_hard - pi_soft.detach() + pi_soft
        else:
            drop = pi_soft

        # Strictly only drop currently observed cells
        drop_obs = drop * m
        m_corr = (m - drop_obs).clamp(0.0, 1.0)
        x_corr = x * m_corr
        delta_corr = compute_delta_torch(m_corr)

        # Drop fraction over observed cells
        obs_total = m.sum(dim=(1, 2)).clamp(min=1.0)
        drop_rate_per_stay = drop_obs.sum(dim=(1, 2)) / obs_total
        mean_drop_rate = drop_rate_per_stay.mean()
        budget_penalty = F.relu(mean_drop_rate - beta) ** 2

        # Binary entropy bonus over observed cells to prevent collapse
        pi = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
        ent = -(pi * torch.log(pi) + (1.0 - pi) * torch.log(1.0 - pi))
        mean_entropy = (ent * m).sum() / m.sum().clamp(min=1.0)

        return {
            "x": x_corr,
            "m": m_corr,
            "delta": delta_corr,
            "drop_rate": drop_rate_per_stay,
            "budget_penalty": budget_penalty,
            "entropy": mean_entropy,
            "pi": pi,
        }


def corrupt_staleness(
    x: torch.Tensor,
    m: torch.Tensor,
    delta: torch.Tensor,
    drop_recent_hours: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Simulate stale data by removing recent observations in the last `drop_recent_hours`
    (equivalent to time-shifting observations backward / withholding fresh measurements)
    and recomputing delta.
    Returns (x_stale, m_stale, delta_stale, intensity [B]).
    """
    B, T, D = m.shape
    cutoff = max(1, T - drop_recent_hours)
    m_stale = m.clone()
    m_stale[:, cutoff:, :] = 0.0
    x_stale = x * m_stale
    delta_stale = compute_delta_torch(m_stale)

    # Intensity proportional to fraction of observations dropped or staleness increase
    dropped = (m - m_stale).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1.0)
    intensity = dropped.clamp(0.0, 1.0)
    return x_stale, m_stale, delta_stale, intensity


def corrupt_evidence_irrelevant(
    passage_tok_emb: torch.Tensor,
    passage_tok_mask: torch.Tensor,
    cred_feats: torch.Tensor,
    ret_scores: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Replace retrieved passages with low-relevance noisy/out-of-distribution passages.
    """
    B, k, L, H = passage_tok_emb.shape
    # Permute across batch + add small orthogonal noise and drop retrieval scores
    perm = torch.roll(torch.arange(B, device=passage_tok_emb.device), shifts=1)
    emb_irr = 0.25 * passage_tok_emb[perm] + 0.05 * torch.randn_like(passage_tok_emb)
    mask_irr = passage_tok_mask[perm]
    cred_irr = torch.full_like(cred_feats, 0.35)
    ret_irr = torch.full_like(ret_scores, 0.10)
    return emb_irr, mask_irr, cred_irr, ret_irr


def corrupt_evidence_contradicting(
    passage_tok_emb: torch.Tensor,
    passage_tok_mask: torch.Tensor,
    cred_feats: torch.Tensor,
    ret_scores: torch.Tensor,
    contradict_pool_emb: Optional[torch.Tensor] = None,
    contradict_pool_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Inject contradicting / adversarial passages into slots so PCER sees high conflict.
    Uses pool of contradicting rule passages if provided, otherwise creates opposing pairs.
    """
    B, k, L, H = passage_tok_emb.shape
    emb_con = passage_tok_emb.clone()
    mask_con = passage_tok_mask.clone()

    if contradict_pool_emb is not None and contradict_pool_emb.shape[0] > 0:
        n_pool = contradict_pool_emb.shape[0]
        half = max(1, k // 2)
        idx = torch.randint(0, n_pool, (B, half), device=passage_tok_emb.device)
        emb_con[:, :half] = contradict_pool_emb[idx].to(passage_tok_emb.device)
        if contradict_pool_mask is not None:
            mask_con[:, :half] = contradict_pool_mask[idx].to(passage_tok_mask.device)
    else:
        # Invert half the passages in token embedding space to force maximal divergence
        half = max(1, k // 2)
        emb_con[:, half:] = -emb_con[:, : k - half]

    cred_con = cred_feats.clone()
    ret_con = ret_scores.clone()
    return emb_con, mask_con, cred_con, ret_con


def simulate_hospital_ordering(
    x: torch.Tensor,
    m: torch.Tensor,
    target_rates: torch.Tensor,
    source_rates: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Simulate another hospital's ordering pattern by dropping observed cells so the
    effective feature ordering rate matches min(target_rate / source_rate, 1.0).
    Note: Can only remove observations, never fabricate unobserved measurements.
    """
    B, T, D = m.shape
    if source_rates is None:
        source_rates = m.mean(dim=(0, 1)).clamp(min=1e-4)
    keep_prob = (target_rates.to(m.device) / source_rates.clamp(min=1e-4)).clamp(0.05, 1.0)
    rand = torch.rand((B, T, D), device=m.device, dtype=m.dtype)
    keep_mask = (rand < keep_prob.view(1, 1, D)).float()
    m_sim = m * keep_mask
    x_sim = x * m_sim
    delta_sim = compute_delta_torch(m_sim)
    return x_sim, m_sim, delta_sim
