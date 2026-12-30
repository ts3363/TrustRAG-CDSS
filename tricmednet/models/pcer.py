"""Patient-Conditioned Evidence Reader (PCER) with LoRA adapters and conflict graph."""

import math
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from tricmednet.models.evidential import EvidentialHead


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA adapter wrapping a linear projection (no peft dependency)."""

    def __init__(self, in_features: int, out_features: int, r: int = 4, alpha: float = 8.0, freeze_base: bool = False):
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False
        self.r = r
        self.scaling = alpha / max(1, r)
        self.lora_A = nn.Parameter(torch.randn(in_features, r) * (1.0 / math.sqrt(in_features)))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_A) @ self.lora_B
        return base_out + self.scaling * lora_out


class PCER(nn.Module):
    """
    Patient-Conditioned Evidence Reader:
      - Projects cached BioBERT/token representations [B, k, L, 768] -> [B, k, L, d] via LoRALinear
      - Patient queries from last Tq steps of H [B, Tq, d] cross-attend to each passage
      - Concatenates credibility prior [source, recency, study_type] into c_j [B, k, d]
      - Predicts passage applicability logits [B, k, 3] (supports, contradicts, not_applicable)
      - Computes pairwise conflict graph s_ij = sigma(MLP([c_i, c_j, c_i * c_j])) and kappa
      - Aggregates evidence into z_E [B, d] -> EvidentialHead (b_E, u_E, alpha_E)
    """

    def __init__(
        self,
        d: int = 128,
        num_classes: int = 2,
        hidden_dim: int = 768,
        query_steps: int = 8,
        num_heads: int = 4,
        lora_r: int = 4,
        lora_alpha: float = 8.0,
        credibility_dim: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d = d
        self.query_steps = query_steps

        # Passage token projection with LoRA adapter
        self.passage_proj = LoRALinear(hidden_dim, d, r=lora_r, alpha=lora_alpha, freeze_base=False)
        self.passage_norm = nn.LayerNorm(d)

        # Patient temporal query projection
        self.query_proj = nn.Linear(d, d)

        # Multi-head cross-attention: patient queries attend to passage tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.query_pool = nn.Linear(d, 1)

        # Fuse cross-attended passage representation with 3D credibility metadata
        self.cred_fuse = nn.Sequential(
            nn.Linear(d + credibility_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Applicability head: [supports, contradicts, not_applicable]
        self.app_head = nn.Linear(d, 3)

        # Pairwise conflict graph MLP over [c_i, c_j, c_i * c_j]
        self.conflict_mlp = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, 1),
        )

        self.evidence_proj = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.evidential_head = EvidentialHead(d, num_classes=num_classes)

    def forward(
        self,
        H: torch.Tensor,
        passage_tok_emb: torch.Tensor,
        passage_tok_mask: Optional[torch.Tensor] = None,
        cred_feats: Optional[torch.Tensor] = None,
        passage_valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
          H:                  [B, T, d]
          passage_tok_emb:    [B, k, L, 768]
          passage_tok_mask:   [B, k, L] (1 = valid token, 0 = pad)
          cred_feats:         [B, k, 3]
          passage_valid_mask: [B, k] (1 = passage present, 0 = empty evidence / no-evidence ablation)
        """
        B, k, L, _ = passage_tok_emb.shape
        device = H.device

        if cred_feats is None:
            cred_feats = torch.full((B, k, 3), 0.8, device=device, dtype=H.dtype)
        if passage_valid_mask is None:
            passage_valid_mask = torch.ones((B, k), device=device, dtype=H.dtype)

        # 1. Project passage tokens [B, k, L, d]
        p_tokens = self.passage_norm(self.passage_proj(passage_tok_emb))

        # 2. Build patient queries from last Tq steps of H
        Tq = min(self.query_steps, H.shape[1])
        q = self.query_proj(H[:, -Tq:, :])  # [B, Tq, d]

        # Repeat queries across k passages -> [B*k, Tq, d]
        q_flat = q.unsqueeze(1).expand(B, k, Tq, self.d).reshape(B * k, Tq, self.d)
        kv_flat = p_tokens.reshape(B * k, L, self.d)

        key_padding_mask = None
        if passage_tok_mask is not None:
            mask_flat = passage_tok_mask.reshape(B * k, L) <= 0.5
            # Guard against all-padded sequences causing NaN in attention
            all_pad = mask_flat.all(dim=-1, keepdim=True)
            mask_flat = mask_flat & (~all_pad)
            key_padding_mask = mask_flat

        attn_out, _ = self.cross_attn(
            query=q_flat,
            key=kv_flat,
            value=kv_flat,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )  # [B*k, Tq, d]

        pool_w = torch.softmax(self.query_pool(attn_out), dim=1)  # [B*k, Tq, 1]
        c_raw = (attn_out * pool_w).sum(dim=1).reshape(B, k, self.d)

        # Concatenate credibility priors into c_j [B, k, d]
        c_j = self.cred_fuse(torch.cat([c_raw, cred_feats], dim=-1))

        # 3. Applicability logits [B, k, 3]
        app_logits = self.app_head(c_j)
        app_probs = torch.softmax(app_logits, dim=-1)
        # a_j = probability passage applies (supports + contradicts) * valid_mask
        a_j = (1.0 - app_probs[..., 2]) * passage_valid_mask  # [B, k]

        # 4. Pairwise conflict graph
        c_i_exp = c_j.unsqueeze(2).expand(B, k, k, self.d)
        c_j_exp = c_j.unsqueeze(1).expand(B, k, k, self.d)
        pair_feats = torch.cat([c_i_exp, c_j_exp, c_i_exp * c_j_exp], dim=-1)  # [B, k, k, 3d]
        conflict_logits = self.conflict_mlp(pair_feats).squeeze(-1)             # [B, k, k]
        s_ij = torch.sigmoid(conflict_logits)

        eye_mask = 1.0 - torch.eye(k, device=device, dtype=H.dtype).unsqueeze(0)
        pair_app = (a_j.unsqueeze(2) * a_j.unsqueeze(1)) * eye_mask             # [B, k, k]
        kappa = (s_ij * pair_app).sum(dim=(1, 2)) / (pair_app.sum(dim=(1, 2)) + 1e-6)  # [B]

        # 5. Aggregate passages weighted by applicability x credibility
        cred_scalar = cred_feats.mean(dim=-1)                                   # [B, k]
        weights = (a_j * cred_scalar).unsqueeze(-1)                             # [B, k, 1]
        weight_sum = weights.sum(dim=1) + 1e-6
        z_E = self.evidence_proj((c_j * weights).sum(dim=1) / weight_sum) * (
            (passage_valid_mask.sum(dim=1, keepdim=True) > 0).float()
        )

        b_E, u_E, alpha_E = self.evidential_head(z_E)

        return {
            "c_j": c_j,
            "z_E": z_E,
            "app_logits": app_logits,
            "a_j": a_j,
            "conflict_logits": conflict_logits,
            "s_ij": s_ij,
            "kappa": kappa,
            "b_E": b_E,
            "u_E": u_E,
            "alpha_E": alpha_E,
        }
