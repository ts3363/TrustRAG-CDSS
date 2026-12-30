"""Unified TriC-MedNet model wiring all three branches, fusion, attribution, and policy heads."""

from typing import Dict, Optional
import torch
import torch.nn as nn

from tricmednet.models.attribution import DoubtAttributionHead
from tricmednet.models.completeness import CompletenessBranch
from tricmednet.models.fusion import ConflictAwareFusion
from tricmednet.models.mgssm import MGSSM
from tricmednet.models.pcer import PCER
from tricmednet.models.reliability import ReliabilityEstimator
from tricmednet.models.voi import ReRetrievalBandit, VoIHead, decide_clinical_actions


def compute_retrieval_stats(ret_scores: torch.Tensor, passage_valid_mask: Optional[torch.Tensor] = None):
    """Compute top1_ret [B, 1] and normalized retrieval score entropy [B, 1]."""
    if passage_valid_mask is not None:
        masked = ret_scores * passage_valid_mask
    else:
        masked = ret_scores

    top1_ret = masked.max(dim=-1, keepdim=True).values
    probs = torch.softmax(masked * 5.0, dim=-1).clamp(min=1e-8)
    ent = -(probs * torch.log(probs)).sum(dim=-1, keepdim=True)
    max_ent = torch.log(torch.tensor(float(ret_scores.shape[-1]), device=ret_scores.device)).clamp(min=1e-6)
    norm_ent = ent / max_ent
    return top1_ret, norm_ent


class TriCMedNet(nn.Module):
    """
    Three-branch reliability-aware temporal and conflict-adaptive clinical decision network:
      1) MG-SSM temporal branch
      2) PCER evidence reader & conflict graph
      3) Completeness / informative missingness branch
      + ReliabilityEstimator -> ConflictAwareFusion -> DoubtAttribution -> VoI & ReRetrieval policy
    """

    def __init__(
        self,
        n_features: int = 40,
        n_static: int = 4,
        d: int = 128,
        num_classes: int = 2,
        ssm_state_dim: int = 16,
        mgssm_layers: int = 2,
        hidden_dim_text: int = 768,
        query_steps: int = 8,
        num_heads: int = 4,
        lora_r: int = 4,
        lora_alpha: float = 8.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d = d
        self.num_classes = num_classes
        self.n_features = n_features

        self.mgssm = MGSSM(
            n_features=n_features,
            d=d,
            state_dim=ssm_state_dim,
            num_layers=mgssm_layers,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.pcer = PCER(
            d=d,
            num_classes=num_classes,
            hidden_dim=hidden_dim_text,
            query_steps=query_steps,
            num_heads=num_heads,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            dropout=dropout,
        )
        self.completeness = CompletenessBranch(
            n_features=n_features,
            n_static=n_static,
            d=d,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.reliability = ReliabilityEstimator(dropout=dropout)
        self.fusion = ConflictAwareFusion(num_classes=num_classes)
        self.attribution = DoubtAttributionHead(dropout=dropout)
        self.voi_head = VoIHead(d=d, n_features=n_features)
        self.re_retrieval_bandit = ReRetrievalBandit()

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        delta: torch.Tensor,
        s: torch.Tensor,
        passage_tok_emb: torch.Tensor,
        passage_tok_mask: Optional[torch.Tensor] = None,
        cred_feats: Optional[torch.Tensor] = None,
        ret_scores: Optional[torch.Tensor] = None,
        passage_valid_mask: Optional[torch.Tensor] = None,
        use_reliability_discount: bool = True,
        use_conflict_inflation: bool = True,
        compute_actions: bool = False,
        abstention_thresholds: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        B = x.shape[0]
        if ret_scores is None:
            k = passage_tok_emb.shape[1]
            ret_scores = torch.full((B, k), 0.5, device=x.device, dtype=x.dtype)

        # Branch 1: Temporal MG-SSM
        t_out = self.mgssm(x, m, delta)

        # Branch 2: Evidence reader & conflict graph (PCER)
        e_out = self.pcer(
            H=t_out["H"],
            passage_tok_emb=passage_tok_emb,
            passage_tok_mask=passage_tok_mask,
            cred_feats=cred_feats,
            passage_valid_mask=passage_valid_mask,
        )

        # Branch 3: Informative missingness / Completeness
        c_out = self.completeness(m, delta, s)

        # Retrieval statistics
        top1_ret, ret_entropy = compute_retrieval_stats(ret_scores, passage_valid_mask)

        # Reliability estimator rho in [0, 1]^3
        rho = self.reliability(
            missing_rate=c_out["missing_rate"],
            mean_staleness=c_out["mean_staleness"],
            kappa=e_out["kappa"],
            top1_ret=top1_ret,
            ret_entropy=ret_entropy,
            u_T=t_out["u_T"],
            u_E=e_out["u_E"],
            u_C=c_out["u_C"],
        )

        # Conflict-aware subjective-logic fusion
        f_out = self.fusion(
            b_T=t_out["b_T"],
            u_T=t_out["u_T"],
            b_E=e_out["b_E"],
            u_E=e_out["u_E"],
            b_C=c_out["b_C"],
            u_C=c_out["u_C"],
            rho=rho,
            kappa=e_out["kappa"],
            use_reliability_discount=use_reliability_discount,
            use_conflict_inflation=use_conflict_inflation,
        )

        # Doubt attribution
        a_out = self.attribution(
            rho=rho,
            kappa=e_out["kappa"],
            missing_rate=c_out["missing_rate"],
            mean_staleness=c_out["mean_staleness"],
            u_T=t_out["u_T"],
            u_E=e_out["u_E"],
            u_C=c_out["u_C"],
            top1_ret=top1_ret,
            u_final=f_out["uncertainty"],
        )

        # Doubt-driven policy heads (VoI + Tier-3 Bandit)
        voi_scores = self.voi_head(
            z_T=t_out["z_T"],
            z_C=c_out["z_C"],
            obs_rate=c_out["obs_rate"],
            last_delta=c_out["last_delta"],
            u_final=f_out["uncertainty"],
        )
        bandit_q = self.re_retrieval_bandit(
            attribution_shares=a_out["attribution_shares"],
            kappa=e_out["kappa"],
            top1_ret=top1_ret,
            u_final=f_out["uncertainty"],
        )

        # Fused representation summary for invariance loss
        z_fused = rho[:, 0:1] * t_out["z_T"] + rho[:, 1:2] * e_out["z_E"] + rho[:, 2:3] * c_out["z_C"]

        out: Dict[str, object] = {
            "probs": f_out["probs"],
            "belief": f_out["belief"],
            "uncertainty": f_out["uncertainty"],
            "alpha": f_out["alpha"],
            "C_max": f_out["C_max"],
            "gamma": f_out["gamma"],
            "rho": rho,
            "kappa": e_out["kappa"],
            "app_logits": e_out["app_logits"],
            "a_j": e_out["a_j"],
            "conflict_logits": e_out["conflict_logits"],
            "s_ij": e_out["s_ij"],
            "attribution_shares": a_out["attribution_shares"],
            "doubt_breakdown": a_out["doubt_breakdown"],
            "voi_scores": voi_scores,
            "bandit_q": bandit_q,
            "z_fused": z_fused,
            "H": t_out["H"],
            "z_T": t_out["z_T"],
            "z_E": e_out["z_E"],
            "z_C": c_out["z_C"],
            "missing_rate": c_out["missing_rate"],
            "mean_staleness": c_out["mean_staleness"],
            "top1_ret": top1_ret,
            "b_T": t_out["b_T"],
            "u_T": t_out["u_T"],
            "alpha_T": t_out["alpha_T"],
            "b_E": e_out["b_E"],
            "u_E": e_out["u_E"],
            "alpha_E": e_out["alpha_E"],
            "b_C": c_out["b_C"],
            "u_C": c_out["u_C"],
            "alpha_C": c_out["alpha_C"],
        }

        if compute_actions:
            out["actions"] = decide_clinical_actions(
                u_final=f_out["uncertainty"],
                attribution_shares=a_out["attribution_shares"],
                voi_scores=voi_scores,
                bandit_q=bandit_q,
                m=m,
                abstention_thresholds=abstention_thresholds,
            )

        return out
