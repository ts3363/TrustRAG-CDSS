"""Full 9-term TriC-MedNet training loss suite (Sensoy evidential, calibration, intervention, reliability, attribution, invariance, defer, NLI)."""

from contextlib import nullcontext
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def _fp32_ctx(t: torch.Tensor):
    """Disable CUDA AMP autocast only when running on CUDA to avoid CPU-build warnings."""
    if t.is_cuda:
        return torch.amp.autocast("cuda", enabled=False)
    return nullcontext()


def _one_hot(y: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    return F.one_hot(y.long(), num_classes=num_classes).float()


def kl_dirichlet_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL divergence between Dir(alpha) and uniform Dir(1)."""
    K = alpha.shape[-1]
    beta = torch.ones((1, K), device=alpha.device, dtype=alpha.dtype)
    S_alpha = torch.sum(alpha, dim=-1, keepdim=True)
    S_beta = torch.sum(beta, dim=-1, keepdim=True)

    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=-1, keepdim=True)
    lnB_uni = torch.sum(torch.lgamma(beta), dim=-1, keepdim=True) - torch.lgamma(S_beta)

    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)
    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=-1, keepdim=True) + lnB + lnB_uni
    return kl.squeeze(-1)


def evidential_loss(
    alpha: torch.Tensor,
    y: torch.Tensor,
    epoch: int = 0,
    anneal_epochs: int = 10,
    num_classes: int = 2,
) -> torch.Tensor:
    """
    Sensoy et al. (2018) evidential MSE + Dirichlet variance + annealed KL regularizer.
    Executed in float32 for CUDA AMP stability.
    """
    with _fp32_ctx(alpha):
        alpha = alpha.float()
        y_oh = _one_hot(y, num_classes=num_classes)
        S = alpha.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p = alpha / S

        err = (y_oh - p) ** 2
        var = p * (1.0 - p) / (S + 1.0)
        mse_loss = torch.sum(err + var, dim=-1)

        alpha_tilde = y_oh + (1.0 - y_oh) * alpha
        anneal_coef = min(1.0, float(epoch + 1) / max(1, anneal_epochs))
        kl = kl_dirichlet_uniform(alpha_tilde)
        return torch.mean(mse_loss + 0.2 * anneal_coef * kl)


def brier_and_soft_ece_loss(
    probs: torch.Tensor,
    y: torch.Tensor,
    n_bins: int = 10,
) -> torch.Tensor:
    """
    Differentiable calibration loss combining Brier Score and soft-binned ECE.
    """
    with _fp32_ctx(probs):
        probs = probs.float()
        y_oh = _one_hot(y, num_classes=probs.shape[-1])
        brier = torch.mean(torch.sum((probs - y_oh) ** 2, dim=-1))

        # Binary confidence & correctness for soft ECE
        conf, pred = torch.max(probs, dim=-1)
        acc = (pred == y).float()

        bin_centers = torch.linspace(0.05, 0.95, n_bins, device=probs.device, dtype=torch.float32)
        # Soft assignment via Gaussian kernel in confidence space
        sigma = 0.08
        weights = torch.softmax(-((conf.unsqueeze(-1) - bin_centers.unsqueeze(0)) ** 2) / (2 * sigma * sigma), dim=-1)
        bin_mass = weights.sum(dim=0).clamp(min=1e-6)
        bin_acc = (weights * acc.unsqueeze(-1)).sum(dim=0) / bin_mass
        bin_conf = (weights * conf.unsqueeze(-1)).sum(dim=0) / bin_mass
        soft_ece = torch.sum((bin_mass / probs.shape[0]) * torch.abs(bin_acc - bin_conf))
        return brier + 0.5 * soft_ece


def intervention_loss(
    p_clean: torch.Tensor,
    u_clean: torch.Tensor,
    p_irr: torch.Tensor,
    p_no_evid: torch.Tensor,
    u_no_evid: torch.Tensor,
    u_sup: torch.Tensor,
    u_con: torch.Tensor,
    margin: float = 0.10,
) -> torch.Tensor:
    """
    Three causal intervention hinge/invariance terms:
      1) Irrelevant evidence must match no-evidence prediction: ||p(x, E_irr) - p(x, empty)||
      2) Contradicting evidence must produce higher uncertainty than supporting evidence:
         max(0, u(x, E_sup) - u(x, E_con) + margin)
      3) Supporting evidence must not raise uncertainty above no-evidence:
         max(0, u(x, E_sup) - u(x, empty))
    """
    with _fp32_ctx(p_irr):
        term_irr = F.mse_loss(p_irr.float(), p_no_evid.float().detach())
        term_con_sup = torch.mean(F.relu(u_sup.float() - u_con.float() + margin))
        term_sup_empty = torch.mean(F.relu(u_sup.float() - u_no_evid.float().detach()))
        return term_irr + term_con_sup + term_sup_empty


def selective_defer_loss(
    probs: torch.Tensor,
    u_final: torch.Tensor,
    y: torch.Tensor,
    c0: float = 0.85,
    penalty: float = 2.0,
) -> torch.Tensor:
    """
    Selective prediction loss:
      mean((1 - u') * ell) + penalty * max(0, c0 - mean(1 - u'))^2
    """
    with _fp32_ctx(probs):
        probs = probs.float()
        u_final = u_final.float()
        ell = F.nll_loss(torch.log(probs.clamp(min=1e-7)), y, reduction="none")
        accept = (1.0 - u_final.squeeze(-1)).clamp(0.0, 1.0)
        cov_gap = F.relu(c0 - accept.mean())
        return torch.mean(accept * ell) + penalty * (cov_gap ** 2)


def nli_and_conflict_loss(
    app_logits: torch.Tensor,
    app_labels: torch.Tensor,
    unknown_mask: torch.Tensor,
    conflict_logits: torch.Tensor,
    conflict_matrix: torch.Tensor,
) -> torch.Tensor:
    """
    L_nli = Masked CE on applicability labels (skip unknown_mask == 1)
            + Masked BCE on off-diagonal conflict-pair labels.
    """
    with _fp32_ctx(app_logits):
        app_logits = app_logits.float()
        unknown_mask = unknown_mask.float()
        conflict_logits = conflict_logits.float()
        conflict_matrix = conflict_matrix.float()

        B, k, C = app_logits.shape
        known = (1.0 - unknown_mask).reshape(-1)
        ce_raw = F.cross_entropy(app_logits.reshape(-1, C), app_labels.reshape(-1), reduction="none")
        l_app = (ce_raw * known).sum() / known.sum().clamp(min=1.0)

        eye_mask = 1.0 - torch.eye(k, device=conflict_logits.device, dtype=torch.float32).unsqueeze(0)
        bce_raw = F.binary_cross_entropy_with_logits(conflict_logits, conflict_matrix, reduction="none")
        l_conf = (bce_raw * eye_mask).sum() / (eye_mask.sum() * B).clamp(min=1.0)
        return l_app + l_conf


class TriCMedNetLoss(nn.Module):
    """Combines all 9 TriC-MedNet training objectives."""

    def __init__(self, weights_cfg: Dict[str, float]):
        super().__init__()
        self.w = weights_cfg

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        y: torch.Tensor,
        app_labels: torch.Tensor,
        unknown_mask: torch.Tensor,
        conflict_matrix: torch.Tensor,
        epoch: int = 0,
        corruption_intensities: Optional[torch.Tensor] = None,
        attr_target: Optional[torch.Tensor] = None,
        int_loss_val: Optional[torch.Tensor] = None,
        inv_loss_val: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        anneal_ep = int(self.w.get("kl_anneal_epochs", 10))

        with _fp32_ctx(y):
            l_evid = evidential_loss(out["alpha"].float(), y, epoch=epoch, anneal_epochs=anneal_ep)
            l_branch = (
                evidential_loss(out["alpha_T"].float(), y, epoch=epoch, anneal_epochs=anneal_ep)
                + evidential_loss(out["alpha_E"].float(), y, epoch=epoch, anneal_epochs=anneal_ep)
                + evidential_loss(out["alpha_C"].float(), y, epoch=epoch, anneal_epochs=anneal_ep)
            ) / 3.0

            l_cal = brier_and_soft_ece_loss(out["probs"].float(), y)
            l_defer = selective_defer_loss(
                out["probs"].float(),
                out["uncertainty"].float(),
                y,
                c0=float(self.w.get("defer_coverage_target", 0.85)),
                penalty=float(self.w.get("defer_coverage_penalty", 2.0)),
            )
            l_nli = nli_and_conflict_loss(
                out["app_logits"].float(),
                app_labels,
                unknown_mask.float(),
                out["conflict_logits"].float(),
                conflict_matrix.float(),
            )

            if corruption_intensities is not None:
                target_rho = (1.0 - corruption_intensities.float()).clamp(0.0, 1.0)
                l_rel = F.binary_cross_entropy(out["rho"].float().clamp(1e-4, 1.0 - 1e-4), target_rho)
            else:
                l_rel = torch.tensor(0.0, device=y.device, dtype=torch.float32)

            if attr_target is not None:
                pred_log_shares = torch.log(out["attribution_shares"].float().clamp(min=1e-6))
                target_shares = attr_target.float().clamp(min=1e-6)
                target_shares = target_shares / target_shares.sum(dim=-1, keepdim=True)
                l_attr = F.kl_div(pred_log_shares, target_shares, reduction="batchmean")
            else:
                l_attr = torch.tensor(0.0, device=y.device, dtype=torch.float32)

            l_int = int_loss_val.float() if int_loss_val is not None else torch.tensor(0.0, device=y.device, dtype=torch.float32)
            l_inv = inv_loss_val.float() if inv_loss_val is not None else torch.tensor(0.0, device=y.device, dtype=torch.float32)

            total = (
                l_evid
                + float(self.w.get("lambda_1_branch", 0.5)) * l_branch
                + float(self.w.get("lambda_2_cal", 0.5)) * l_cal
                + float(self.w.get("lambda_3_int", 0.3)) * l_int
                + float(self.w.get("lambda_4_rel", 0.4)) * l_rel
                + float(self.w.get("lambda_5_attr", 0.3)) * l_attr
                + float(self.w.get("lambda_6_inv", 0.2)) * l_inv
                + float(self.w.get("lambda_7_defer", 0.2)) * l_defer
                + float(self.w.get("lambda_8_nli", 0.5)) * l_nli
            )

        return {
            "total": total,
            "l_evid": l_evid,
            "l_branch": l_branch,
            "l_cal": l_cal,
            "l_int": l_int,
            "l_rel": l_rel,
            "l_attr": l_attr,
            "l_inv": l_inv,
            "l_defer": l_defer,
            "l_nli": l_nli,
        }
