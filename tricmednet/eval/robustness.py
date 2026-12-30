"""Robustness testing: MCAR/MAR/MNAR missingness (0-60%), stale-data, and poisoned evidence."""

from typing import Dict, List, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader

from tricmednet.eval.metrics import compute_classification_metrics
from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.training.corruptor import (
    compute_delta_torch,
    corrupt_evidence_contradicting,
    corrupt_staleness,
)


def apply_missingness_mechanism(
    x: torch.Tensor,
    m: torch.Tensor,
    rate: float,
    mechanism: str = "mcar",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Inject MCAR, MAR, or MNAR missingness at target fraction `rate` over observed cells:
      - mcar: uniform random drop
      - mar:  drop rate depends on observed baseline features (e.g. younger/less severe)
      - mnar: drop probability increases when underlying value |x| is extreme or unobserved tail
    """
    if rate <= 0.0:
        return x, m, compute_delta_torch(m)

    gen = torch.Generator(device=x.device).manual_seed(seed)
    B, T, D = m.shape

    if mechanism == "mcar":
        prob = torch.full((B, T, D), rate, device=x.device)
    elif mechanism == "mar":
        # MAR: depend on first observed HR/age-like proxy (col 0)
        proxy = torch.sigmoid(-x[:, :, 0:1].mean(dim=1, keepdim=True))  # [B, 1, 1]
        prob = (rate * (0.5 + proxy)).clamp(0.0, 0.95).expand(B, T, D)
    elif mechanism == "mnar":
        # MNAR: higher drop rate for extreme abnormal lab values
        mag = torch.sigmoid(torch.abs(x) - 1.0)
        prob = (rate * (0.4 + 1.2 * mag)).clamp(0.0, 0.95)
    else:
        raise ValueError(f"Unknown missingness mechanism: {mechanism}")

    rand = torch.rand((B, T, D), generator=gen, device=x.device)
    drop = ((rand < prob) & (m > 0.5)).float()
    m_new = (m - drop).clamp(0.0, 1.0)
    return x * m_new, m_new, compute_delta_torch(m_new)


@torch.no_grad()
def evaluate_missingness_robustness(
    model: TriCMedNet,
    loader: DataLoader,
    device: torch.device,
    rates: Optional[List[float]] = None,
    mechanisms: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    if rates is None:
        rates = [0.0, 0.2, 0.4, 0.6]
    if mechanisms is None:
        mechanisms = ["mcar", "mar", "mnar"]
    model.eval()
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mech in mechanisms:
        results[mech] = {}
        for r in rates:
            ps, ys, us = [], [], []
            for batch in loader:
                x = batch["x"].to(device)
                m = batch["m"].to(device)
                s = batch["s"].to(device)
                p_emb = batch["passage_tok_emb"].to(device)
                p_mask = batch["passage_tok_mask"].to(device)
                cred = batch["cred_feats"].to(device)
                ret = batch["ret_scores"].to(device)

                x_c, m_c, d_c = apply_missingness_mechanism(x, m, rate=r, mechanism=mech)
                out = model(x_c, m_c, d_c, s, p_emb, p_mask, cred, ret)
                ps.append(out["probs"][:, 1].cpu().numpy())
                ys.append(batch["y"].numpy())
                us.append(out["uncertainty"].squeeze(-1).cpu().numpy())

            metrics = compute_classification_metrics(
                np.concatenate(ps), np.concatenate(ys), uncertainty=np.concatenate(us)
            )
            results[mech][f"{int(r * 100)}%"] = metrics
    return results


@torch.no_grad()
def evaluate_staleness_and_poisoning(
    model: TriCMedNet,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    modes = ["clean", "stale_12h", "poisoned_evidence"]
    out_metrics: Dict[str, Dict[str, float]] = {}

    for mode in modes:
        ps, ys, us, kappas = [], [], [], []
        for batch in loader:
            x = batch["x"].to(device)
            m = batch["m"].to(device)
            delta = batch["delta"].to(device)
            s = batch["s"].to(device)
            p_emb = batch["passage_tok_emb"].to(device)
            p_mask = batch["passage_tok_mask"].to(device)
            cred = batch["cred_feats"].to(device)
            ret = batch["ret_scores"].to(device)

            if mode == "stale_12h":
                x, m, delta, _ = corrupt_staleness(x, m, delta, drop_recent_hours=12)
            elif mode == "poisoned_evidence":
                p_emb, p_mask, cred, ret = corrupt_evidence_contradicting(p_emb, p_mask, cred, ret)

            out = model(x, m, delta, s, p_emb, p_mask, cred, ret)
            ps.append(out["probs"][:, 1].cpu().numpy())
            ys.append(batch["y"].numpy())
            us.append(out["uncertainty"].squeeze(-1).cpu().numpy())
            kappas.append(out["kappa"].cpu().numpy())

        metrics = compute_classification_metrics(
            np.concatenate(ps), np.concatenate(ys), uncertainty=np.concatenate(us)
        )
        metrics["mean_kappa"] = float(np.mean(np.concatenate(kappas)))
        out_metrics[mode] = metrics
    return out_metrics
