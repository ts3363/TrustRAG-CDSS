"""Decision-curve analysis (net benefit) and Value-of-Information (VoI) acquisition evaluation."""

from typing import Dict, List, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader

from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.training.corruptor import compute_delta_torch


def compute_decision_curve(
    probs_pos: np.ndarray,
    y_true: np.ndarray,
    thresholds: Optional[List[float]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Standard clinical net benefit = (TP / N) - (FP / N) * (pt / (1 - pt)).
    Compares model policy against Treat-All and Treat-None baselines.
    """
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
    probs_pos = np.asarray(probs_pos, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    n = max(1, len(y_true))
    prev = float(y_true.mean())

    dca: Dict[str, Dict[str, float]] = {}
    for pt in thresholds:
        preds = (probs_pos >= pt).astype(np.int64)
        tp = float(((preds == 1) & (y_true == 1)).sum())
        fp = float(((preds == 1) & (y_true == 0)).sum())
        odds = pt / max(1e-6, 1.0 - pt)
        nb_model = (tp / n) - (fp / n) * odds
        nb_all = prev - (1.0 - prev) * odds
        dca[f"pt={pt:.2f}"] = {
            "model_net_benefit": round(nb_model, 4),
            "treat_all_net_benefit": round(nb_all, 4),
            "treat_none_net_benefit": 0.0,
        }
    return dca


@torch.no_grad()
def evaluate_voi_acquisition(
    model: TriCMedNet,
    loader: DataLoader,
    device: torch.device,
    mask_frac: float = 0.30,
) -> Dict[str, float]:
    """
    Evaluate Top-1 VoI feature acquisition uncertainty reduction vs. Random & Most-Missing heuristics.
    Creates a partially observed evaluation state by masking `mask_frac` of observed features,
    then measures actual uncertainty reduction u(masked) - u(masked + acquired_top1_feature).
    """
    model.eval()
    rng = np.random.default_rng(42)

    voi_gains, rand_gains, heur_gains = [], [], []
    for batch in loader:
        x = batch["x"].to(device)
        m = batch["m"].to(device)
        s = batch["s"].to(device)
        p_emb = batch["passage_tok_emb"].to(device)
        p_mask = batch["passage_tok_mask"].to(device)
        cred = batch["cred_feats"].to(device)
        ret = batch["ret_scores"].to(device)
        B, T, D = x.shape

        # Hide whole trajectories for ~30% of observed features so they can be "acquired"
        obs_feats = (m.sum(dim=1) > 0)  # [B, D]
        m_partial = m.clone()
        hidden_candidates = torch.zeros((B, D), dtype=torch.bool, device=device)

        for i in range(B):
            obs_idx = torch.where(obs_feats[i])[0].cpu().numpy()
            if len(obs_idx) < 3:
                continue
            n_hide = max(1, int(round(len(obs_idx) * mask_frac)))
            chosen = rng.choice(obs_idx, size=n_hide, replace=False)
            for d_idx in chosen:
                m_partial[i, :, int(d_idx)] = 0.0
                hidden_candidates[i, int(d_idx)] = True

        d_partial = compute_delta_torch(m_partial)
        x_partial = x * m_partial
        out_part = model(x_partial, m_partial, d_partial, s, p_emb, p_mask, cred, ret)
        u_part = out_part["uncertainty"].squeeze(-1)
        voi_scores = out_part["voi_scores"]

        # Feature missingness heuristic: feature with lowest obs rate in partial mask
        for i in range(B):
            cands = torch.where(hidden_candidates[i])[0]
            if len(cands) == 0:
                continue

            # 1. VoI top-1
            best_voi_d = int(cands[torch.argmax(voi_scores[i, cands])].item())
            # 2. Random candidate
            best_rand_d = int(cands[int(rng.integers(0, len(cands)))].item())
            # 3. Heuristic (first/lowest-index or least-observed overall)
            best_heur_d = int(cands[0].item())

            def _gain_for(d_col: int) -> float:
                m_acq = m_partial[i : i + 1].clone()
                m_acq[:, :, d_col] = m[i : i + 1, :, d_col]
                d_acq = compute_delta_torch(m_acq)
                x_acq = x[i : i + 1] * m_acq
                u_acq = model(
                    x_acq,
                    m_acq,
                    d_acq,
                    s[i : i + 1],
                    p_emb[i : i + 1],
                    p_mask[i : i + 1],
                    cred[i : i + 1],
                    ret[i : i + 1],
                )["uncertainty"].item()
                return float(u_part[i].item() - u_acq)

            voi_gains.append(_gain_for(best_voi_d))
            rand_gains.append(_gain_for(best_rand_d))
            heur_gains.append(_gain_for(best_heur_d))

    return {
        "voi_top1_uncertainty_reduction": float(np.mean(voi_gains)) if voi_gains else 0.0,
        "random_uncertainty_reduction": float(np.mean(rand_gains)) if rand_gains else 0.0,
        "heuristic_uncertainty_reduction": float(np.mean(heur_gains)) if heur_gains else 0.0,
    }
