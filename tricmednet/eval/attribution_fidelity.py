"""Attribution fidelity evaluation: single-source corruption check & Spearman correlation."""

from typing import Dict
import numpy as np
import torch
from torch.utils.data import DataLoader

from tricmednet.models.attribution import ATTRIBUTION_COMPONENTS
from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.training.corruptor import (
    compute_delta_torch,
    corrupt_evidence_contradicting,
    corrupt_evidence_irrelevant,
    corrupt_staleness,
)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute average ranks (handling ties properly) in pure NumPy."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_arr[j + 1] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return 0.0
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 1e-8 else 0.0


@torch.no_grad()
def evaluate_attribution_fidelity(
    model: TriCMedNet,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    """
    Corrupt one source at a time (missing, stale, conflict, retrieval) and verify:
      1) Predicted attribution share for the matching component increases vs. clean baseline.
      2) Mean Spearman rank correlation between causal delta_u_c and predicted shares.
    """
    model.eval()
    clean_shares, miss_shares, stale_shares, conf_shares, ret_shares = [], [], [], [], []
    corrs = []

    for batch in loader:
        x = batch["x"].to(device)
        m = batch["m"].to(device)
        delta = batch["delta"].to(device)
        s = batch["s"].to(device)
        p_emb = batch["passage_tok_emb"].to(device)
        p_mask = batch["passage_tok_mask"].to(device)
        cred = batch["cred_feats"].to(device)
        ret = batch["ret_scores"].to(device)

        o_clean = model(x, m, delta, s, p_emb, p_mask, cred, ret)
        u_c = o_clean["uncertainty"].squeeze(-1)
        clean_shares.append(o_clean["attribution_shares"].cpu().numpy())

        # 1. Missing corruption
        drop = ((torch.rand_like(m) < 0.35) & (m > 0.5)).float()
        m_m = (m - drop).clamp(0.0, 1.0)
        o_m = model(x * m_m, m_m, compute_delta_torch(m_m), s, p_emb, p_mask, cred, ret)
        miss_shares.append(o_m["attribution_shares"].cpu().numpy())

        # 2. Stale corruption
        x_s, m_s, d_s, _ = corrupt_staleness(x, m, delta, drop_recent_hours=14)
        o_s = model(x_s, m_s, d_s, s, p_emb, p_mask, cred, ret)
        stale_shares.append(o_s["attribution_shares"].cpu().numpy())

        # 3. Conflict corruption
        e_c, mk_c, cr_c, rt_c = corrupt_evidence_contradicting(p_emb, p_mask, cred, ret)
        o_cf = model(x, m, delta, s, e_c, mk_c, cr_c, rt_c)
        conf_shares.append(o_cf["attribution_shares"].cpu().numpy())

        # 4. Retrieval corruption
        e_r, mk_r, cr_r, rt_r = corrupt_evidence_irrelevant(p_emb, p_mask, cred, ret)
        o_r = model(x, m, delta, s, e_r, mk_r, cr_r, rt_r)
        ret_shares.append(o_r["attribution_shares"].cpu().numpy())

        # Per-sample correlation between causal Δu vector across the 4 corruptions & clean/corrupted shares
        du = torch.stack(
            [
                (o_m["uncertainty"].squeeze(-1) - u_c).clamp(min=0.0),
                (o_s["uncertainty"].squeeze(-1) - u_c).clamp(min=0.0),
                (o_cf["uncertainty"].squeeze(-1) - u_c).clamp(min=0.0),
                (o_r["uncertainty"].squeeze(-1) - u_c).clamp(min=0.0),
            ],
            dim=-1,
        ).cpu().numpy()

        pred_4 = np.stack(
            [
                o_m["attribution_shares"][:, 0].cpu().numpy(),
                o_s["attribution_shares"][:, 1].cpu().numpy(),
                o_cf["attribution_shares"][:, 2].cpu().numpy(),
                o_r["attribution_shares"][:, 3].cpu().numpy(),
            ],
            axis=-1,
        )
        for i in range(du.shape[0]):
            corrs.append(_spearman_corr(du[i], pred_4[i]))

    sc = np.concatenate(clean_shares).mean(axis=0)
    sm = np.concatenate(miss_shares).mean(axis=0)
    ss = np.concatenate(stale_shares).mean(axis=0)
    scf = np.concatenate(conf_shares).mean(axis=0)
    sr = np.concatenate(ret_shares).mean(axis=0)

    deltas = {
        "missing_share_delta": float(sm[0] - sc[0]),
        "stale_share_delta": float(ss[1] - sc[1]),
        "conflict_share_delta": float(scf[2] - sc[2]),
        "retrieval_share_delta": float(sr[3] - sc[3]),
    }

    return {
        "clean_mean_shares": {c: float(v) for c, v in zip(ATTRIBUTION_COMPONENTS, sc)},
        "single_corruption_deltas": deltas,
        "mean_spearman_rank_corr": float(np.mean(corrs)) if corrs else 0.0,
    }
