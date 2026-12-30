"""Comprehensive clinical prediction, calibration, selective prediction, retrieval, and bootstrap CI metrics."""

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)


def compute_ece(probs_pos: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Standard Expected Calibration Error (ECE) on predicted class confidences."""
    probs_pos = np.clip(np.asarray(probs_pos, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_true = np.asarray(y_true, dtype=np.int64)
    preds = (probs_pos >= 0.5).astype(np.int64)
    confs = np.where(preds == 1, probs_pos, 1.0 - probs_pos)
    accs = (preds == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (confs >= bins[i]) & (confs <= bins[i + 1])
        else:
            mask = (confs >= bins[i]) & (confs < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / max(1, n)) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def compute_brier(probs_pos: np.ndarray, y_true: np.ndarray) -> float:
    probs_pos = np.asarray(probs_pos, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean((probs_pos - y_true) ** 2))


def find_optimal_f1_threshold(probs_pos: np.ndarray, y_true: np.ndarray) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.15, 0.85, 29):
        preds = (probs_pos >= thr).astype(np.int64)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def compute_risk_coverage(
    probs_pos: np.ndarray,
    uncertainty: np.ndarray,
    y_true: np.ndarray,
    n_points: int = 20,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute Risk-Coverage curve & Area Under Risk-Coverage curve (AURC).
    Lower AURC = better selective prediction (lower error on retained cases).
    """
    probs_pos = np.asarray(probs_pos, dtype=np.float64)
    uncertainty = np.asarray(uncertainty, dtype=np.float64).reshape(-1)
    y_true = np.asarray(y_true, dtype=np.int64)

    order = np.argsort(uncertainty)  # Most certain first
    sorted_preds = (probs_pos[order] >= threshold).astype(np.int64)
    sorted_y = y_true[order]
    errors = (sorted_preds != sorted_y).astype(np.float64)

    n = len(y_true)
    coverages = np.linspace(1.0 / max(1, n_points), 1.0, n_points)
    risks = np.zeros(n_points, dtype=np.float64)
    for i, cov in enumerate(coverages):
        k = max(1, int(round(cov * n)))
        risks[i] = float(errors[:k].mean())

    aurc = float(np.trapezoid(risks, coverages)) if hasattr(np, "trapezoid") else float(np.trapz(risks, coverages))
    return coverages, risks, aurc


def compute_classification_metrics(
    probs_pos: np.ndarray,
    y_true: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
    val_threshold: Optional[float] = None,
) -> Dict[str, float]:
    probs_pos = np.clip(np.asarray(probs_pos, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_true = np.asarray(y_true, dtype=np.int64)

    has_both = len(np.unique(y_true)) > 1
    auroc = float(roc_auc_score(y_true, probs_pos)) if has_both else 0.5
    auprc = float(average_precision_score(y_true, probs_pos)) if has_both else float(y_true.mean())

    thr = val_threshold if val_threshold is not None else 0.5
    preds = (probs_pos >= thr).astype(np.int64)
    f1 = float(f1_score(y_true, preds, zero_division=0))
    ece = compute_ece(probs_pos, y_true)
    brier = compute_brier(probs_pos, y_true)
    nll = float(log_loss(y_true, probs_pos, labels=[0, 1]))

    out = {
        "auroc": auroc,
        "auprc": auprc,
        "f1": f1,
        "ece": ece,
        "brier": brier,
        "nll": nll,
        "threshold": float(thr),
    }

    if uncertainty is not None:
        _, _, aurc = compute_risk_coverage(probs_pos, uncertainty, y_true, threshold=thr)
        out["aurc"] = aurc
        out["mean_uncertainty"] = float(np.mean(uncertainty))
    return out


def retrieval_recall_and_ndcg(
    retrieved_ids: List[List[str]],
    relevant_ids: List[set],
    k: int = 8,
) -> Dict[str, float]:
    recalls, ndcgs = [], []
    for ret, rel in zip(retrieved_ids, relevant_ids):
        if not rel:
            continue
        top_r = ret[:k]
        hits = [1.0 if rid in rel else 0.0 for rid in top_r]
        recalls.append(sum(hits) / float(len(rel)))
        dcg = sum(h / np.log2(idx + 2) for idx, h in enumerate(hits))
        ideal_hits = min(len(rel), k)
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(ideal_hits))
        ndcgs.append(dcg / max(1e-8, idcg))
    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def bootstrap_ci(
    values_fn: Callable[[np.ndarray], float],
    n_samples: int,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute point estimate and (1 - alpha) bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n_samples)
    point = float(values_fn(all_idx))
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(all_idx, size=n_samples, replace=True)
        try:
            boots.append(float(values_fn(idx)))
        except Exception:
            continue
    if not boots:
        return point, point, point
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return point, lo, hi
