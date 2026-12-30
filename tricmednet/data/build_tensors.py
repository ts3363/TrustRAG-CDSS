"""Build normalized PyTorch time-series tensors (x, m, delta, s, y) with zero leakage."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch

from tricmednet.data.harmonize import (
    FEATURE_INDEX,
    FEATURE_SPECS,
    NUM_FEATURES,
    compute_ckd_epi_egfr,
)


def compute_delta_matrix(m: np.ndarray) -> np.ndarray:
    """
    Compute exact hours since last observation delta [N, T, D] or [T, D].
    Rule:
      delta[..., 0, :] = 0.0
      for t >= 1:
        delta[..., t, d] = 1.0 if m[..., t-1, d] == 1 else delta[..., t-1, d] + 1.0
    """
    squeeze = False
    if m.ndim == 2:
        m = m[None, :, :]
        squeeze = True

    N, T, D = m.shape
    delta = np.zeros((N, T, D), dtype=np.float32)
    for t in range(1, T):
        obs_prev = m[:, t - 1, :] > 0.5
        delta[:, t, :] = np.where(obs_prev, 1.0, delta[:, t - 1, :] + 1.0)

    return delta[0] if squeeze else delta


def build_raw_tensors(
    stays_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    medications: Optional[Dict[str, List[str]]] = None,
    T: int = 48,
) -> Dict[str, object]:
    """
    Pivot hourly DataFrame into raw (unnormalized) tensors:
      x_raw: [N, T, D] (0 where unobserved)
      m:     [N, T, D] (1 where observed)
      delta: [N, T, D]
      s_raw: [N, 4]    ([age, is_female, emergency_admit, baseline_egfr])
      y:     [N]
      raw_last: [N, D] (NaN if feature never observed in 0..T-1)
    """
    N = len(stays_df)
    D = NUM_FEATURES
    stay_ids = stays_df["stay_id"].tolist()
    stay_to_idx = {sid: i for i, sid in enumerate(stay_ids)}

    x_raw = np.zeros((N, T, D), dtype=np.float32)
    m = np.zeros((N, T, D), dtype=np.float32)

    if not hourly_df.empty:
        valid = hourly_df[
            (hourly_df["stay_id"].isin(stay_to_idx))
            & (hourly_df["hour"] >= 0)
            & (hourly_df["hour"] < T)
            & (hourly_df["feature"].isin(FEATURE_INDEX))
        ]
        for row in valid.itertuples(index=False):
            i = stay_to_idx[row.stay_id]
            t = int(row.hour)
            d = FEATURE_INDEX[row.feature]
            x_raw[i, t, d] = float(row.value)
            m[i, t, d] = 1.0

    delta = compute_delta_matrix(m)

    # Extract last-observed raw value per feature & stay (for rule checks and query building)
    raw_last = np.full((N, D), np.nan, dtype=np.float32)
    for i in range(N):
        for d in range(D):
            obs_ts = np.where(m[i, :, d] > 0.5)[0]
            if len(obs_ts) > 0:
                raw_last[i, d] = x_raw[i, obs_ts[-1], d]

    # Static features [N, 4]: age, is_female, emergency_admit, baseline_egfr
    creat_idx = FEATURE_INDEX["creatinine"]
    s_raw = np.zeros((N, 4), dtype=np.float32)
    for i, row in enumerate(stays_df.itertuples(index=False)):
        age = float(row.age)
        fem = float(row.is_female)
        emerg = float(getattr(row, "emergency_admit", 1))
        first_creat = np.nan
        obs_c = np.where(m[i, :, creat_idx] > 0.5)[0]
        if len(obs_c) > 0:
            first_creat = float(x_raw[i, obs_c[0], creat_idx])
        egfr = compute_ckd_epi_egfr(None if np.isnan(first_creat) else first_creat, age, bool(fem))
        s_raw[i, 0] = age
        s_raw[i, 1] = fem
        s_raw[i, 2] = emerg
        s_raw[i, 3] = egfr if egfr is not None else 75.0

    y = stays_df["y"].to_numpy(dtype=np.int64)
    patient_ids = stays_df["patient_id"].tolist()
    admit_times = (
        pd.to_datetime(stays_df["admit_time"]).astype("int64").to_numpy()
        if "admit_time" in stays_df.columns
        else np.arange(N, dtype=np.int64)
    )
    meds_list = [medications.get(sid, []) if medications else [] for sid in stay_ids]

    return {
        "x_raw": x_raw,
        "m": m,
        "delta": delta,
        "s_raw": s_raw,
        "y": y,
        "raw_last": raw_last,
        "stay_ids": stay_ids,
        "patient_ids": patient_ids,
        "admit_times": admit_times,
        "medications": meds_list,
    }


def patient_grouped_split(
    patient_ids: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split stay indices by unique patient_id so zero patients cross splits."""
    rng = np.random.default_rng(seed)
    unique_patients = sorted(set(patient_ids))
    rng.shuffle(unique_patients)

    n_p = len(unique_patients)
    n_train = max(1, int(round(n_p * train_ratio)))
    n_val = max(1, int(round(n_p * val_ratio)))
    if n_train + n_val >= n_p:
        n_train = max(1, n_p - 2)
        n_val = 1

    train_pids = set(unique_patients[:n_train])
    val_pids = set(unique_patients[n_train : n_train + n_val])
    test_pids = set(unique_patients[n_train + n_val :])

    train_idx = np.array([i for i, p in enumerate(patient_ids) if p in train_pids], dtype=np.int64)
    val_idx = np.array([i for i, p in enumerate(patient_ids) if p in val_pids], dtype=np.int64)
    test_idx = np.array([i for i, p in enumerate(patient_ids) if p in test_pids], dtype=np.int64)
    return train_idx, val_idx, test_idx


def temporal_split(
    admit_times: np.ndarray,
    cutoff_quantile: float = 0.80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chronological split on admit_times for temporal drift evaluation."""
    cutoff = np.quantile(admit_times, cutoff_quantile)
    early_idx = np.where(admit_times <= cutoff)[0]
    late_idx = np.where(admit_times > cutoff)[0]
    if len(late_idx) == 0:
        split_pt = max(1, int(len(admit_times) * cutoff_quantile))
        order = np.argsort(admit_times)
        return order[:split_pt], order[split_pt:]
    return early_idx, late_idx


def fit_normalizer(
    x_raw_train: np.ndarray,
    m_train: np.ndarray,
    s_raw_train: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Fit feature mean/std strictly on train split observed cells (m == 1)."""
    D = x_raw_train.shape[-1]
    mean_x = np.zeros(D, dtype=np.float32)
    std_x = np.ones(D, dtype=np.float32)

    for d in range(D):
        obs_vals = x_raw_train[:, :, d][m_train[:, :, d] > 0.5]
        if len(obs_vals) >= 2:
            mean_x[d] = float(np.mean(obs_vals))
            sd = float(np.std(obs_vals))
            std_x[d] = sd if sd > 1e-5 else FEATURE_SPECS[d].default_std
        else:
            mean_x[d] = FEATURE_SPECS[d].default_mean
            std_x[d] = FEATURE_SPECS[d].default_std

    mean_s = np.mean(s_raw_train, axis=0).astype(np.float32)
    std_s = np.std(s_raw_train, axis=0).astype(np.float32)
    std_s = np.where(std_s > 1e-5, std_s, 1.0).astype(np.float32)
    # Keep binary static features (is_female, emergency_admit) at 0/1 scale
    mean_s[1] = 0.0
    std_s[1] = 1.0
    mean_s[2] = 0.0
    std_s[2] = 1.0

    return {"mean_x": mean_x, "std_x": std_x, "mean_s": mean_s, "std_s": std_s}


def apply_normalizer(
    x_raw: np.ndarray,
    m: np.ndarray,
    s_raw: np.ndarray,
    stats: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize observed values using training statistics and zero-mask unobserved cells."""
    x_norm = ((x_raw - stats["mean_x"][None, None, :]) / stats["std_x"][None, None, :]) * m
    s_norm = (s_raw - stats["mean_s"][None, :]) / stats["std_s"][None, :]
    return x_norm.astype(np.float32), s_norm.astype(np.float32)


def subset_bundle(
    raw_bundle: Dict[str, object],
    indices: np.ndarray,
    stats: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """Slice raw bundle by indices and return normalized torch tensors + metadata."""
    x_raw_sub = raw_bundle["x_raw"][indices]
    m_sub = raw_bundle["m"][indices]
    delta_sub = raw_bundle["delta"][indices]
    s_raw_sub = raw_bundle["s_raw"][indices]
    x_norm, s_norm = apply_normalizer(x_raw_sub, m_sub, s_raw_sub, stats)

    return {
        "x": torch.from_numpy(x_norm),
        "m": torch.from_numpy(m_sub.astype(np.float32)),
        "delta": torch.from_numpy(delta_sub.astype(np.float32)),
        "s": torch.from_numpy(s_norm),
        "y": torch.from_numpy(raw_bundle["y"][indices].astype(np.int64)),
        "raw_last": raw_bundle["raw_last"][indices],
        "s_raw": s_raw_sub,
        "stay_ids": [raw_bundle["stay_ids"][i] for i in indices],
        "patient_ids": [raw_bundle["patient_ids"][i] for i in indices],
        "medications": [raw_bundle["medications"][i] for i in indices],
    }


def prepare_splits_from_dataframes(
    mimic_stays: pd.DataFrame,
    mimic_hourly: pd.DataFrame,
    mimic_meds: Dict[str, List[str]],
    eicu_stays: Optional[pd.DataFrame] = None,
    eicu_hourly: Optional[pd.DataFrame] = None,
    eicu_meds: Optional[Dict[str, List[str]]] = None,
    T: int = 48,
    seed: int = 42,
    save_dir: Optional[str | Path] = None,
) -> Dict[str, object]:
    """
    Full tensor build pipeline:
      1) Build raw tensors for MIMIC
      2) Patient-ID grouped train/val/test split
      3) Fit normalization strictly on train split
      4) Build temporal split + external eICU test split (normalized with MIMIC train stats)
    """
    raw_mimic = build_raw_tensors(mimic_stays, mimic_hourly, mimic_meds, T=T)
    train_idx, val_idx, test_idx = patient_grouped_split(
        raw_mimic["patient_ids"], train_ratio=0.70, val_ratio=0.15, seed=seed
    )
    _, temporal_test_idx = temporal_split(raw_mimic["admit_times"], cutoff_quantile=0.80)

    stats = fit_normalizer(
        raw_mimic["x_raw"][train_idx],
        raw_mimic["m"][train_idx],
        raw_mimic["s_raw"][train_idx],
    )

    # Empirical feature ordering rates on MIMIC train
    mimic_ordering = raw_mimic["m"][train_idx].mean(axis=(0, 1)).astype(np.float32)

    result: Dict[str, object] = {
        "train": subset_bundle(raw_mimic, train_idx, stats),
        "val": subset_bundle(raw_mimic, val_idx, stats),
        "test": subset_bundle(raw_mimic, test_idx, stats),
        "temporal_test": subset_bundle(raw_mimic, temporal_test_idx, stats),
        "stats": stats,
        "mimic_ordering_rates": mimic_ordering,
    }

    if eicu_stays is not None and eicu_hourly is not None:
        raw_eicu = build_raw_tensors(eicu_stays, eicu_hourly, eicu_meds or {}, T=T)
        eicu_idx = np.arange(len(eicu_stays), dtype=np.int64)
        result["eicu_test"] = subset_bundle(raw_eicu, eicu_idx, stats)
        result["eicu_ordering_rates"] = raw_eicu["m"].mean(axis=(0, 1)).astype(np.float32)

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for split_name in ["train", "val", "test", "temporal_test", "eicu_test"]:
            if split_name in result:
                torch.save(result[split_name], out_dir / f"{split_name}.pt")
        torch.save(
            {
                "stats": stats,
                "mimic_ordering_rates": result["mimic_ordering_rates"],
                "eicu_ordering_rates": result.get("eicu_ordering_rates"),
            },
            out_dir / "meta.pt",
        )

    return result


def load_prepared_splits(data_dir: str | Path) -> Dict[str, object]:
    """
    Load pre-built `.pt` splits (`train.pt`, `val.pt`, `test.pt`, `temporal_test.pt`,
    optional `eicu_test.pt`, and `meta.pt`) generated by `prepare_physionet.py`.
    """
    d_path = Path(data_dir)
    if not (d_path / "train.pt").exists() or not (d_path / "meta.pt").exists():
        raise FileNotFoundError(
            f"Prepared splits not found in {d_path}. Run `python -m tricmednet.data.prepare_physionet` first."
        )
    result: Dict[str, object] = {}
    for split_name in ["train", "val", "test", "temporal_test", "eicu_test"]:
        f_p = d_path / f"{split_name}.pt"
        if f_p.exists():
            result[split_name] = torch.load(f_p, map_location="cpu", weights_only=False)
    meta = torch.load(d_path / "meta.pt", map_location="cpu", weights_only=False)
    result["stats"] = meta["stats"]
    result["mimic_ordering_rates"] = meta["mimic_ordering_rates"]
    if meta.get("eicu_ordering_rates") is not None:
        result["eicu_ordering_rates"] = meta["eicu_ordering_rates"]
    else:
        # Fallback to test ordering rates when eICU external cohort wasn't provided
        result["eicu_ordering_rates"] = result["mimic_ordering_rates"]
    if "eicu_test" not in result and "test" in result:
        result["eicu_test"] = result["test"]
    return result
