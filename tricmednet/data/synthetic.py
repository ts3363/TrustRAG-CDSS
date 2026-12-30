"""Physiologically grounded synthetic ICU cohort generator (MIMIC-like + shifted eICU-like)."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from tricmednet.data.harmonize import FEATURE_SPECS, FEATURE_INDEX, LAB_PANELS, NUM_FEATURES


COMMON_ICU_MEDS = [
    "furosemide",
    "lisinopril",
    "metoprolol",
    "metformin",
    "norepinephrine",
    "spironolactone",
    "vancomycin",
    "piperacillin-tazobactam",
    "heparin",
    "insulin",
]


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def generate_synthetic_icu_cohort(
    n_stays: int = 300,
    horizon_hours: int = 48,
    seed: int = 42,
    hospital_style: str = "mimic",
    obs_scale: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, List[str]], np.ndarray]:
    """
    Generate realistic multivariate ICU time-series stays with:
    - Latent patient severity trajectory (worsening shock/AKI/HF vs. recovery)
    - Correlated panel-level missingness (BMP, CBC, ABG, LFT, Cardiac panels)
    - Different lab-ordering profiles between 'mimic' and 'eicu'
    - Active <=48h medications & allergies metadata
    Returns: (stays_df, hourly_df, medications_dict, feature_ordering_rates [D])
    """
    rng = np.random.default_rng(seed)

    n_patients = max(1, int(n_stays * 0.85))
    patient_ids = [f"{hospital_style}_P{rng.integers(0, n_patients):05d}" for _ in range(n_stays)]
    stay_ids = [f"{hospital_style}_S{i:06d}" for i in range(n_stays)]

    ages = np.clip(rng.normal(64.0, 15.0, size=n_stays), 19, 95).round(1)
    is_female = rng.integers(0, 2, size=n_stays)
    emergency_admit = (rng.random(n_stays) < (0.78 if hospital_style == "mimic" else 0.70)).astype(int)
    los_hours = np.clip(rng.gamma(3.0, 28.0, size=n_stays) + 24.0, 24.0, 360.0).round(1)
    admit_times = rng.permutation(pd.date_range("2022-01-01", periods=n_stays, freq="6h").to_numpy())

    # True latent acuity profile & clinical phenotypes
    latent_severity = rng.normal(0.0, 1.0, size=n_stays)
    has_hf = rng.random(n_stays) < 0.28
    has_aki = rng.random(n_stays) < 0.25
    has_sepsis = rng.random(n_stays) < 0.22
    has_diabetes = rng.random(n_stays) < 0.30

    # Hospital-specific ordering profile shift for cross-hospital and L_inv testing
    panel_mult = {
        "vitals": 1.0 * obs_scale,
        "bmp": (1.0 if hospital_style == "mimic" else 0.72) * obs_scale,
        "cbc": (1.0 if hospital_style == "mimic" else 0.78) * obs_scale,
        "abg": (1.0 if hospital_style == "mimic" else 0.65) * obs_scale,
        "lft": (1.0 if hospital_style == "mimic" else 0.60) * obs_scale,
        "coag": (1.0 if hospital_style == "mimic" else 0.70) * obs_scale,
        "cardiac": (1.0 if hospital_style == "mimic" else 0.80) * obs_scale,
        "renal": (1.0 if hospital_style == "mimic" else 0.75) * obs_scale,
    }

    records: List[dict] = []
    medications: Dict[str, List[str]] = {}
    y_labels = np.zeros(n_stays, dtype=np.int64)
    obs_counts = np.zeros(NUM_FEATURES, dtype=np.float64)
    total_cells = n_stays * horizon_hours

    for i in range(n_stays):
        sid = stay_ids[i]
        sev = latent_severity[i]
        # Temporal drift: deteriorating vs stabilizing patients
        slope = rng.normal(0.015 * sev, 0.015)

        # Patient baseline offsets
        base = np.array([spec.default_mean for spec in FEATURE_SPECS], dtype=np.float64)
        stds = np.array([spec.default_std for spec in FEATURE_SPECS], dtype=np.float64)

        # Apply phenotype & severity shifts
        base[FEATURE_INDEX["hr"]] += 12.0 * max(0.0, sev) + (14.0 if has_sepsis[i] else 0.0)
        base[FEATURE_INDEX["map"]] -= 9.0 * sev + (10.0 if has_sepsis[i] else 0.0)
        base[FEATURE_INDEX["sbp"]] -= 14.0 * sev
        base[FEATURE_INDEX["rr"]] += 3.5 * max(0.0, sev) + (4.0 if has_sepsis[i] else 0.0)
        base[FEATURE_INDEX["spo2"]] -= 2.5 * max(0.0, sev)
        base[FEATURE_INDEX["gcs"]] -= 2.4 * max(0.0, sev)
        base[FEATURE_INDEX["lactate"]] += 1.6 * max(0.0, sev) + (1.8 if has_sepsis[i] else 0.0)
        base[FEATURE_INDEX["creatinine"]] += (1.9 if has_aki[i] else 0.0) + 0.5 * max(0.0, sev)
        base[FEATURE_INDEX["bun"]] += (22.0 if has_aki[i] else 0.0) + 6.0 * max(0.0, sev)
        base[FEATURE_INDEX["potassium"]] += (1.1 if has_aki[i] else 0.0) + 0.25 * max(0.0, sev)
        base[FEATURE_INDEX["urine_output"]] -= (35.0 if has_aki[i] else 0.0)
        base[FEATURE_INDEX["lvef"]] -= (20.0 if has_hf[i] else 0.0)
        base[FEATURE_INDEX["bnp"]] += (900.0 if has_hf[i] else 0.0)
        base[FEATURE_INDEX["wbc"]] += (6.5 if has_sepsis[i] else 0.0)
        base[FEATURE_INDEX["glucose"]] += (75.0 if has_diabetes[i] else 0.0)
        base[FEATURE_INDEX["hba1c"]] += (1.8 if has_diabetes[i] else 0.0)

        # Determine active <=48h medications
        meds = []
        if has_hf[i]:
            meds.extend(["furosemide", "lisinopril" if not has_aki[i] else "metoprolol"])
        if has_diabetes[i]:
            meds.append("metformin" if not has_aki[i] else "insulin")
        if has_sepsis[i]:
            meds.extend(["vancomycin", "norepinephrine"])
        if rng.random() < 0.25:
            meds.append(str(rng.choice(COMMON_ICU_MEDS)))
        medications[sid] = sorted(set(meds))

        # Generate hourly measurements with correlated panel ordering & AR(1) dynamics
        state = base.copy()
        last_48_risk = []

        for t in range(horizon_hours):
            # AR(1) evolution + severity trend
            noise = rng.normal(0.0, 0.18, size=NUM_FEATURES) * stds
            state = 0.85 * state + 0.15 * base + noise
            state[FEATURE_INDEX["lactate"]] += max(0.0, slope) * 0.25
            state[FEATURE_INDEX["map"]] -= slope * 1.2
            state[FEATURE_INDEX["creatinine"]] += max(0.0, slope) * 0.06

            # Panel-level ordering decision (sicker patients get more labs — MNAR-like signal)
            acuity_boost = 1.0 + 0.25 * max(0.0, sev)
            observed_mask = np.zeros(NUM_FEATURES, dtype=bool)
            for panel_name, col_indices in LAB_PANELS.items():
                if panel_name == "vitals":
                    for idx in col_indices:
                        spec = FEATURE_SPECS[idx]
                        p_obs = np.clip(spec.base_obs_rate * panel_mult[panel_name], 0.05, 0.98)
                        if rng.random() < p_obs:
                            observed_mask[idx] = True
                else:
                    # Whole lab panel ordered on periodic intervals or acuity
                    panel_rate = float(np.mean([FEATURE_SPECS[idx].base_obs_rate for idx in col_indices]))
                    p_panel = np.clip(panel_rate * panel_mult[panel_name] * acuity_boost, 0.02, 0.85)
                    if t in (0, 6, 12, 24, 36) and rng.random() < min(0.9, p_panel * 2.0):
                        for idx in col_indices:
                            if rng.random() < 0.88:
                                observed_mask[idx] = True
                    elif rng.random() < p_panel * 0.45:
                        for idx in col_indices:
                            if rng.random() < 0.80:
                                observed_mask[idx] = True

            for idx in np.where(observed_mask)[0]:
                spec = FEATURE_SPECS[idx]
                val = float(np.clip(state[idx], spec.low, spec.high))
                records.append({
                    "stay_id": sid,
                    "hour": t,
                    "feature": spec.name,
                    "value": round(val, 3),
                })
                obs_counts[idx] += 1.0

            if t >= horizon_hours - 12:
                risk_t = (
                    0.55 * (state[FEATURE_INDEX["lactate"]] - 2.0)
                    - 0.05 * (state[FEATURE_INDEX["map"]] - 75.0)
                    - 0.22 * (state[FEATURE_INDEX["gcs"]] - 13.0)
                    + 0.35 * (state[FEATURE_INDEX["creatinine"]] - 1.2)
                    - 0.12 * (state[FEATURE_INDEX["spo2"]] - 95.0)
                )
                last_48_risk.append(risk_t)

        # Binary mortality outcome driven by physiological severity + age + trajectory
        logit = (
            -1.45
            + 0.70 * sev
            + 0.03 * (ages[i] - 65.0)
            + 0.35 * np.mean(last_48_risk)
            + (0.45 if has_sepsis[i] else 0.0)
            + (0.35 if has_aki[i] else 0.0)
            + rng.normal(0.0, 0.45)
        )
        prob = float(_sigmoid(logit))
        y_labels[i] = int(rng.random() < prob)

    stays_df = pd.DataFrame({
        "patient_id": patient_ids,
        "stay_id": stay_ids,
        "admit_time": admit_times,
        "los_hours": los_hours,
        "age": ages,
        "is_female": is_female,
        "emergency_admit": emergency_admit,
        "y": y_labels,
    })
    hourly_df = pd.DataFrame(records, columns=["stay_id", "hour", "feature", "value"])
    ordering_rates = (obs_counts / float(total_cells)).astype(np.float32)
    return stays_df, hourly_df, medications, ordering_rates
