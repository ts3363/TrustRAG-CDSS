"""Canonical 40-feature ICU schema, unit conversions, lab panels, and CKD-EPI eGFR."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    panel: str
    low: float
    high: float
    default_mean: float
    default_std: float
    base_obs_rate: float


# Exact 40 canonical ICU vitals and laboratory features (D = 40)
FEATURE_SPECS: List[FeatureSpec] = [
    # Vitals (9)
    FeatureSpec("hr", "bpm", "vitals", 20.0, 240.0, 86.0, 18.0, 0.92),
    FeatureSpec("map", "mmHg", "vitals", 25.0, 180.0, 78.0, 14.0, 0.90),
    FeatureSpec("sbp", "mmHg", "vitals", 40.0, 260.0, 118.0, 22.0, 0.88),
    FeatureSpec("dbp", "mmHg", "vitals", 20.0, 160.0, 65.0, 13.0, 0.88),
    FeatureSpec("rr", "/min", "vitals", 4.0, 60.0, 19.0, 5.0, 0.90),
    FeatureSpec("spo2", "%", "vitals", 50.0, 100.0, 96.5, 3.2, 0.92),
    FeatureSpec("temp", "C", "vitals", 30.0, 43.0, 36.9, 0.7, 0.60),
    FeatureSpec("gcs", "score", "vitals", 3.0, 15.0, 13.5, 2.8, 0.55),
    FeatureSpec("urine_output", "mL/h", "renal", 0.0, 2000.0, 65.0, 45.0, 0.50),
    # ABG / Respiratory (4)
    FeatureSpec("fio2", "%", "abg", 21.0, 100.0, 40.0, 18.0, 0.35),
    FeatureSpec("pao2", "mmHg", "abg", 25.0, 550.0, 105.0, 45.0, 0.25),
    FeatureSpec("paco2", "mmHg", "abg", 12.0, 120.0, 40.0, 9.0, 0.25),
    FeatureSpec("ph", "unit", "abg", 6.8, 7.8, 7.38, 0.07, 0.28),
    # BMP / Renal (9)
    FeatureSpec("creatinine", "mg/dL", "bmp", 0.2, 18.0, 1.3, 1.0, 0.22),
    FeatureSpec("bun", "mg/dL", "bmp", 2.0, 180.0, 24.0, 16.0, 0.22),
    FeatureSpec("potassium", "mmol/L", "bmp", 2.0, 8.5, 4.2, 0.65, 0.26),
    FeatureSpec("sodium", "mmol/L", "bmp", 110.0, 175.0, 139.0, 4.8, 0.25),
    FeatureSpec("chloride", "mmol/L", "bmp", 70.0, 140.0, 104.0, 5.2, 0.22),
    FeatureSpec("bicarbonate", "mmol/L", "bmp", 5.0, 50.0, 24.0, 4.2, 0.22),
    FeatureSpec("calcium", "mg/dL", "bmp", 4.0, 16.0, 8.6, 0.8, 0.18),
    FeatureSpec("magnesium", "mg/dL", "bmp", 0.5, 6.0, 2.0, 0.35, 0.16),
    FeatureSpec("phosphate", "mg/dL", "bmp", 0.5, 14.0, 3.5, 1.1, 0.15),
    # Lactate & Glucose (2)
    FeatureSpec("lactate", "mmol/L", "abg", 0.3, 25.0, 2.0, 1.5, 0.20),
    FeatureSpec("glucose", "mg/dL", "bmp", 20.0, 800.0, 138.0, 48.0, 0.32),
    # CBC (4)
    FeatureSpec("wbc", "10^9/L", "cbc", 0.2, 120.0, 11.0, 5.2, 0.20),
    FeatureSpec("hemoglobin", "g/dL", "cbc", 3.0, 22.0, 10.8, 2.1, 0.22),
    FeatureSpec("hematocrit", "%", "cbc", 10.0, 65.0, 32.5, 6.0, 0.22),
    FeatureSpec("platelets", "10^9/L", "cbc", 5.0, 1200.0, 210.0, 95.0, 0.20),
    # LFT (4)
    FeatureSpec("bilirubin_total", "mg/dL", "lft", 0.1, 40.0, 1.1, 1.8, 0.12),
    FeatureSpec("alt", "U/L", "lft", 2.0, 5000.0, 45.0, 90.0, 0.12),
    FeatureSpec("ast", "U/L", "lft", 2.0, 5000.0, 55.0, 110.0, 0.12),
    FeatureSpec("albumin", "g/dL", "lft", 1.0, 6.0, 3.2, 0.6, 0.12),
    # Coagulation (2)
    FeatureSpec("inr", "ratio", "coag", 0.7, 12.0, 1.3, 0.55, 0.15),
    FeatureSpec("ptt", "sec", "coag", 15.0, 180.0, 34.0, 14.0, 0.15),
    # Cardiac & Inflammatory / Specialty (6)
    FeatureSpec("troponin", "ng/mL", "cardiac", 0.0, 50.0, 0.25, 1.2, 0.10),
    FeatureSpec("bnp", "pg/mL", "cardiac", 5.0, 35000.0, 420.0, 700.0, 0.08),
    FeatureSpec("crp", "mg/L", "cardiac", 0.1, 400.0, 45.0, 55.0, 0.08),
    FeatureSpec("weight", "kg", "vitals", 30.0, 250.0, 79.0, 18.0, 0.18),
    FeatureSpec("lvef", "%", "cardiac", 10.0, 80.0, 50.0, 13.0, 0.06),
    FeatureSpec("hba1c", "%", "renal", 3.5, 18.0, 6.4, 1.5, 0.05),
]

FEATURE_NAMES: List[str] = [f.name for f in FEATURE_SPECS]
FEATURE_INDEX: Dict[str, int] = {f.name: i for i, f in enumerate(FEATURE_SPECS)}
NUM_FEATURES: int = len(FEATURE_SPECS)

LAB_PANELS: Dict[str, List[int]] = {}
for idx, spec in enumerate(FEATURE_SPECS):
    LAB_PANELS.setdefault(spec.panel, []).append(idx)

# Static feature names (S = 4)
STATIC_NAMES: List[str] = ["age", "is_female", "emergency_admit", "baseline_egfr"]

# Harmonization name aliases from MIMIC-IV / eICU raw labels -> canonical names
MIMIC_NAME_MAP: Dict[str, str] = {
    "heart rate": "hr",
    "arterial blood pressure mean": "map",
    "non invasive blood pressure mean": "map",
    "arterial blood pressure systolic": "sbp",
    "non invasive blood pressure systolic": "sbp",
    "arterial blood pressure diastolic": "dbp",
    "non invasive blood pressure diastolic": "dbp",
    "respiratory rate": "rr",
    "o2 saturation pulseoxymetry": "spo2",
    "temperature fahrenheit": "temp",
    "temperature celsius": "temp",
    "gcs total": "gcs",
    "inspired o2 fraction": "fio2",
    "po2": "pao2",
    "pco2": "paco2",
    "ph": "ph",
    "creatinine": "creatinine",
    "urea nitrogen": "bun",
    "potassium": "potassium",
    "sodium": "sodium",
    "chloride": "chloride",
    "bicarbonate": "bicarbonate",
    "calcium, total": "calcium",
    "magnesium": "magnesium",
    "phosphate": "phosphate",
    "lactate": "lactate",
    "white blood cells": "wbc",
    "hemoglobin": "hemoglobin",
    "hematocrit": "hematocrit",
    "platelet count": "platelets",
    "bilirubin, total": "bilirubin_total",
    "alanine aminotransferase (alt)": "alt",
    "aspartate aminotransferase (ast)": "ast",
    "albumin": "albumin",
    "glucose": "glucose",
    "inr(pt)": "inr",
    "ptt": "ptt",
    "troponin t": "troponin",
    "ntprobnp": "bnp",
    "c-reactive protein": "crp",
    "urine output": "urine_output",
    "admission weight (kg)": "weight",
}

EICU_NAME_MAP: Dict[str, str] = {
    "heartrate": "hr",
    "systemicmean": "map",
    "nibp_mean": "map",
    "systemicsystolic": "sbp",
    "nibp_systolic": "sbp",
    "systemicdiastolic": "dbp",
    "nibp_diastolic": "dbp",
    "respiration": "rr",
    "sao2": "spo2",
    "temperature": "temp",
    "gcs": "gcs",
    "fio2": "fio2",
    "pao2": "pao2",
    "paco2": "paco2",
    "ph": "ph",
    "creatinine": "creatinine",
    "bun": "bun",
    "potassium": "potassium",
    "sodium": "sodium",
    "chloride": "chloride",
    "hco3": "bicarbonate",
    "calcium": "calcium",
    "magnesium": "magnesium",
    "phosphate": "phosphate",
    "lactate": "lactate",
    "wbc x 1000": "wbc",
    "hgb": "hemoglobin",
    "hct": "hematocrit",
    "platelets x 1000": "platelets",
    "total bilirubin": "bilirubin_total",
    "alt (sgpt)": "alt",
    "ast (sgot)": "ast",
    "albumin": "albumin",
    "bedside glucose": "glucose",
    "glucose": "glucose",
    "pt - inr": "inr",
    "ptt": "ptt",
    "troponin - i": "troponin",
    "bnp": "bnp",
    "crp": "crp",
    "urineoutput": "urine_output",
    "admissionweight": "weight",
}


def convert_unit(feature: str, value: float, raw_unit: Optional[str] = None) -> float:
    """Convert raw MIMIC-IV / eICU measurements to canonical units."""
    val = float(value)
    u = "" if raw_unit is None else str(raw_unit).strip().lower()
    if feature == "temp" and ("f" in u or val > 45.0):
        return (val - 32.0) * 5.0 / 9.0
    if feature == "fio2" and val <= 1.0:
        return val * 100.0
    if feature == "creatinine" and "umol" in u:
        return val / 88.4
    if feature == "glucose" and "mmol" in u:
        return val * 18.016
    if feature == "bilirubin_total" and "umol" in u:
        return val / 17.1
    return val


def clip_to_physiological_bounds(feature: str, value: float) -> Optional[float]:
    """Return clipped/validated value or None if wildly implausible."""
    idx = FEATURE_INDEX.get(feature)
    if idx is None or pd.isna(value):
        return None
    spec = FEATURE_SPECS[idx]
    val = float(value)
    if val < spec.low * 0.5 or val > spec.high * 1.5:
        return None
    return float(np.clip(val, spec.low, spec.high))


def compute_ckd_epi_egfr(
    creatinine_mg_dl: Optional[float],
    age: Optional[float],
    is_female: bool = False,
) -> Optional[float]:
    """
    2021 CKD-EPI race-free eGFR formula (mL/min/1.73 m^2).
    Returns None if creatinine or age is missing/non-positive.
    """
    if creatinine_mg_dl is None or age is None:
        return None
    scr = float(creatinine_mg_dl)
    age_val = float(age)
    if scr <= 0 or age_val <= 0:
        return None

    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0

    ratio = scr / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age_val) * sex_factor
    return round(float(egfr), 2)


def harmonize_dataframe(df: pd.DataFrame, source: str = "mimic") -> pd.DataFrame:
    """
    Map raw chart/lab events into canonical columns:
    ['stay_id', 'hour', 'feature', 'value'].
    Enforces strict leakage guard: 0 <= hour < 48.
    """
    if df.empty:
        return pd.DataFrame(columns=["stay_id", "hour", "feature", "value"])

    name_map = MIMIC_NAME_MAP if source.lower() == "mimic" else EICU_NAME_MAP
    out = df.copy()
    out["raw_lower"] = out["raw_name"].astype(str).str.strip().str.lower()
    out["feature"] = out["raw_lower"].map(lambda s: name_map.get(s, s))
    out = out[out["feature"].isin(FEATURE_INDEX)].copy()

    # Strict 48-hour leakage filter
    out = out[(out["hour"] >= 0) & (out["hour"] < 48)].copy()

    raw_units = out["unit"].tolist() if "unit" in out.columns else [None] * len(out)
    converted = [
        clip_to_physiological_bounds(f, convert_unit(f, v, u))
        for f, v, u in zip(out["feature"], out["value"], raw_units)
    ]
    out["value"] = converted
    out = out.dropna(subset=["value"])
    return out[["stay_id", "hour", "feature", "value"]]
