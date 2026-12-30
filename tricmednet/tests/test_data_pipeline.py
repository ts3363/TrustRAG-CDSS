"""Unit tests for harmonization, leakage guard, delta calculation, normalization, splits, and rules."""

import numpy as np
import pandas as pd

from tricmednet.data.build_tensors import (
    compute_delta_matrix,
    fit_normalizer,
    prepare_splits_from_dataframes,
)
from tricmednet.data.extract_mimic import extract_mimic_from_tables
from tricmednet.data.harmonize import NUM_FEATURES, compute_ckd_epi_egfr, convert_unit
from tricmednet.eval.attribution_fidelity import _spearman_corr
from tricmednet.safety.ddi_checker import PharmacovigilanceVerifier, normalize_allergy_name, normalize_drug_name
from tricmednet.data.rules.make_pairs import (
    LABEL_CONTRADICTS,
    LABEL_NOT_APPLICABLE,
    LABEL_SUPPORTS,
    build_patient_feature_dict,
    label_patient_passages,
    load_rules,
)
from tricmednet.data.synthetic import generate_synthetic_icu_cohort


def test_delta_matrix_exact_formula():
    # m: [T=5, D=2]
    m = np.array(
        [
            [1, 0],
            [0, 0],
            [1, 1],
            [0, 0],
            [0, 1],
        ],
        dtype=np.float32,
    )
    delta = compute_delta_matrix(m)
    expected = np.array(
        [
            [0, 0],
            [1, 1],
            [2, 2],
            [1, 1],
            [2, 2],
        ],
        dtype=np.float32,
    )
    assert np.allclose(delta, expected)


def test_leakage_guard_drops_post_48h_and_pediatric():
    stays = pd.DataFrame({
        "patient_id": ["P1", "P2", "P3"],
        "stay_id": ["S1", "S2", "S3"],
        "age": [60, 16, 55],
        "los_hours": [50.0, 40.0, 12.0],  # S2 < 18, S3 < 24h
        "is_female": [0, 1, 0],
        "emergency_admit": [1, 1, 1],
        "y": [0, 0, 1],
    })
    events = pd.DataFrame({
        "stay_id": ["S1", "S1", "S2", "S3"],
        "hour": [5, 52, 5, 5],  # hour=52 must be dropped
        "raw_name": ["Heart Rate", "Heart Rate", "Heart Rate", "Heart Rate"],
        "value": [88.0, 140.0, 90.0, 95.0],
    })
    cohort, hourly, _ = extract_mimic_from_tables(stays, events)
    assert cohort["stay_id"].tolist() == ["S1"]
    assert hourly["hour"].tolist() == [5]


def test_patient_grouped_split_and_train_only_normalization():
    stays, hourly, meds, _ = generate_synthetic_icu_cohort(n_stays=80, seed=7)
    splits = prepare_splits_from_dataframes(stays, hourly, meds, T=48, seed=7)

    train_p = set(splits["train"]["patient_ids"])
    val_p = set(splits["val"]["patient_ids"])
    test_p = set(splits["test"]["patient_ids"])
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)

    tr = splits["train"]
    assert tr["x"].shape[1:] == (48, NUM_FEATURES)
    assert tr["m"].shape == tr["x"].shape
    assert tr["delta"].shape == tr["x"].shape
    # Unobserved entries must be exactly zero after normalization
    assert float((tr["x"] * (1.0 - tr["m"])).abs().max().item()) == 0.0


def test_ckd_epi_egfr_and_rule_labels_and_heldout_split():
    egfr_f = compute_ckd_epi_egfr(creatinine_mg_dl=2.5, age=70, is_female=True)
    egfr_m = compute_ckd_epi_egfr(creatinine_mg_dl=0.9, age=35, is_female=False)
    assert egfr_f is not None and egfr_f < 30.0
    assert egfr_m is not None and egfr_m > 90.0

    rules = load_rules()
    heldout = [r for r in rules if r.get("split") == "heldout_test"]
    train_r = [r for r in rules if r.get("split") == "train"]
    assert len(train_r) >= 20
    assert len(heldout) >= 5

    # Patient with HFrEF (LVEF=30) AND eGFR < 30 (creatinine=3.0 -> triggers conflict between HF-01 recommend ACEi vs HF-07 avoid ACEi)
    raw_last = np.full(NUM_FEATURES, np.nan, dtype=np.float32)
    from tricmednet.data.harmonize import FEATURE_INDEX
    raw_last[FEATURE_INDEX["lvef"]] = 30.0
    raw_last[FEATURE_INDEX["creatinine"]] = 3.0
    # Leave potassium NaN to test unknown handling for K-01/K-02
    s_raw = np.array([70.0, 0.0, 1.0, 22.0], dtype=np.float32)
    pfeats = build_patient_feature_dict(raw_last, s_raw)

    by_id = {r["id"]: r for r in rules}
    subset = [by_id["HF-01"], by_id["HF-07"], by_id["K-01"]]
    app_lbl, unk_msk, conf_mat = label_patient_passages(subset, pfeats)
    assert app_lbl[0] == LABEL_SUPPORTS
    assert app_lbl[1] == LABEL_CONTRADICTS
    assert unk_msk[2] == 1.0 and app_lbl[2] == LABEL_NOT_APPLICABLE
    assert conf_mat[0, 1] == 1.0 and conf_mat[1, 0] == 1.0
    assert conf_mat[0, 0] == 0.0


def test_unit_conversion_without_raw_unit_and_spearman_ties():
    # eICU omits unit strings: Fahrenheit (>45) and fractional FiO2 (<=1.0) must still convert
    assert abs(convert_unit("temp", 98.6, None) - 37.0) < 0.05
    assert abs(convert_unit("fio2", 0.4, None) - 40.0) < 1e-6

    # Spearman correlation with tied zeros should not fabricate arbitrary rank order
    assert _spearman_corr(np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.1, 0.2, 0.3, 0.4])) == 0.0
    assert abs(_spearman_corr(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0])) - 1.0) < 1e-6


def test_pharmacovigilance_normalizes_dosages_compounds_and_allergies():
    assert normalize_drug_name("Lisinopril 10mg daily") == "lisinopril"
    assert normalize_drug_name("Piperacillin Tazobactam 4.5g IV") == "piperacillin-tazobactam"
    assert normalize_allergy_name("Aspirin (causes rash)") == "aspirin"
    assert normalize_allergy_name("NSAIDs") == "nsaid"

    verifier = PharmacovigilanceVerifier()
    audit = verifier.audit(
        proposed_meds=["Piperacillin Tazobactam 4.5g IV", "Ibuprofen 400mg"],
        active_meds=["Vancomycin 1g IV"],
        allergies=["Penicillin", "NSAIDs"],
    )
    assert audit["safe"] is False
    types = {a["type"] for a in audit["alerts"]}
    assert "DDI" in types
    assert "Allergy" in types
