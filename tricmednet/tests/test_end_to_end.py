"""End-to-end smoke test running baselines + all TriC-MedNet stages + calibration + eval + safety."""

import math
from tricmednet.eval.run_eval import run_full_pipeline


def test_end_to_end_tricmednet_pipeline():
    report = run_full_pipeline(
        n_stays=120,
        epochs=2,
        batch_size=32,
        device_str="cpu",
        seed=42,
        run_ablations=False,
        save_report_path=None,
    )

    for b_name in ("GRU-D", "LSTM", "Transformer"):
        assert b_name in report["baselines"]
        assert not math.isnan(report["baselines"][b_name]["test"]["auroc"])

    tm = report["tricmednet"]["mimic_test"]
    assert 0.0 <= tm["auroc"] <= 1.0
    assert 0.0 <= tm["ece"] <= 1.0
    assert 0.0 <= tm["brier"] <= 1.0
    assert 0.0 <= tm["aurc"] <= 1.0

    cov = report["tricmednet"]["conformal_coverage"]
    assert 0.0 <= cov["conformal_coverage"] <= 1.0
    assert "clean" in report["tricmednet"]["staleness_and_poisoning"]
    assert "mcar" in report["tricmednet"]["missingness_robustness"]
    assert "Pharmacovigilance Audit" in report["tricmednet"]["sample_safety_explanation"]
