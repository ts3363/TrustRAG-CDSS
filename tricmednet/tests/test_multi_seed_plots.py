"""Unit test for multi-seed benchmark aggregation, Markdown/LaTeX tables, and 300 DPI PNG plots."""

import json
import math
from tricmednet.eval.multi_seed_benchmark import run_multi_seed_benchmark


def test_multi_seed_tables_and_plots_generation(tmp_path):
    summary = run_multi_seed_benchmark(
        seeds=[42, 43],
        n_stays=80,
        epochs=1,
        batch_size=32,
        device_str="cpu",
        out_dir=tmp_path,
    )

    for fname in [
        "multi_seed_results.json",
        "tables.md",
        "tables.tex",
        "fig1_risk_coverage.png",
        "fig2_missingness_robustness.png",
        "fig3_calibration_and_ablations.png",
        "fig4_decision_curve_and_voi.png",
    ]:
        fpath = tmp_path / fname
        assert fpath.exists(), f"Missing output file: {fname}"
        assert fpath.stat().st_size > 0, f"Empty output file: {fname}"

    with open(tmp_path / "multi_seed_results.json", "r", encoding="utf-8") as f:
        loaded = json.load(f)

    assert loaded["seeds"] == [42, 43]
    tm_auroc = loaded["models"]["TriC-MedNet"]["test"]["auroc"]["mean"]
    assert not math.isnan(tm_auroc) and 0.0 <= tm_auroc <= 1.0
