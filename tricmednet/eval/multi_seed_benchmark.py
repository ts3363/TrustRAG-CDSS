"""Multi-seed (5-seed) TriC-MedNet benchmark, Markdown/LaTeX tables, and publication plots."""

import argparse
import json
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from tricmednet.configs import load_all_configs
from tricmednet.data.build_tensors import load_prepared_splits, prepare_splits_from_dataframes
from tricmednet.data.dataset import TriCMedNetDataset
from tricmednet.data.synthetic import generate_synthetic_icu_cohort
from tricmednet.eval.attribution_fidelity import evaluate_attribution_fidelity
from tricmednet.eval.baselines.models import (
    GRUD,
    LSTMBaseline,
    TransformerBaseline,
    train_and_eval_baseline,
)
from tricmednet.eval.decision_curve import compute_decision_curve, evaluate_voi_acquisition
from tricmednet.eval.metrics import (
    compute_classification_metrics,
    compute_risk_coverage,
    find_optimal_f1_threshold,
)
from tricmednet.eval.robustness import evaluate_missingness_robustness
from tricmednet.eval.run_eval import _build_tricmednet, evaluate_evidence_side
from tricmednet.training.calibrate import MondrianConformalCalibrator
from tricmednet.training.corruptor import AdversarialCorruptor
from tricmednet.training.curriculum import resolve_device, set_seed
from tricmednet.training.stage0a_mgssm import pretrain_mgssm
from tricmednet.training.stage0b_pcer import train_pcer_stage0b
from tricmednet.training.stage1_joint import evaluate_model, train_joint_stage1
from tricmednet.training.stage2_voi import train_voi_and_bandit_stage2


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def _fmt_ms(d: Dict[str, float], decimals: int = 3) -> str:
    return f"{d['mean']:.{decimals}f} ± {d['std']:.{decimals}f}"


def _fmt_tex(d: Dict[str, float], decimals: int = 3) -> str:
    return f"{d['mean']:.{decimals}f} $\\pm$ {d['std']:.{decimals}f}"


def _aggregate_metric_dicts(dicts: List[Dict[str, float]], keys: List[str]) -> Dict[str, Dict[str, float]]:
    return {k: _mean_std([float(d[k]) for d in dicts]) for k in keys if k in dicts[0]}


def run_multi_seed_benchmark(
    seeds: List[int] | None = None,
    n_stays: int = 300,
    epochs: int = 4,
    batch_size: int = 32,
    device_str: str = "auto",
    out_dir: str | Path = "tricmednet/eval/paper_outputs",
    data_dir: str | Path | None = None,
) -> Dict[str, object]:
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_str)
    cfgs = load_all_configs()
    cfg_data = cfgs["data"]
    cfg_model = cfgs["model"]

    # Reuse passage index across seeds (corpus & embeddings are deterministic)
    passage_index = None
    retriever = None
    preloaded_splits = load_prepared_splits(data_dir) if data_dir is not None else None

    per_seed_records = []
    rc_curves: Dict[str, List[np.ndarray]] = {
        "GRU-D": [],
        "LSTM": [],
        "Transformer": [],
        "TriC-MedNet": [],
    }
    rc_coverages = np.linspace(0.05, 1.0, 20)
    rob_records: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        mech: {f"{r}%": [] for r in (0, 20, 40, 60)} for mech in ("mcar", "mar", "mnar")
    }
    dca_records: List[Dict[str, Dict[str, float]]] = []

    for seed in seeds:
        set_seed(seed)
        cfg_s1 = dict(cfgs["stage1"])
        cfg_s1["epochs"] = epochs
        cfg_s1["curriculum"] = dict(cfgs["stage1"]["curriculum"])
        cfg_s1["curriculum"]["warmup_epochs"] = max(1, epochs // 3)
        cfg_s1["curriculum"]["mild_epochs"] = max(1, epochs // 3)

        if preloaded_splits is not None:
            splits = preloaded_splits
        else:
            mimic_stays, mimic_hourly, mimic_meds, _ = generate_synthetic_icu_cohort(
                n_stays=n_stays, horizon_hours=48, seed=seed, hospital_style="mimic"
            )
            eicu_stays, eicu_hourly, eicu_meds, _ = generate_synthetic_icu_cohort(
                n_stays=max(80, n_stays // 3), horizon_hours=48, seed=seed + 100, hospital_style="eicu"
            )
            splits = prepare_splits_from_dataframes(
                mimic_stays, mimic_hourly, mimic_meds, eicu_stays, eicu_hourly, eicu_meds, T=48, seed=seed
            )

        if passage_index is None:
            from tricmednet.retrieval.hybrid import HybridEvidenceRetriever
            from tricmednet.retrieval.index import PassageIndex

            passage_index = PassageIndex(
                rules_path=cfg_data["paths"]["rules_file"],
                guidelines_path=cfg_data["paths"]["guidelines_file"],
                include_paraphrases=True,
                passage_len=int(cfg_model["pcer"]["passage_len"]),
                hidden_dim=int(cfg_model["pcer"]["hidden_dim"]),
                encoder_mode=str(cfg_model["pcer"]["encoder_mode"]),
            )
            retriever = HybridEvidenceRetriever(passage_index)

        train_rule_idx = np.array(
            [i for i, p in enumerate(passage_index.passages) if p.get("split", "train") == "train"],
            dtype=np.int64,
        )
        heldout_rule_idx = np.array(
            [i for i, p in enumerate(passage_index.passages) if p.get("split", "train") == "heldout_test"],
            dtype=np.int64,
        )

        k = int(cfg_data["dimensions"]["k"])
        train_ds = TriCMedNetDataset(splits["train"], passage_index, retriever, top_k=k, allowed_passage_indices=train_rule_idx)
        val_ds = TriCMedNetDataset(splits["val"], passage_index, retriever, top_k=k, allowed_passage_indices=train_rule_idx)
        test_ds = TriCMedNetDataset(splits["test"], passage_index, retriever, top_k=k)
        temp_ds = TriCMedNetDataset(splits["temporal_test"], passage_index, retriever, top_k=k)
        eicu_ds = TriCMedNetDataset(splits["eicu_test"], passage_index, retriever, top_k=k)
        heldout_ds = TriCMedNetDataset(
            splits["test"], passage_index, retriever, top_k=min(k, len(heldout_rule_idx)), allowed_passage_indices=heldout_rule_idx
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        temp_loader = DataLoader(temp_ds, batch_size=batch_size, shuffle=False)
        eicu_loader = DataLoader(eicu_ds, batch_size=batch_size, shuffle=False)
        heldout_loader = DataLoader(heldout_ds, batch_size=batch_size, shuffle=False)

        D, S = int(cfg_data["dimensions"]["D"]), int(cfg_data["dimensions"]["S"])
        baselines_seed = {}
        for b_name, b_model in [
            ("GRU-D", GRUD(n_features=D, n_static=S, hidden_dim=128)),
            ("LSTM", LSTMBaseline(n_features=D, n_static=S, hidden_dim=128)),
            ("Transformer", TransformerBaseline(n_features=D, n_static=S, d_model=128)),
        ]:
            b_res = train_and_eval_baseline(
                b_model,
                train_loader,
                val_loader,
                test_loader,
                epochs=epochs,
                device=device,
                extra_loaders={"temporal": temp_loader, "eicu": eicu_loader},
                return_preds=True,
            )
            preds_b = b_res.pop("test_preds")
            _, risks_b, _ = compute_risk_coverage(
                preds_b["probs_pos"], preds_b["uncertainty"], preds_b["y"], n_points=20
            )
            rc_curves[b_name].append(risks_b)
            baselines_seed[b_name] = b_res

        # Full TriC-MedNet
        model = _build_tricmednet(cfg_model, cfg_data)
        corruptor = AdversarialCorruptor(n_features=D)
        eicu_rates = torch.from_numpy(splits["eicu_ordering_rates"])

        pretrain_mgssm(model.mgssm, train_loader, val_loader, epochs=max(2, epochs), device=device)
        train_pcer_stage0b(model.mgssm, model.pcer, train_loader, val_loader, epochs=max(2, epochs), device=device)
        train_joint_stage1(
            model, corruptor, train_loader, val_loader, cfg_s1, target_ordering_rates=eicu_rates, device=device
        )
        train_voi_and_bandit_stage2(model, train_loader, epochs=max(2, epochs), device=device)

        calibrator = MondrianConformalCalibrator(n_bins=3, alpha=0.15)
        calibrator.fit(model, val_loader, device)

        val_ev = evaluate_model(model, val_loader, device)
        val_thr = find_optimal_f1_threshold(val_ev["probs_pos"], val_ev["y"])
        test_ev = evaluate_model(model, test_loader, device)
        temp_ev = evaluate_model(model, temp_loader, device)
        eicu_ev = evaluate_model(model, eicu_loader, device)

        _, risks_tm, _ = compute_risk_coverage(
            test_ev["probs_pos"], test_ev["uncertainty"], test_ev["y"], n_points=20
        )
        rc_curves["TriC-MedNet"].append(risks_tm)

        tm_metrics = compute_classification_metrics(
            test_ev["probs_pos"], test_ev["y"], uncertainty=test_ev["uncertainty"], val_threshold=val_thr
        )
        temp_metrics = compute_classification_metrics(
            temp_ev["probs_pos"], temp_ev["y"], uncertainty=temp_ev["uncertainty"], val_threshold=val_thr
        )
        eicu_metrics = compute_classification_metrics(
            eicu_ev["probs_pos"], eicu_ev["y"], uncertainty=eicu_ev["uncertainty"], val_threshold=val_thr
        )
        conformal_cov = calibrator.evaluate_coverage(model, test_loader, device)
        evid_m = evaluate_evidence_side(model, test_loader, passage_index, device)
        heldout_m = evaluate_evidence_side(model, heldout_loader, passage_index, device)
        rob = evaluate_missingness_robustness(model, test_loader, device, rates=[0.0, 0.2, 0.4, 0.6])
        for mech in ("mcar", "mar", "mnar"):
            for r_key in ("0%", "20%", "40%", "60%"):
                rob_records[mech][r_key].append(rob[mech][r_key])

        attr = evaluate_attribution_fidelity(model, test_loader, device)
        voi = evaluate_voi_acquisition(model, test_loader, device)
        dca = compute_decision_curve(test_ev["probs_pos"], test_ev["y"])
        dca_records.append(dca)

        # Ablations
        abl_seed = {}
        for abl_name, abl_kwargs in [
            ("w/o Reliability Discount", {"use_reliability_discount": False}),
            ("w/o Conflict Inflation", {"use_conflict_inflation": False}),
            ("w/o Adversarial Corruptor", {"use_corruptor": False}),
            ("w/o Intervention Loss", {"use_intervention_loss": False}),
        ]:
            m_abl = _build_tricmednet(cfg_model, cfg_data)
            c_abl = AdversarialCorruptor(n_features=D)
            train_joint_stage1(m_abl, c_abl, train_loader, val_loader, cfg_s1, device=device, **abl_kwargs)
            ev_abl = evaluate_model(
                m_abl,
                test_loader,
                device,
                use_reliability_discount=abl_kwargs.get("use_reliability_discount", True),
                use_conflict_inflation=abl_kwargs.get("use_conflict_inflation", True),
            )
            abl_seed[abl_name] = ev_abl["metrics"]

        per_seed_records.append({
            "seed": seed,
            "baselines": baselines_seed,
            "tricmednet": {
                "test": tm_metrics,
                "temporal": temp_metrics,
                "eicu": eicu_metrics,
                "conformal": conformal_cov,
                "evidence": evid_m,
                "heldout_evidence": heldout_m,
                "attribution": attr,
                "voi": voi,
            },
            "ablations": abl_seed,
        })
        print(
            f"[Seed {seed}] complete | TriC-MedNet AUROC={tm_metrics['auroc']:.3f} | "
            f"ECE={tm_metrics['ece']:.3f} | AURC={tm_metrics['aurc']:.3f}",
            flush=True,
        )

    # Aggregate statistics across seeds
    metric_keys = ["auroc", "auprc", "f1", "ece", "brier", "aurc"]
    agg_models = {}
    for b_name in ("GRU-D", "LSTM", "Transformer"):
        agg_models[b_name] = {
            "test": _aggregate_metric_dicts([r["baselines"][b_name]["test"] for r in per_seed_records], metric_keys),
            "temporal": _aggregate_metric_dicts([r["baselines"][b_name]["temporal"] for r in per_seed_records], metric_keys),
            "eicu": _aggregate_metric_dicts([r["baselines"][b_name]["eicu"] for r in per_seed_records], metric_keys),
        }
    agg_models["TriC-MedNet"] = {
        "test": _aggregate_metric_dicts([r["tricmednet"]["test"] for r in per_seed_records], metric_keys),
        "temporal": _aggregate_metric_dicts([r["tricmednet"]["temporal"] for r in per_seed_records], metric_keys),
        "eicu": _aggregate_metric_dicts([r["tricmednet"]["eicu"] for r in per_seed_records], metric_keys),
    }

    agg_ablations = {}
    for abl_name in ("w/o Reliability Discount", "w/o Conflict Inflation", "w/o Adversarial Corruptor", "w/o Intervention Loss"):
        agg_ablations[abl_name] = _aggregate_metric_dicts(
            [r["ablations"][abl_name] for r in per_seed_records], metric_keys
        )

    agg_rob = {
        mech: {
            r_key: _aggregate_metric_dicts(rob_records[mech][r_key], ["auroc", "ece", "aurc"])
            for r_key in ("0%", "20%", "40%", "60%")
        }
        for mech in ("mcar", "mar", "mnar")
    }

    agg_conformal = _aggregate_metric_dicts(
        [r["tricmednet"]["conformal"] for r in per_seed_records],
        ["conformal_coverage", "selective_coverage", "selective_accuracy"],
    )
    agg_voi = _aggregate_metric_dicts(
        [r["tricmednet"]["voi"] for r in per_seed_records],
        ["voi_top1_uncertainty_reduction", "random_uncertainty_reduction", "heuristic_uncertainty_reduction"],
    )
    agg_attr_corr = _mean_std([r["tricmednet"]["attribution"]["mean_spearman_rank_corr"] for r in per_seed_records])

    summary = {
        "device": str(device),
        "seeds": seeds,
        "n_stays": n_stays,
        "epochs": epochs,
        "models": agg_models,
        "ablations": agg_ablations,
        "robustness": agg_rob,
        "conformal": agg_conformal,
        "voi": agg_voi,
        "attribution_spearman": agg_attr_corr,
        "per_seed": per_seed_records,
    }

    with open(out_path / "multi_seed_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _write_markdown_tables(summary, out_path / "tables.md")
    _write_latex_tables(summary, out_path / "tables.tex")
    _generate_plots(rc_coverages, rc_curves, agg_models, agg_ablations, agg_rob, dca_records, agg_voi, out_path)

    return summary


def _write_markdown_tables(summary: Dict, path: Path) -> None:
    lines = [
        f"# TriC-MedNet Multi-Seed Benchmark Results ({len(summary['seeds'])} Seeds, n={summary['n_stays']} stays)\n",
        "## Table 1: Main Clinical Mortality Prediction & Calibration (MIMIC-sim Test)\n",
        "| Model | AUROC ↑ | AUPRC ↑ | F1 ↑ | ECE ↓ | Brier ↓ | AURC ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in ("GRU-D", "LSTM", "Transformer", "TriC-MedNet"):
        m = summary["models"][name]["test"]
        lines.append(
            f"| **{name}** | {_fmt_ms(m['auroc'])} | {_fmt_ms(m['auprc'])} | {_fmt_ms(m['f1'])} | "
            f"{_fmt_ms(m['ece'])} | {_fmt_ms(m['brier'])} | {_fmt_ms(m['aurc'])} |"
        )

    lines += [
        "\n## Table 2: Temporal Drift & Cross-Hospital Generalization (eICU External)\n",
        "| Model | Temporal AUROC ↑ | Temporal ECE ↓ | eICU External AUROC ↑ | eICU External ECE ↓ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name in ("GRU-D", "LSTM", "Transformer", "TriC-MedNet"):
        mt = summary["models"][name]["temporal"]
        me = summary["models"][name]["eicu"]
        lines.append(
            f"| **{name}** | {_fmt_ms(mt['auroc'])} | {_fmt_ms(mt['ece'])} | {_fmt_ms(me['auroc'])} | {_fmt_ms(me['ece'])} |"
        )

    lines += [
        "\n## Table 3: Ablation Study (MIMIC-sim Test)\n",
        "| Variant | AUROC ↑ | ECE ↓ | Brier ↓ | AURC ↓ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    full_m = summary["models"]["TriC-MedNet"]["test"]
    lines.append(
        f"| **TriC-MedNet (Full)** | {_fmt_ms(full_m['auroc'])} | {_fmt_ms(full_m['ece'])} | "
        f"{_fmt_ms(full_m['brier'])} | {_fmt_ms(full_m['aurc'])} |"
    )
    for abl_name, m in summary["ablations"].items():
        lines.append(
            f"| {abl_name} | {_fmt_ms(m['auroc'])} | {_fmt_ms(m['ece'])} | {_fmt_ms(m['brier'])} | {_fmt_ms(m['aurc'])} |"
        )

    lines += [
        "\n## Table 4: Mondrian Conformal Coverage & VoI Acquisition\n",
        f"- **Conformal Coverage (Target 85%):** {_fmt_ms(summary['conformal']['conformal_coverage'])}\n"
        f"- **Selective Coverage / Accuracy:** {_fmt_ms(summary['conformal']['selective_coverage'])} / {_fmt_ms(summary['conformal']['selective_accuracy'])}\n"
        f"- **Attribution Spearman Fidelity:** {_fmt_ms(summary['attribution_spearman'])}\n"
        f"- **VoI Top-1 Δu Reduction:** {_fmt_ms(summary['voi']['voi_top1_uncertainty_reduction'], 4)} "
        f"(vs Random: {_fmt_ms(summary['voi']['random_uncertainty_reduction'], 4)})\n",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_latex_tables(summary: Dict, path: Path) -> None:
    tex = [
        "% Auto-generated IEEE booktabs tables for TriC-MedNet",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Multi-Seed Clinical Mortality Prediction and Calibration (Mean $\\pm$ Std across 5 Seeds)}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Model & AUROC $\\uparrow$ & ECE $\\downarrow$ & Brier $\\downarrow$ & AURC $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for name in ("GRU-D", "LSTM", "Transformer", "TriC-MedNet"):
        m = summary["models"][name]["test"]
        label = f"\\textbf{{{name}}}" if name == "TriC-MedNet" else name
        tex.append(
            f"{label} & {_fmt_tex(m['auroc'])} & {_fmt_tex(m['ece'])} & {_fmt_tex(m['brier'])} & {_fmt_tex(m['aurc'])} \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    tex += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Ablation Study on TriC-MedNet Reliability and Safety Modules}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Configuration & AUROC $\\uparrow$ & ECE $\\downarrow$ & AURC $\\downarrow$ \\\\",
        "\\midrule",
    ]
    full_m = summary["models"]["TriC-MedNet"]["test"]
    tex.append(f"\\textbf{{TriC-MedNet (Full)}} & {_fmt_tex(full_m['auroc'])} & {_fmt_tex(full_m['ece'])} & {_fmt_tex(full_m['aurc'])} \\\\")
    for abl_name, m in summary["ablations"].items():
        tex.append(f"{abl_name} & {_fmt_tex(m['auroc'])} & {_fmt_tex(m['ece'])} & {_fmt_tex(m['aurc'])} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))


def _generate_plots(
    rc_coverages: np.ndarray,
    rc_curves: Dict[str, List[np.ndarray]],
    agg_models: Dict,
    agg_ablations: Dict,
    agg_rob: Dict,
    dca_records: List[Dict],
    agg_voi: Dict,
    out_path: Path,
) -> None:
    colors = {
        "GRU-D": "#64748b",
        "LSTM": "#f59e0b",
        "Transformer": "#0ea5e9",
        "TriC-MedNet": "#10b981",
    }

    # Figure 1: Risk-Coverage Curve
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=300)
    for name in ("GRU-D", "LSTM", "Transformer", "TriC-MedNet"):
        arr = np.stack(rc_curves[name], axis=0)
        mu, sd = arr.mean(axis=0), arr.std(axis=0)
        aurc = agg_models[name]["test"]["aurc"]
        lbl = f"{name} (AURC={aurc['mean']:.3f})"
        lw = 2.6 if name == "TriC-MedNet" else 1.8
        ax.plot(rc_coverages, mu, label=lbl, color=colors[name], linewidth=lw)
        ax.fill_between(rc_coverages, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=colors[name], alpha=0.12)
    ax.set_xlabel("Coverage (Fraction of Retained Cases)")
    ax.set_ylabel("Selective Risk (Error Rate ↓)")
    ax.set_title("Risk–Coverage Curve (Mean ± 1 Std Across Seeds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path / "fig1_risk_coverage.png", dpi=300)
    plt.close(fig)

    # Figure 2: MCAR / MAR / MNAR Robustness Curves
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), dpi=300, sharey=True)
    rates = [0, 20, 40, 60]
    for ax, mech in zip(axes, ("mcar", "mar", "mnar")):
        aurocs = [agg_rob[mech][f"{r}%"]["auroc"]["mean"] for r in rates]
        auroc_sd = [agg_rob[mech][f"{r}%"]["auroc"]["std"] for r in rates]
        eces = [agg_rob[mech][f"{r}%"]["ece"]["mean"] for r in rates]
        ece_sd = [agg_rob[mech][f"{r}%"]["ece"]["std"] for r in rates]
        ax.errorbar(rates, aurocs, yerr=auroc_sd, marker="o", capsize=4, color="#2563eb", linewidth=2, label="AUROC ↑")
        ax.errorbar(rates, eces, yerr=ece_sd, marker="s", capsize=4, color="#ef4444", linewidth=2, linestyle="--", label="ECE ↓")
        ax.set_title(f"{mech.upper()} Missingness")
        ax.set_xlabel("Injected Missingness Rate (%)")
        ax.set_xticks(rates)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8.5)
    fig.suptitle("TriC-MedNet Robustness Under MCAR, MAR, and MNAR Corruption", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path / "fig2_missingness_robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Calibration & Ablation Comparison (ECE and AURC)
    labels = ["GRU-D", "LSTM", "Transformer", "TriC-MedNet", "w/o Rel.", "w/o Infl.", "w/o Corr.", "w/o Int."]
    sources = [
        agg_models["GRU-D"]["test"],
        agg_models["LSTM"]["test"],
        agg_models["Transformer"]["test"],
        agg_models["TriC-MedNet"]["test"],
        agg_ablations["w/o Reliability Discount"],
        agg_ablations["w/o Conflict Inflation"],
        agg_ablations["w/o Adversarial Corruptor"],
        agg_ablations["w/o Intervention Loss"],
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
    x_pos = np.arange(len(labels))
    bar_colors = ["#64748b", "#f59e0b", "#0ea5e9", "#10b981", "#94a3b8", "#94a3b8", "#94a3b8", "#94a3b8"]

    ax1.bar(x_pos, [s["ece"]["mean"] for s in sources], yerr=[s["ece"]["std"] for s in sources], capsize=3, color=bar_colors)
    ax1.set_title("Expected Calibration Error (ECE ↓)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax2.bar(x_pos, [s["aurc"]["mean"] for s in sources], yerr=[s["aurc"]["std"] for s in sources], capsize=3, color=bar_colors)
    ax2.set_title("Area Under Risk–Coverage Curve (AURC ↓)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path / "fig3_calibration_and_ablations.png", dpi=300)
    plt.close(fig)

    # Figure 4: Decision Curve Net Benefit & VoI Acquisition
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    pts = [0.1, 0.2, 0.3, 0.4, 0.5]
    nb_model = [np.mean([d[f"pt={pt:.2f}"]["model_net_benefit"] for d in dca_records]) for pt in pts]
    nb_all = [np.mean([d[f"pt={pt:.2f}"]["treat_all_net_benefit"] for d in dca_records]) for pt in pts]
    ax1.plot(pts, nb_model, marker="o", linewidth=2.2, color="#10b981", label="TriC-MedNet")
    ax1.plot(pts, nb_all, linestyle="--", linewidth=1.8, color="#2563eb", label="Treat All")
    ax1.axhline(0.0, linestyle=":", color="#64748b", label="Treat None")
    ax1.set_title("Clinical Decision-Curve Net Benefit")
    ax1.set_xlabel("Risk Threshold Probability")
    ax1.set_ylabel("Net Benefit ↑")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    voi_names = ["VoI Top-1", "Random", "Heuristic"]
    voi_keys = ["voi_top1_uncertainty_reduction", "random_uncertainty_reduction", "heuristic_uncertainty_reduction"]
    voi_means = [agg_voi[k]["mean"] for k in voi_keys]
    voi_stds = [agg_voi[k]["std"] for k in voi_keys]
    ax2.bar(voi_names, voi_means, yerr=voi_stds, capsize=4, color=["#10b981", "#94a3b8", "#f59e0b"])
    ax2.set_title("Active Test Acquisition (Uncertainty Reduction Δu' ↑)")
    ax2.set_ylabel("Mean Δu'")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path / "fig4_decision_curve_and_voi.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run multi-seed TriC-MedNet benchmark and generate paper outputs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--n_stays", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out_dir", type=str, default="tricmednet/eval/paper_outputs")
    parser.add_argument("--data_dir", type=str, default=None, help="Optional folder of prepared PhysioNet .pt splits")
    args = parser.parse_args()

    summary = run_multi_seed_benchmark(
        seeds=args.seeds,
        n_stays=args.n_stays,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device_str=args.device,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
    )
    print(f"Completed {len(args.seeds)}-seed benchmark on {summary['device']} -> {args.out_dir}")
    for name in ("GRU-D", "LSTM", "Transformer", "TriC-MedNet"):
        m = summary["models"][name]["test"]
        print(f"  {name:12s} | AUROC={_fmt_ms(m['auroc'])} | ECE={_fmt_ms(m['ece'])} | AURC={_fmt_ms(m['aurc'])}")


if __name__ == "__main__":
    main()
