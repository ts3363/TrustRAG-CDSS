"""End-to-end TriC-MedNet training, calibration, baseline, robustness, and ablation runner."""

import argparse
import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from tricmednet.configs import load_all_configs
from tricmednet.data.build_tensors import prepare_splits_from_dataframes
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
    bootstrap_ci,
    compute_classification_metrics,
    find_optimal_f1_threshold,
    retrieval_recall_and_ndcg,
)
from tricmednet.eval.robustness import (
    evaluate_missingness_robustness,
    evaluate_staleness_and_poisoning,
)
from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.retrieval.hybrid import HybridEvidenceRetriever
from tricmednet.retrieval.index import PassageIndex
from tricmednet.safety.ddi_checker import PharmacovigilanceVerifier, format_constrained_explanation
from tricmednet.training.calibrate import MondrianConformalCalibrator
from tricmednet.training.corruptor import AdversarialCorruptor
from tricmednet.training.curriculum import resolve_device, set_seed
from tricmednet.training.stage0a_mgssm import pretrain_mgssm
from tricmednet.training.stage0b_pcer import train_pcer_stage0b
from tricmednet.training.stage1_joint import evaluate_model, train_joint_stage1
from tricmednet.training.stage2_voi import train_voi_and_bandit_stage2


def _build_tricmednet(cfg_model: Dict, cfg_data: Dict) -> TriCMedNet:
    m_cfg = cfg_model["model"]
    s_cfg = cfg_model["mgssm"]
    p_cfg = cfg_model["pcer"]
    return TriCMedNet(
        n_features=int(cfg_data["dimensions"]["D"]),
        n_static=int(cfg_data["dimensions"]["S"]),
        d=int(m_cfg["d"]),
        num_classes=int(cfg_data["dimensions"]["K"]),
        ssm_state_dim=int(s_cfg["ssm_state_dim"]),
        mgssm_layers=int(s_cfg["num_layers"]),
        hidden_dim_text=int(p_cfg["hidden_dim"]),
        query_steps=int(p_cfg["query_steps"]),
        num_heads=int(p_cfg["num_heads"]),
        lora_r=int(p_cfg["lora_r"]),
        lora_alpha=float(p_cfg["lora_alpha"]),
        dropout=float(m_cfg["dropout"]),
    )


@torch.no_grad()
def evaluate_evidence_side(
    model: TriCMedNet,
    loader: DataLoader,
    passage_index: PassageIndex,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate PCER applicability F1, pairwise conflict F1, and retrieval Recall@k / nDCG@k."""
    model.eval()
    app_preds, app_trues = [], []
    conf_preds, conf_trues = [], []
    ret_ids_list, rel_ids_list = [], []

    for batch in loader:
        out = model(
            batch["x"].to(device),
            batch["m"].to(device),
            batch["delta"].to(device),
            batch["s"].to(device),
            batch["passage_tok_emb"].to(device),
            batch["passage_tok_mask"].to(device),
            batch["cred_feats"].to(device),
            batch["ret_scores"].to(device),
        )
        known = (batch["unknown_mask"].numpy() < 0.5).reshape(-1)
        preds = out["app_logits"].argmax(dim=-1).cpu().numpy().reshape(-1)[known]
        trues = batch["app_labels"].numpy().reshape(-1)[known]
        app_preds.append(preds)
        app_trues.append(trues)

        k = batch["conflict_matrix"].shape[-1]
        eye = (1.0 - np.eye(k))[None, :, :]
        mask_off = eye.repeat(batch["conflict_matrix"].shape[0], axis=0).reshape(-1) > 0.5
        c_pred = (out["s_ij"].cpu().numpy().reshape(-1)[mask_off] >= 0.5).astype(np.int64)
        c_true = batch["conflict_matrix"].numpy().reshape(-1)[mask_off].astype(np.int64)
        conf_preds.append(c_pred)
        conf_trues.append(c_true)

        p_idxs = batch["passage_idx"].numpy()
        a_lbls = batch["app_labels"].numpy()
        u_msks = batch["unknown_mask"].numpy()
        for row_idx in range(p_idxs.shape[0]):
            r_ids = [passage_index.passages[int(j)]["passage_id"] for j in p_idxs[row_idx]]
            rel = {
                passage_index.passages[int(p_idxs[row_idx, c])]["passage_id"]
                for c in range(p_idxs.shape[1])
                if u_msks[row_idx, c] < 0.5 and a_lbls[row_idx, c] != 2
            }
            ret_ids_list.append(r_ids)
            rel_ids_list.append(rel)

    app_true_all = np.concatenate(app_trues) if app_trues else np.array([], dtype=np.int64)
    app_pred_all = np.concatenate(app_preds) if app_preds else np.array([], dtype=np.int64)
    conf_true_all = np.concatenate(conf_trues) if conf_trues else np.array([], dtype=np.int64)
    conf_pred_all = np.concatenate(conf_preds) if conf_preds else np.array([], dtype=np.int64)
    app_f1 = float(f1_score(app_true_all, app_pred_all, average="macro", zero_division=0)) if len(app_true_all) > 0 else 0.0
    conf_f1 = float(f1_score(conf_true_all, conf_pred_all, zero_division=0)) if len(conf_true_all) > 0 else 0.0
    ret_metrics = retrieval_recall_and_ndcg(ret_ids_list, rel_ids_list, k=8)
    return {"applicability_macro_f1": app_f1, "conflict_f1": conf_f1, **ret_metrics}


def run_full_pipeline(
    n_stays: int = 240,
    epochs: int = 4,
    batch_size: int = 32,
    device_str: str = "auto",
    seed: int = 42,
    run_ablations: bool = True,
    save_report_path: str | None = "tricmednet/eval/eval_report.json",
) -> Dict[str, object]:
    set_seed(seed)
    device = resolve_device(device_str)
    cfgs = load_all_configs()
    cfg_data = cfgs["data"]
    cfg_model = cfgs["model"]
    cfg_s1 = dict(cfgs["stage1"])
    cfg_s1["epochs"] = epochs
    cfg_s1["curriculum"]["warmup_epochs"] = max(1, epochs // 4)
    cfg_s1["curriculum"]["mild_epochs"] = max(1, epochs // 4)

    # 1. Data pipeline: MIMIC-sim + external eICU-sim
    mimic_stays, mimic_hourly, mimic_meds, _ = generate_synthetic_icu_cohort(
        n_stays=n_stays, horizon_hours=48, seed=seed, hospital_style="mimic"
    )
    eicu_stays, eicu_hourly, eicu_meds, _ = generate_synthetic_icu_cohort(
        n_stays=max(60, n_stays // 3), horizon_hours=48, seed=seed + 1, hospital_style="eicu"
    )
    splits = prepare_splits_from_dataframes(
        mimic_stays, mimic_hourly, mimic_meds, eicu_stays, eicu_hourly, eicu_meds, T=48, seed=seed
    )

    # 2. Evidence index & hybrid retriever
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

    # 3. Baselines: GRU-D, LSTM, Transformer
    D, S = int(cfg_data["dimensions"]["D"]), int(cfg_data["dimensions"]["S"])
    baseline_results = {}
    for b_name, b_model in [
        ("GRU-D", GRUD(n_features=D, n_static=S, hidden_dim=128)),
        ("LSTM", LSTMBaseline(n_features=D, n_static=S, hidden_dim=128)),
        ("Transformer", TransformerBaseline(n_features=D, n_static=S, d_model=128)),
    ]:
        baseline_results[b_name] = train_and_eval_baseline(
            b_model,
            train_loader,
            val_loader,
            test_loader,
            epochs=epochs,
            device=device,
            extra_loaders={"temporal": temp_loader, "eicu": eicu_loader},
        )

    # 4. TriC-MedNet Full Training Pipeline (Stage 0a -> 0b -> 1 -> 2 -> 3)
    model = _build_tricmednet(cfg_model, cfg_data)
    corruptor = AdversarialCorruptor(n_features=D)
    eicu_rates = torch.from_numpy(splits["eicu_ordering_rates"])

    s0a_hist = pretrain_mgssm(model.mgssm, train_loader, val_loader, epochs=max(2, epochs), device=device)
    s0b_hist = train_pcer_stage0b(model.mgssm, model.pcer, train_loader, val_loader, epochs=max(2, epochs), device=device)
    s1_hist = train_joint_stage1(
        model, corruptor, train_loader, val_loader, cfg_s1, target_ordering_rates=eicu_rates, device=device
    )
    s2_hist = train_voi_and_bandit_stage2(model, train_loader, epochs=max(2, epochs), device=device)

    calibrator = MondrianConformalCalibrator(n_bins=3, alpha=0.15)
    cal_summary = calibrator.fit(model, val_loader, device)

    # 5. Evaluate TriC-MedNet across MIMIC test, Temporal split, and External eICU
    val_ev = evaluate_model(model, val_loader, device)
    val_thr = find_optimal_f1_threshold(val_ev["probs_pos"], val_ev["y"])

    test_ev = evaluate_model(model, test_loader, device)
    temp_ev = evaluate_model(model, temp_loader, device)
    eicu_ev = evaluate_model(model, eicu_loader, device)

    test_metrics = compute_classification_metrics(
        test_ev["probs_pos"], test_ev["y"], uncertainty=test_ev["uncertainty"], val_threshold=val_thr
    )
    temp_metrics = compute_classification_metrics(
        temp_ev["probs_pos"], temp_ev["y"], uncertainty=temp_ev["uncertainty"], val_threshold=val_thr
    )
    eicu_metrics = compute_classification_metrics(
        eicu_ev["probs_pos"], eicu_ev["y"], uncertainty=eicu_ev["uncertainty"], val_threshold=val_thr
    )

    auroc_pt, auroc_lo, auroc_hi = bootstrap_ci(
        lambda idx: compute_classification_metrics(test_ev["probs_pos"][idx], test_ev["y"][idx])["auroc"],
        len(test_ev["y"]),
        n_boot=100,
    )

    conformal_cov = calibrator.evaluate_coverage(model, test_loader, device)
    evidence_metrics = evaluate_evidence_side(model, test_loader, passage_index, device)
    heldout_evidence = evaluate_evidence_side(model, heldout_loader, passage_index, device)
    robustness = evaluate_missingness_robustness(model, test_loader, device, rates=[0.0, 0.2, 0.4, 0.6])
    stale_poison = evaluate_staleness_and_poisoning(model, test_loader, device)
    attr_fidelity = evaluate_attribution_fidelity(model, test_loader, device)
    voi_eval = evaluate_voi_acquisition(model, test_loader, device)
    dca = compute_decision_curve(test_ev["probs_pos"], test_ev["y"])

    # 6. Sample clinical inference + safety verification check
    sample_batch = next(iter(test_loader))
    with torch.no_grad():
        sample_miss = 1.0 - sample_batch["m"][:1].mean(dim=(1, 2))
        thrs = calibrator.get_thresholds(sample_miss)
        sample_out = model(
            sample_batch["x"][:1].to(device),
            sample_batch["m"][:1].to(device),
            sample_batch["delta"][:1].to(device),
            sample_batch["s"][:1].to(device),
            sample_batch["passage_tok_emb"][:1].to(device),
            sample_batch["passage_tok_mask"][:1].to(device),
            sample_batch["cred_feats"][:1].to(device),
            sample_batch["ret_scores"][:1].to(device),
            compute_actions=True,
            abstention_thresholds=thrs[:1].to(device),
        )
    verifier = PharmacovigilanceVerifier()
    sample_audit = verifier.audit(
        proposed_meds=["lisinopril", "spironolactone"],
        active_meds=["metformin"],
        allergies=["penicillin"],
        patient_feats={"egfr": 26.0, "potassium": 5.8, "map": 70.0},
    )
    sample_explanation = format_constrained_explanation(
        prediction_prob=float(sample_out["probs"][0, 1].item()),
        uncertainty=float(sample_out["uncertainty"][0].item()),
        attribution_shares=sample_out["attribution_shares"][0].cpu().tolist(),
        action_info=sample_out["actions"][0],
        safety_audit=sample_audit,
        evidence_ids=[passage_index.passages[int(j)]["passage_id"] for j in sample_batch["passage_idx"][0].tolist()],
    )

    # 7. Ablations
    ablations = {}
    if run_ablations:
        for abl_name, abl_kwargs in [
            ("no_reliability_discount", {"use_reliability_discount": False}),
            ("no_conflict_inflation", {"use_conflict_inflation": False}),
            ("no_corruptor", {"use_corruptor": False}),
            ("no_intervention_loss", {"use_intervention_loss": False}),
        ]:
            m_abl = _build_tricmednet(cfg_model, cfg_data)
            c_abl = AdversarialCorruptor(n_features=D)
            train_joint_stage1(
                m_abl, c_abl, train_loader, val_loader, cfg_s1, device=device, **abl_kwargs
            )
            ev_abl = evaluate_model(
                m_abl,
                test_loader,
                device,
                use_reliability_discount=abl_kwargs.get("use_reliability_discount", True),
                use_conflict_inflation=abl_kwargs.get("use_conflict_inflation", True),
            )
            ablations[abl_name] = ev_abl["metrics"]

    report = {
        "device": str(device),
        "n_stays_mimic": n_stays,
        "baselines": baseline_results,
        "tricmednet": {
            "mimic_test": test_metrics,
            "mimic_test_auroc_95ci": [auroc_pt, auroc_lo, auroc_hi],
            "temporal_test": temp_metrics,
            "eicu_external_test": eicu_metrics,
            "conformal_calibration": cal_summary,
            "conformal_coverage": conformal_cov,
            "evidence_metrics": evidence_metrics,
            "heldout_rules_evidence": heldout_evidence,
            "missingness_robustness": robustness,
            "staleness_and_poisoning": stale_poison,
            "attribution_fidelity": attr_fidelity,
            "voi_acquisition": voi_eval,
            "decision_curve": dca,
            "sample_safety_explanation": sample_explanation,
            "training_histories": {
                "stage0a": s0a_hist,
                "stage0b": s0b_hist,
                "stage1": s1_hist,
                "stage2": s2_hist,
            },
        },
        "ablations": ablations,
    }

    if save_report_path is not None:
        out_p = Path(save_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(description="Run TriC-MedNet full evaluation harness")
    parser.add_argument("--n_stays", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_ablations", action="store_true")
    args = parser.parse_args()

    report = run_full_pipeline(
        n_stays=args.n_stays,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device_str=args.device,
        seed=args.seed,
        run_ablations=not args.skip_ablations,
    )
    print(f"Device: {report['device']}")
    print("Baselines (MIMIC Test):")
    for name, res in report["baselines"].items():
        m = res["test"]
        print(f"  {name:12s} | AUROC={m['auroc']:.3f} | AUPRC={m['auprc']:.3f} | ECE={m['ece']:.3f} | AURC={m['aurc']:.3f}")

    tm = report["tricmednet"]["mimic_test"]
    print(f"TriC-MedNet  | AUROC={tm['auroc']:.3f} | AUPRC={tm['auprc']:.3f} | ECE={tm['ece']:.3f} | AURC={tm['aurc']:.3f}")
    em = report["tricmednet"]["eicu_external_test"]
    print(f"eICU Extern  | AUROC={em['auroc']:.3f} | ECE={em['ece']:.3f}")
    print("Conformal:", report["tricmednet"]["conformal_coverage"])
    print("Attribution Fidelity:", report["tricmednet"]["attribution_fidelity"]["mean_spearman_rank_corr"])
    print("VoI Acquisition:", report["tricmednet"]["voi_acquisition"])


if __name__ == "__main__":
    main()
