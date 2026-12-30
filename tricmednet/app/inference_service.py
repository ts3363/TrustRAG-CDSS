"""Runtime inference service wrapping TriCMedNet, HybridEvidenceRetriever, Mondrian calibration, and DDI safety checks."""

import math
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch

from tricmednet.configs import load_all_configs
from tricmednet.data.build_tensors import apply_normalizer, compute_delta_matrix
from tricmednet.data.harmonize import (
    FEATURE_INDEX,
    FEATURE_NAMES,
    FEATURE_SPECS,
    NUM_FEATURES,
    compute_ckd_epi_egfr,
)
from tricmednet.data.rules.make_pairs import build_patient_feature_dict
from tricmednet.models.attribution import ATTRIBUTION_COMPONENTS
from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.retrieval.hybrid import HybridEvidenceRetriever
from tricmednet.retrieval.index import PassageIndex
from tricmednet.retrieval.query_builder import build_clinical_query
from tricmednet.safety.ddi_checker import PharmacovigilanceVerifier, format_constrained_explanation
from tricmednet.training.calibrate import MondrianConformalCalibrator
from tricmednet.training.curriculum import resolve_device


APP_LABELS_TEXT = ["supports", "contradicts", "not_applicable"]


def _safe_float(val: Any) -> Optional[float]:
    """Safely coerce a numeric input to a finite float, or return None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _default_stats() -> Dict[str, np.ndarray]:
    mean_x = np.array([spec.default_mean for spec in FEATURE_SPECS], dtype=np.float32)
    std_x = np.array([spec.default_std for spec in FEATURE_SPECS], dtype=np.float32)
    mean_s = np.array([64.0, 0.0, 0.0, 75.0], dtype=np.float32)
    std_s = np.array([15.0, 1.0, 1.0, 25.0], dtype=np.float32)
    return {"mean_x": mean_x, "std_x": std_x, "mean_s": mean_s, "std_s": std_s}


class TriCMedNetInferenceService:
    """Thread-safe inference wrapper for FastAPI serving single-snapshot or longitudinal ICU visits."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        device_str: str = "auto",
    ):
        repo_root = Path(__file__).resolve().parents[2]
        self.repo_root = repo_root
        if checkpoint_path is None:
            checkpoint_path = repo_root / "tricmednet" / "checkpoints" / "tricmednet_dashboard.pt"
        self.checkpoint_path = Path(checkpoint_path)

        self.device = resolve_device(device_str)
        cfgs = load_all_configs()
        self.cfg_data = cfgs["data"]
        self.cfg_model = cfgs["model"]

        self.T = int(self.cfg_data["dimensions"]["T"])
        self.D = int(self.cfg_data["dimensions"]["D"])
        self.k = int(self.cfg_data["dimensions"]["k"])

        self.passage_index = PassageIndex(
            rules_path=repo_root / self.cfg_data["paths"]["rules_file"],
            guidelines_path=repo_root / self.cfg_data["paths"]["guidelines_file"],
            include_paraphrases=False,
            passage_len=int(self.cfg_model["pcer"]["passage_len"]),
            hidden_dim=int(self.cfg_model["pcer"]["hidden_dim"]),
            encoder_mode="lightweight",
        )
        self.retriever = HybridEvidenceRetriever(self.passage_index)
        self.safety_verifier = PharmacovigilanceVerifier()

        m_cfg = self.cfg_model["model"]
        s_cfg = self.cfg_model["mgssm"]
        p_cfg = self.cfg_model["pcer"]
        self.model = TriCMedNet(
            n_features=self.D,
            n_static=int(self.cfg_data["dimensions"]["S"]),
            d=int(m_cfg["d"]),
            num_classes=int(self.cfg_data["dimensions"]["K"]),
            ssm_state_dim=int(s_cfg["ssm_state_dim"]),
            mgssm_layers=int(s_cfg["num_layers"]),
            hidden_dim_text=int(p_cfg["hidden_dim"]),
            query_steps=int(p_cfg["query_steps"]),
            num_heads=int(p_cfg["num_heads"]),
            lora_r=int(p_cfg["lora_r"]),
            lora_alpha=float(p_cfg["lora_alpha"]),
            dropout=float(m_cfg["dropout"]),
        ).to(self.device)

        self.calibrator = MondrianConformalCalibrator(n_bins=3, alpha=0.15)
        self.stats = _default_stats()
        self.checkpoint_loaded = False

        if self.checkpoint_path.exists():
            try:
                ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(ckpt["model_state_dict"])
                if "stats" in ckpt:
                    self.stats = ckpt["stats"]
                if "calibrator" in ckpt:
                    cal = ckpt["calibrator"]
                    self.calibrator.bin_edges = np.array(cal["bin_edges"], dtype=np.float32)
                    self.calibrator.u_thresholds = np.array(cal["u_thresholds"], dtype=np.float32)
                    self.calibrator.nonconf_quantiles = np.array(cal["nonconf_quantiles"], dtype=np.float32)
                self.checkpoint_loaded = True
            except Exception as exc:
                print(f"Warning: failed loading TriC-MedNet checkpoint ({exc}); using default weights.")

        self.model.eval()
        self._infer_lock = threading.Lock()

    def _patient_dict_to_tensors(self, patient_data: Dict[str, Any]):
        """
        Convert PatientData dict (either longitudinal `visits` or static `vitals`+`labs`)
        into normalized (x, m, delta, s) tensors plus raw_last [D] & s_raw [4].
        """
        x_raw = np.zeros((1, self.T, self.D), dtype=np.float32)
        m = np.zeros((1, self.T, self.D), dtype=np.float32)

        vitals = patient_data.get("vitals") or {}
        labs = patient_data.get("labs") or {}
        visits: List[Dict[str, Any]] = patient_data.get("visits") or []

        bnp_raw = labs.get("nt_probnp") if labs.get("nt_probnp") is not None else labs.get("bnp")
        # Map TrustRAG dashboard vitals/labs names to canonical 40-feature names
        snapshot_map = {
            "sbp": _safe_float(vitals.get("systolic_bp")),
            "dbp": _safe_float(vitals.get("diastolic_bp")),
            "hr": _safe_float(vitals.get("heart_rate")),
            "rr": _safe_float(vitals.get("resp_rate")),
            "spo2": _safe_float(vitals.get("spo2")),
            "temp": _safe_float(vitals.get("temperature")),
            "lvef": _safe_float(vitals.get("lvef")),
            "map": _safe_float(vitals.get("map")),
            "glucose": _safe_float(labs.get("fasting_glucose")),
            "hba1c": _safe_float(labs.get("hba1c")),
            "creatinine": _safe_float(labs.get("creatinine")),
            "potassium": _safe_float(labs.get("potassium")),
            "lactate": _safe_float(labs.get("lactate")),
            "wbc": _safe_float(labs.get("wbc")),
            "platelets": _safe_float(labs.get("platelets")),
            "bnp": _safe_float(bnp_raw),
        }
        # Derive MAP from SBP/DBP if not explicitly provided
        if snapshot_map["map"] is None and snapshot_map["sbp"] is not None and snapshot_map["dbp"] is not None:
            snapshot_map["map"] = (snapshot_map["sbp"] + 2.0 * snapshot_map["dbp"]) / 3.0

        if visits:
            for visit in visits:
                if not isinstance(visit, dict):
                    continue
                hour_f = _safe_float(visit.get("hour", self.T - 1))
                hour = int(round(hour_f)) if hour_f is not None else (self.T - 1)
                hour = max(0, min(self.T - 1, hour))
                for fname, raw_val in visit.items():
                    if fname == "hour":
                        continue
                    val = _safe_float(raw_val)
                    if val is None:
                        continue
                    # Support alias keys inside visits too
                    canon = {
                        "systolic_bp": "sbp",
                        "diastolic_bp": "dbp",
                        "heart_rate": "hr",
                        "resp_rate": "rr",
                        "nt_probnp": "bnp",
                    }.get(fname, fname)
                    if canon in FEATURE_INDEX:
                        d_idx = FEATURE_INDEX[canon]
                        x_raw[0, hour, d_idx] = val
                        m[0, hour, d_idx] = 1.0
            # Also populate final hour with any snapshot fields not covered by visits
            for fname, val in snapshot_map.items():
                if val is not None and fname in FEATURE_INDEX:
                    d_idx = FEATURE_INDEX[fname]
                    if m[0, :, d_idx].sum() == 0:
                        x_raw[0, self.T - 1, d_idx] = val
                        m[0, self.T - 1, d_idx] = 1.0
        else:
            # Single-snapshot observation placed at latest timestep T-1
            for fname, val in snapshot_map.items():
                if val is not None and fname in FEATURE_INDEX:
                    d_idx = FEATURE_INDEX[fname]
                    x_raw[0, self.T - 1, d_idx] = val
                    m[0, self.T - 1, d_idx] = 1.0

        delta = compute_delta_matrix(m)

        raw_last = np.full(self.D, np.nan, dtype=np.float32)
        for d_idx in range(self.D):
            obs_ts = np.where(m[0, :, d_idx] > 0.5)[0]
            if len(obs_ts) > 0:
                raw_last[d_idx] = x_raw[0, obs_ts[-1], d_idx]

        age_parsed = _safe_float(patient_data.get("age"))
        age = age_parsed if (age_parsed is not None and age_parsed > 0) else 60.0
        gender = str(patient_data.get("gender") or "").strip().lower()
        is_female = 1.0 if gender in ("female", "f") else 0.0
        emergency_admit = 1.0

        creat = raw_last[FEATURE_INDEX["creatinine"]]
        egfr_parsed = _safe_float(labs.get("egfr"))
        if not np.isnan(creat) and creat > 0:
            egfr_val = compute_ckd_epi_egfr(float(creat), age, bool(is_female > 0.5)) or 75.0
        elif egfr_parsed is not None:
            egfr_val = egfr_parsed
        else:
            egfr_val = 75.0

        s_raw = np.array([[age, is_female, emergency_admit, egfr_val]], dtype=np.float32)
        x_norm, s_norm = apply_normalizer(x_raw, m, s_raw, self.stats)

        return (
            torch.from_numpy(x_norm).to(self.device),
            torch.from_numpy(m).to(self.device),
            torch.from_numpy(delta).to(self.device),
            torch.from_numpy(s_norm).to(self.device),
            raw_last,
            s_raw[0],
            egfr_val,
        )

    @torch.no_grad()
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        x, m, delta, s, raw_last, s_raw, egfr_val = self._patient_dict_to_tensors(patient_data)

        pfeats = build_patient_feature_dict(raw_last, s_raw)
        # If user supplied explicit eGFR without creatinine, inject it for rule/safety matching
        labs = patient_data.get("labs") or {}
        if pfeats.get("egfr") is None and labs.get("egfr") is not None:
            pfeats["egfr"] = float(labs["egfr"])

        meds = [str(x_m).strip().lower() for x_m in (patient_data.get("medications") or [])]
        proposed_meds = [str(x_m).strip().lower() for x_m in (patient_data.get("proposed_medications") or [])]
        allergies = [str(a).strip().lower() for a in (patient_data.get("allergies") or [])]

        query = build_clinical_query(pfeats, medications=meds)
        idxs, scores, creds = self.retriever.retrieve(query, top_k=self.k)
        p_idx_t = torch.tensor(idxs, dtype=torch.long)

        p_emb = self.passage_index.token_cache[p_idx_t].unsqueeze(0).to(self.device)
        p_mask = self.passage_index.token_mask_cache[p_idx_t].unsqueeze(0).to(self.device)
        cred_t = torch.from_numpy(creds).unsqueeze(0).to(self.device)
        ret_t = torch.from_numpy(scores).unsqueeze(0).to(self.device)

        miss_rate_val = 1.0 - m.mean(dim=(1, 2))
        thr_t = self.calibrator.get_thresholds(miss_rate_val)

        with self._infer_lock:
            out = self.model(
                x=x,
                m=m,
                delta=delta,
                s=s,
                passage_tok_emb=p_emb,
                passage_tok_mask=p_mask,
                cred_feats=cred_t,
                ret_scores=ret_t,
                compute_actions=True,
                abstention_thresholds=thr_t,
            )

            # Rank top 5 missing tests by Value-of-Information
            voi_ranked = self.model.voi_head.rank_missing_features(out["voi_scores"], m, top_n=5)[0]

        # Build retrieved rules summary with PCER applicability classification
        app_probs = torch.softmax(out["app_logits"][0], dim=-1).cpu().numpy()
        retrieved_rules = []
        for slot, p_i in enumerate(idxs):
            passage = self.passage_index.passages[p_i]
            cls_idx = int(np.argmax(app_probs[slot]))
            retrieved_rules.append({
                "id": passage.get("passage_id", passage.get("id", f"P-{slot}")),
                "source": passage.get("source", "Guideline"),
                "year": int(passage.get("year", 2023)),
                "text": passage["text"],
                "applicability": APP_LABELS_TEXT[cls_idx],
                "applicability_prob": round(float(app_probs[slot, cls_idx]), 3),
                "retrieval_score": round(float(scores[slot]), 3),
                "target": passage.get("target"),
                "recommendation": passage.get("recommendation"),
            })

        # Safety audit: PharmacovigilanceVerifier normalizes dosages, compound names, and allergy aliases
        audit_targets = proposed_meds if proposed_meds else meds
        safety_audit = self.safety_verifier.audit(
            proposed_meds=audit_targets,
            active_meds=meds,
            allergies=allergies,
            patient_feats=pfeats,
        )

        shares_list = out["attribution_shares"][0].cpu().tolist()
        breakdown_list = out["doubt_breakdown"][0].cpu().tolist()
        action_info = out["actions"][0]

        prob_pos = float(out["probs"][0, 1].item())
        u_val = float(out["uncertainty"][0].item())

        explanation = format_constrained_explanation(
            prediction_prob=prob_pos,
            uncertainty=u_val,
            attribution_shares=shares_list,
            action_info=action_info,
            safety_audit=safety_audit,
            evidence_ids=[r["id"] for r in retrieved_rules],
        )

        rho = out["rho"][0].cpu().tolist()
        return {
            "checkpoint_loaded": self.checkpoint_loaded,
            "device": str(self.device),
            "mortality_risk": round(prob_pos, 4),
            "belief": [round(float(v), 4) for v in out["belief"][0].cpu().tolist()],
            "epistemic_uncertainty": round(u_val, 4),
            "conformal_threshold": round(float(thr_t[0].item()), 4),
            "branch_reliability": {
                "temporal": round(float(rho[0]), 4),
                "evidence": round(float(rho[1]), 4),
                "completeness": round(float(rho[2]), 4),
            },
            "branch_uncertainties": {
                "temporal": round(float(out["u_T"][0].item()), 4),
                "evidence": round(float(out["u_E"][0].item()), 4),
                "completeness": round(float(out["u_C"][0].item()), 4),
            },
            "conflict_score": round(float(out["kappa"][0].item()), 4),
            "inter_branch_conflict": round(float(out["C_max"][0].item()), 4),
            "conflict_inflation": round(float(out["gamma"][0].item()), 4),
            "missingness_rate": round(float(out["missing_rate"][0].item()), 4),
            "mean_staleness": round(float(out["mean_staleness"][0].item()), 4),
            "derived_egfr": round(float(egfr_val), 2),
            "attribution_shares": {
                comp: round(float(val), 4)
                for comp, val in zip(ATTRIBUTION_COMPONENTS, shares_list)
            },
            "doubt_breakdown": {
                comp: round(float(val), 4)
                for comp, val in zip(ATTRIBUTION_COMPONENTS, breakdown_list)
            },
            "policy_action": action_info,
            "voi_top_tests": voi_ranked,
            "retrieved_rules": retrieved_rules,
            "safety_audit": safety_audit,
            "constrained_explanation": explanation,
        }
