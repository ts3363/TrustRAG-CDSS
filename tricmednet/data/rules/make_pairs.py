"""Programmatic patient-rule evaluator generating applicability, unknown, and conflict labels."""

import json
import operator
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from tricmednet.data.harmonize import FEATURE_INDEX, compute_ckd_epi_egfr


OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}

# Label integers for PCER applicability head:
# 0: supports (applies & recommend), 1: contradicts (applies & avoid or conflicts), 2: not_applicable
LABEL_SUPPORTS = 0
LABEL_CONTRADICTS = 1
LABEL_NOT_APPLICABLE = 2


def load_rules(rules_path: Optional[str | Path] = None) -> List[dict]:
    if rules_path is None:
        rules_path = Path(__file__).resolve().parent / "rules.json"
    with open(rules_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_patient_feature_dict(raw_last_row: np.ndarray, s_raw_row: np.ndarray) -> Dict[str, Optional[float]]:
    """
    Build a feature dictionary from raw <=48h last-observed features + static vars + CKD-EPI eGFR.
    Missing features remain None so rule checks explicitly flag 'unknown'.
    """
    feats: Dict[str, Optional[float]] = {}
    for name, idx in FEATURE_INDEX.items():
        val = float(raw_last_row[idx])
        feats[name] = None if np.isnan(val) else val

    age = float(s_raw_row[0])
    is_female = bool(s_raw_row[1] > 0.5)
    feats["age"] = age
    feats["is_female"] = 1.0 if is_female else 0.0

    # Derive eGFR via CKD-EPI only if creatinine was actually observed
    creat = feats.get("creatinine")
    feats["egfr"] = compute_ckd_epi_egfr(creat, age, is_female) if creat is not None else None
    return feats


def evaluate_rule_for_patient(rule: dict, patient_feats: Dict[str, Optional[float]]) -> str:
    """
    Evaluate a single structured rule on a patient's observed feature dict.
    Returns one of: 'applies', 'not_applicable', 'unknown'.
    """
    saw_unknown = False
    for cond in rule.get("conditions", []):
        feat_name = cond["feature"]
        op_fn = OPS[cond["op"]]
        threshold = float(cond["value"])
        val = patient_feats.get(feat_name)
        if val is None:
            saw_unknown = True
            continue
        if not op_fn(float(val), threshold):
            # Even if another condition is missing, one falsified condition makes rule not_applicable
            return "not_applicable"
    return "unknown" if saw_unknown else "applies"


def label_patient_passages(
    passages: List[dict],
    patient_feats: Dict[str, Optional[float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Label a list of k passages for a given patient:
      app_labels:      [k] int64 in {0 (supports), 1 (contradicts), 2 (not_applicable)}
      unknown_mask:    [k] float32 (1.0 if required feature is missing -> label unknown, 0.0 otherwise)
      conflict_matrix: [k, k] float32 (1.0 iff i != j, both 'applies', same target, opposite rec)
    """
    k = len(passages)
    app_labels = np.full(k, LABEL_NOT_APPLICABLE, dtype=np.int64)
    unknown_mask = np.zeros(k, dtype=np.float32)
    statuses: List[str] = []

    for j, p in enumerate(passages):
        if "conditions" not in p:
            statuses.append("not_applicable")
            app_labels[j] = LABEL_NOT_APPLICABLE
            continue

        status = evaluate_rule_for_patient(p, patient_feats)
        statuses.append(status)
        if status == "unknown":
            unknown_mask[j] = 1.0
            app_labels[j] = LABEL_NOT_APPLICABLE
        elif status == "not_applicable":
            app_labels[j] = LABEL_NOT_APPLICABLE
        else:
            rec = p.get("recommendation", "recommend")
            app_labels[j] = LABEL_CONTRADICTS if rec == "avoid" else LABEL_SUPPORTS

    conflict_matrix = np.zeros((k, k), dtype=np.float32)
    for i in range(k):
        if statuses[i] != "applies":
            continue
        ti = passages[i].get("target", "")
        ri = passages[i].get("recommendation", "")
        for j in range(i + 1, k):
            if statuses[j] != "applies":
                continue
            tj = passages[j].get("target", "")
            rj = passages[j].get("recommendation", "")
            if ti and ti == tj and ri and rj and ri != rj:
                conflict_matrix[i, j] = 1.0
                conflict_matrix[j, i] = 1.0

    return app_labels, unknown_mask, conflict_matrix
