"""DDI / allergy / physiological safety checker and attribution-constrained explanation builder."""

import re
from typing import Dict, List, Optional, Tuple

from tricmednet.models.attribution import ATTRIBUTION_COMPONENTS


# Curated DDInter / RxNorm-style severe interaction knowledge base
DDI_INTERACTIONS: List[Tuple[str, str, str, str]] = [
    ("spironolactone", "lisinopril", "High", "Dual RAAS/potassium-sparing blockade increases severe hyperkalaemia risk."),
    ("spironolactone", "enalapril", "High", "Dual RAAS/potassium-sparing blockade increases severe hyperkalaemia risk."),
    ("spironolactone", "sacubitril", "High", "Requires strict potassium <= 5.0 mmol/L and renal monitoring."),
    ("lisinopril", "losartan", "Critical", "Dual ACEi + ARB blockade is contraindicated due to renal failure and hyperkalaemia."),
    ("vancomycin", "piperacillin-tazobactam", "Moderate", "Synergistic nephrotoxicity risk; monitor daily creatinine and urine output."),
    ("vancomycin", "furosemide", "Moderate", "Concurrent loop diuretic + vancomycin elevates AKI risk."),
    ("metformin", "furosemide", "Moderate", "Volume depletion can precipitate renal impairment and metformin lactic acidosis."),
    ("norepinephrine", "metoprolol", "High", "Beta-blocker opposes vasopressor support in hypotensive shock."),
    ("heparin", "aspirin", "Moderate", "Additive bleeding risk; verify platelet count >= 50 x 10^9/L."),
]

ALLERGY_CLASSES: Dict[str, List[str]] = {
    "penicillin": ["amoxicillin", "ampicillin", "piperacillin-tazobactam"],
    "sulfa": ["furosemide", "sulfamethoxazole", "chlorthalidone"],
    "acei": ["lisinopril", "enalapril", "ramipril"],
    "beta-blocker": ["metoprolol", "carvedilol", "bisoprolol", "labetalol"],
    "nsaid": ["ibuprofen", "ketorolac", "aspirin", "naproxen"],
}

ALLERGY_ALIASES: Dict[str, str] = {
    "penicillins": "penicillin",
    "sulfas": "sulfa",
    "sulfonamide": "sulfa",
    "sulfonamides": "sulfa",
    "ace inhibitor": "acei",
    "ace inhibitors": "acei",
    "beta blockers": "beta-blocker",
    "beta-blockers": "beta-blocker",
    "beta blocker": "beta-blocker",
    "nsaids": "nsaid",
}

_KNOWN_COMPOUND_DRUGS = {
    "piperacillin tazobactam": "piperacillin-tazobactam",
    "sacubitril valsartan": "sacubitril",
}

_DOSAGE_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*(?:mg|mcg|g|ml|units?|iu|meq|%)?\b"
    r"|\b(?:po|iv|im|sq|sc|prn|qd|bid|tid|qid|daily|twice|once|inhaler|tablet|capsule|oral|orally|succinate|tartrate)\b",
    re.IGNORECASE,
)


def normalize_drug_name(raw: str) -> str:
    """Normalize a medication string such as 'Lisinopril 10mg daily' -> 'lisinopril'."""
    text = re.sub(r"\([^)]*\)", " ", str(raw or "")).strip().lower()
    text = _DOSAGE_RE.sub(" ", text)
    text = re.sub(r"[^a-z0-9\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -")
    if text in _KNOWN_COMPOUND_DRUGS:
        return _KNOWN_COMPOUND_DRUGS[text]
    if "piperacillin" in text and "tazobactam" in text:
        return "piperacillin-tazobactam"
    if "sacubitril" in text:
        return "sacubitril"
    return text.split()[0] if text else ""


def normalize_allergy_name(raw: str) -> str:
    """Normalize an allergy string such as 'Aspirin (causes rash)' -> 'aspirin' or 'NSAIDs' -> 'nsaid'."""
    text = re.sub(r"\([^)]*\)", " ", str(raw or "")).strip().lower()
    text = re.sub(r"[^a-z0-9\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -")
    return ALLERGY_ALIASES.get(text, text)


class PharmacovigilanceVerifier:
    """Deterministic DDI, allergy cross-reactivity, and physiological contraindication auditor."""

    def audit(
        self,
        proposed_meds: List[str],
        active_meds: Optional[List[str]] = None,
        allergies: Optional[List[str]] = None,
        patient_feats: Optional[Dict[str, Optional[float]]] = None,
    ) -> Dict[str, object]:
        active = {normalize_drug_name(m) for m in (active_meds or []) if normalize_drug_name(m)}
        proposed = {normalize_drug_name(m) for m in proposed_meds if normalize_drug_name(m)}
        all_meds = active | proposed
        allergy_set = {normalize_allergy_name(a) for a in (allergies or []) if normalize_allergy_name(a)}
        feats = patient_feats or {}

        alerts: List[Dict[str, str]] = []
        seen_keys = set()

        def _add_alert(alert_type: str, severity: str, drugs: str, message: str) -> None:
            key = (alert_type, drugs, message)
            if key not in seen_keys:
                seen_keys.add(key)
                alerts.append({"type": alert_type, "severity": severity, "drugs": drugs, "message": message})

        # 1. Pairwise Drug-Drug Interactions
        for d1, d2, sev, msg in DDI_INTERACTIONS:
            if d1 in all_meds and d2 in all_meds and (d1 in proposed or d2 in proposed):
                _add_alert("DDI", sev, f"{d1} + {d2}", msg)

        # 2. Allergy cross-reactivity
        for allergy in allergy_set:
            for med in proposed:
                if allergy == med or allergy in med or med in allergy:
                    _add_alert(
                        "Allergy",
                        "Critical",
                        med,
                        f"Direct allergen match for documented allergy '{allergy}'.",
                    )
                elif allergy in ALLERGY_CLASSES and med in ALLERGY_CLASSES[allergy]:
                    _add_alert(
                        "Allergy",
                        "Critical",
                        med,
                        f"Class cross-reactivity with documented '{allergy}' allergy.",
                    )

        # 3. Physiological contraindications from <=48h labs/vitals
        egfr = feats.get("egfr")
        k = feats.get("potassium")
        map_v = feats.get("map")
        lac = feats.get("lactate")

        if egfr is not None and egfr < 30:
            for med in ("metformin", "lisinopril", "enalapril"):
                if med in proposed:
                    _add_alert(
                        "Renal",
                        "Critical",
                        med,
                        f"{med} contraindicated at eGFR {egfr:.1f} < 30 mL/min/1.73m2.",
                    )

        if k is not None and k > 5.5:
            for med in ("spironolactone", "lisinopril", "enalapril", "sacubitril"):
                if med in proposed:
                    _add_alert(
                        "Electrolyte",
                        "Critical",
                        med,
                        f"{med} contraindicated during hyperkalaemia (K+ = {k:.2f} mmol/L > 5.5).",
                    )

        if map_v is not None and map_v < 65:
            for med in ("metoprolol", "carvedilol", "bisoprolol", "furosemide"):
                if med in proposed:
                    _add_alert(
                        "Hemodynamic",
                        "High",
                        med,
                        f"Avoid {med} during hypotension (MAP = {map_v:.1f} mmHg < 65).",
                    )

        if lac is not None and lac >= 4.0 and "metformin" in proposed:
            _add_alert(
                "Metabolic",
                "Critical",
                "metformin",
                f"Metformin contraindicated in severe hyperlactataemia (lactate = {lac:.2f} mmol/L >= 4.0).",
            )

        return {
            "safe": len(alerts) == 0,
            "num_alerts": len(alerts),
            "alerts": alerts,
        }


def format_constrained_explanation(
    prediction_prob: float,
    uncertainty: float,
    attribution_shares: List[float],
    action_info: Dict[str, object],
    safety_audit: Dict[str, object],
    evidence_ids: Optional[List[str]] = None,
) -> str:
    """
    Generate structured clinical explanation strictly bounded by TriC-MedNet's
    evidential outputs, attribution decomposition, and safety verifier.
    """
    shares_map = {
        comp: round(float(val) * 100.0, 1)
        for comp, val in zip(ATTRIBUTION_COMPONENTS, attribution_shares)
    }
    dominant = max(shares_map, key=shares_map.get)
    cites = " ".join(f"[{eid}]" for eid in (evidence_ids or [])[:3])

    lines = [
        f"Predicted Mortality Risk: {prediction_prob:.1%} | Epistemic Uncertainty u': {uncertainty:.3f}",
        f"Policy Action: {action_info.get('action', 'predict').upper()} ({action_info.get('detail', '')})",
        f"Doubt Attribution: missing={shares_map['missing']}%, stale={shares_map['stale']}%, "
        f"conflict={shares_map['conflict']}%, retrieval={shares_map['retrieval']}%, inherent={shares_map['inherent']}% "
        f"(dominant driver: {dominant}).",
        f"Cited Guidelines: {cites if cites else '[None]'}",
    ]

    if safety_audit.get("safe", True):
        lines.append("Pharmacovigilance Audit: PASS (no severe DDI, allergy, or renal/electrolyte contraindications detected).")
    else:
        lines.append(f"Pharmacovigilance Audit: {safety_audit['num_alerts']} SAFETY ALERT(S):")
        for al in safety_audit["alerts"]:
            lines.append(f"  - [{al['severity']}] {al['drugs']}: {al['message']}")

    return "\n".join(lines)
