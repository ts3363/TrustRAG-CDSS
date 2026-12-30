"""Leakage-free clinical query builder strictly using <=48h observations."""

from typing import Dict, List, Optional
import numpy as np


def build_clinical_query(
    patient_feats: Dict[str, Optional[float]],
    medications: Optional[List[str]] = None,
    top_attended_features: Optional[List[str]] = None,
) -> str:
    """
    Construct retrieval query strictly from <=48h ICU measurements & demographics.
    NEVER reads discharge summaries, ICD codes, or post-48h outcomes.
    """
    terms: List[str] = []

    age = patient_feats.get("age")
    if age is not None:
        if age >= 55:
            terms.append("adult over 55")
        else:
            terms.append("adult under 55")

    lvef = patient_feats.get("lvef")
    bnp = patient_feats.get("bnp")
    if (lvef is not None and lvef <= 40) or (bnp is not None and bnp >= 400):
        terms.append("heart failure HFrEF reduced ejection fraction congestion BNP loop diuretic ACE inhibitor ARNI beta-blocker SGLT2")

    map_v = patient_feats.get("map")
    sbp = patient_feats.get("sbp")
    if map_v is not None and map_v < 65:
        terms.append("hypotension shock MAP norepinephrine vasopressor avoid beta-blocker")
    if sbp is not None and sbp >= 140:
        terms.append("hypertension systolic blood pressure ACE inhibitor calcium channel blocker")

    creat = patient_feats.get("creatinine")
    egfr = patient_feats.get("egfr")
    uo = patient_feats.get("urine_output")
    if (creat is not None and creat >= 1.8) or (egfr is not None and egfr < 45) or (uo is not None and uo < 30):
        terms.append("acute kidney injury AKI renal impairment eGFR creatinine avoid nephrotoxic metformin")

    k = patient_feats.get("potassium")
    if k is not None and k >= 5.2:
        terms.append("hyperkalaemia potassium spironolactone ACE inhibitor calcium gluconate")
    elif k is not None and k < 4.0:
        terms.append("hypokalaemia potassium replacement")

    lac = patient_feats.get("lactate")
    wbc = patient_feats.get("wbc")
    temp = patient_feats.get("temp")
    if (lac is not None and lac >= 2.0) or ((wbc is not None and wbc >= 12.0) and (temp is not None and temp >= 38.3)):
        terms.append("sepsis hypoperfusion lactate crystalloid antibiotics norepinephrine")

    spo2 = patient_feats.get("spo2")
    paco2 = patient_feats.get("paco2")
    if spo2 is not None and spo2 < 94:
        terms.append("hypoxemia oxygen saturation SpO2")
    if paco2 is not None and paco2 > 45:
        terms.append("hypercapnic respiratory acidosis")

    glu = patient_feats.get("glucose")
    if glu is not None and glu >= 180:
        terms.append("hyperglycaemia ICU insulin")
    elif glu is not None and glu < 70:
        terms.append("hypoglycaemia avoid insulin")

    trop = patient_feats.get("troponin")
    if trop is not None and trop >= 0.5:
        terms.append("myocardial injury troponin antiplatelet")

    if medications:
        terms.append("medications " + " ".join(medications[:5]))

    if top_attended_features:
        terms.append("focus " + " ".join(top_attended_features[:4]))

    if not terms:
        terms.append("ICU critical care guideline assessment vitals renal cardiac sepsis")

    return " ".join(terms)
