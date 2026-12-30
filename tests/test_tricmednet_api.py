"""Integration tests for FastAPI TriC-MedNet endpoints and upgraded dashboard UI."""

import os
import sys
from fastapi.testclient import TestClient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(REPO_ROOT, "backend")
for p in (REPO_ROOT, BACKEND_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import app

client = TestClient(app)


def test_dashboard_html_contains_tricmednet_elements():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "tricmednet-panel" in resp.text
    assert "branch-reliability-chart" in resp.text
    assert "doubt-attribution-chart" in resp.text
    assert "visits-container" in resp.text


def test_tricmednet_predict_longitudinal_and_safety():
    payload = {
        "age": 71,
        "gender": "Male",
        "symptoms": ["fever", "hypotension", "oliguria"],
        "history": ["Sepsis", "Acute Kidney Injury"],
        "medications": ["metformin", "lisinopril", "spironolactone"],
        "proposed_medications": ["metformin", "lisinopril", "spironolactone"],
        "allergies": ["penicillin"],
        "vitals": {"systolic_bp": 84, "diastolic_bp": 50, "heart_rate": 118, "spo2": 91, "map": 61},
        "labs": {"creatinine": 2.9, "potassium": 5.8, "lactate": 4.6},
        "visits": [
            {"hour": 12, "map": 72, "hr": 98, "lactate": 2.3, "creatinine": 1.6, "potassium": 4.5},
            {"hour": 24, "map": 66, "hr": 108, "lactate": 3.4, "creatinine": 2.2, "potassium": 4.9},
            {"hour": 47, "map": 61, "hr": 118, "lactate": 4.6, "creatinine": 2.9, "potassium": 5.8},
        ],
    }
    resp = client.post("/api/tricmednet/predict", json=payload)
    assert resp.status_code == 200
    tm = resp.json()

    assert 0.0 <= tm["mortality_risk"] <= 1.0
    assert 0.0 <= tm["epistemic_uncertainty"] <= 1.0
    assert abs(sum(tm["attribution_shares"].values()) - 1.0) < 1e-2
    assert tm["policy_action"]["action"] in {"predict", "order_test", "re_retrieve", "abstain"}
    assert len(tm["voi_top_tests"]) > 0
    assert len(tm["retrieved_rules"]) == 8
    assert tm["safety_audit"]["safe"] is False
    assert tm["safety_audit"]["num_alerts"] >= 2


def test_diagnose_endpoint_includes_tricmednet_and_legacy_fields():
    payload = {
        "age": 68,
        "gender": "Female",
        "symptoms": ["shortness of breath", "ankle swelling"],
        "history": ["Heart Failure"],
        "medications": ["lisinopril", "spironolactone"],
        "allergies": ["penicillin"],
        "vitals": {"systolic_bp": 110, "diastolic_bp": 70, "heart_rate": 92, "spo2": 93, "lvef": 30},
        "labs": {"creatinine": 2.4, "potassium": 5.9, "nt_probnp": 2800},
    }
    resp = client.post("/api/diagnose", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert "report" in data
    assert "evidence" in data
    assert "verification" in data
    assert "confidence_score" in data
    assert "tricmednet" in data
    assert data["tricmednet"]["safety_audit"]["num_alerts"] >= 1


def test_tricmednet_ddi_normalizes_dosages_and_allergy_aliases():
    payload = {
        "age": 68,
        "gender": "Female",
        "symptoms": ["shortness of breath"],
        "history": ["Heart Failure"],
        "medications": ["Lisinopril 10mg daily", "Spironolactone 25mg", "Aspirin 81mg"],
        "allergies": ["NSAIDs", "Aspirin (causes rash)"],
        "vitals": {"systolic_bp": 115, "diastolic_bp": 70, "heart_rate": 85},
        "labs": {"creatinine": 1.2, "potassium": 4.5},
    }
    resp = client.post("/api/tricmednet/predict", json=payload)
    assert resp.status_code == 200
    audit = resp.json()["safety_audit"]
    assert audit["safe"] is False
    alert_drugs = {a["drugs"] for a in audit["alerts"]}
    assert "spironolactone + lisinopril" in alert_drugs
    assert "aspirin" in alert_drugs


def test_tricmednet_malformed_visits_and_null_vitals_do_not_500():
    payload = {
        "age": 55,
        "gender": "Male",
        "symptoms": ["fatigue"],
        "vitals": None,
        "labs": None,
        "visits": [
            {"hour": "bad", "map": "not-a-number", "hr": 90},
            {"hour": 100, "lactate": 2.5},
        ],
    }
    resp = client.post("/api/tricmednet/predict", json=payload)
    assert resp.status_code == 200
    tm = resp.json()
    assert 0.0 <= tm["mortality_risk"] <= 1.0
    assert 0.0 <= tm["epistemic_uncertainty"] <= 1.0
