import unittest
import os
import sys

# Ensure backend is on sys.path
backend_path = os.path.join(os.path.dirname(__file__), "..", "backend")
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from fastapi.testclient import TestClient
from app import app
from reliability_ranker import ReliabilityRanker
from hallucination_detector import HallucinationDetector
from llm_generator import ClinicalGenerator

class TestTrustRAGPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_evidence_endpoint(self):
        """Verify that clinical evidence corpus loads properly."""
        response = self.client.get("/api/evidence")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("evidence", data)
        self.assertGreater(len(data["evidence"]), 0)

    def test_frontend_index_serving(self):
        """Verify that root serves the frontend HTML."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertTrue("TrustRAG" in response.text or "Clinical" in response.text)

    def test_reliability_ranker_exponential_decay(self):
        """Verify that older guidelines decay appropriately."""
        ranker = ReliabilityRanker(current_year=2026, decay_rate=0.04)
        score_recent = ranker.calculate_recency_score(2026)
        score_old = ranker.calculate_recency_score(2016)
        self.assertEqual(score_recent, 1.0)
        self.assertLess(score_old, score_recent)
        self.assertEqual(round(score_old, 2), 0.67)

    def test_diagnosis_endpoint_structure(self):
        """Verify diagnosis pipeline returns expected schema."""
        payload = {
            "age": 62,
            "gender": "Male",
            "symptoms": ["shortness of breath", "fatigue"],
            "history": ["hypertension"],
            "medications": ["lisinopril"],
            "allergies": ["penicillin"],
            "vitals": {
                "systolic_bp": 145,
                "diastolic_bp": 92,
                "heart_rate": 78
            },
            "labs": {
                "hba1c": 6.8
            }
        }
        response = self.client.post("/api/diagnose", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("report", data)
        self.assertIn("evidence", data)
        self.assertIn("verification", data)
        self.assertIn("confidence_score", data)

    def test_health_endpoint(self):
        """Verify lightweight healthcheck endpoint returns expected status fields."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["corpus_size"], 0)
        self.assertIn("tricmednet_checkpoint", data)

    def test_ranker_handles_null_vitals_and_substring_history(self):
        """Ensure ReliabilityRanker handles None vitals/labs and case-insensitive substring matching."""
        ranker = ReliabilityRanker(current_year=2026)
        doc = {
            "id": "DOC-005",
            "title": "ADA Diabetes",
            "content": "Metformin is first-line therapy for type 2 diabetes.",
            "source_credibility": 0.95,
            "publication_year": 2024,
            "hybrid_score": 0.8,
            "keywords": ["diabetes", "metformin"],
        }
        patient = {
            "age": 60,
            "symptoms": ["Severe wheezing"],
            "history": ["Type 2 Diabetes"],
            "vitals": None,
            "labs": None,
        }
        ranked = ranker.rank([doc], patient)
        self.assertEqual(len(ranked), 1)
        self.assertGreater(ranked[0]["reliability_breakdown"]["clinical_relevance"], 0.0)

    def test_offline_rules_zero_egfr_contraindicates_metformin(self):
        """Verify eGFR=0 is not treated as falsy/normal and contraindicates Metformin."""
        gen = ClinicalGenerator(api_key="")
        docs = [
            {"id": "DOC-004", "title": "WHO Diabetes", "source": "WHO", "source_credibility": 1.0, "content": "HbA1c >= 6.5%"},
            {"id": "DOC-005", "title": "ADA", "source": "ADA", "source_credibility": 0.95, "content": "Metformin first-line"},
            {"id": "DOC-009", "title": "Renal", "source": "KDIGO", "source_credibility": 0.95, "content": "eGFR < 30 contraindicated"},
        ]
        patient = {
            "age": 65,
            "history": ["Type 2 Diabetes"],
            "labs": {"hba1c": 8.0, "egfr": 0},
            "vitals": {},
        }
        report = gen.generate_report_offline_rules(patient, docs)
        self.assertIn("CONTRAINDICATED", report)
        self.assertNotIn("Initiate Metformin 500mg", report)

    def test_hallucination_detector_empty_evidence_and_batch(self):
        """Verify HallucinationDetector handles empty evidence safely without crashing."""
        det = HallucinationDetector()
        res = det.verify_report("Initiate metformin 500mg daily for diabetes management.", [])
        self.assertEqual(res["metrics"]["unsupported"], 1)
        self.assertTrue(res["hallucination_detected"])

if __name__ == "__main__":
    unittest.main()
