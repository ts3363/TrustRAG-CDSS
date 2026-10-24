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

if __name__ == "__main__":
    unittest.main()
