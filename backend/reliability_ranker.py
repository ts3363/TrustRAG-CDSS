import datetime
import math


class ReliabilityRanker:
    def __init__(self, current_year=None, decay_rate=0.04):
        self.current_year = current_year if current_year is not None else datetime.date.today().year
        self.decay_rate = decay_rate
        
        # Weights for the reliability components (must sum to 1.0)
        self.w_similarity = 0.40
        self.w_credibility = 0.30
        self.w_recency = 0.15
        self.w_clinical = 0.15

    def calculate_recency_score(self, pub_year):
        """Calculates exponential decay score based on document age."""
        if pub_year is None:
            return 0.5  # Default middle score if year is missing
        
        age = max(0, self.current_year - pub_year)
        # Exponential decay: e^(-lambda * age)
        return math.exp(-self.decay_rate * age)

    def calculate_clinical_relevance(self, doc, patient_data):
        """
        Evaluate how directly the document content aligns with patient clinical state:
        - Check patient age, symptoms, vitals, lab results.
        """
        patient_data = patient_data or {}
        relevance_score = 0.0
        content_lower = doc.get("content", "").lower()
        keywords = [k.lower() for k in doc.get("keywords", [])]
        
        # 1. Symptom matching
        symptoms = patient_data.get("symptoms") or []
        symptoms_lower = [s.lower() for s in symptoms]
        matched_symptoms = 0
        for sym_lower in symptoms_lower:
            if sym_lower in content_lower or any(sym_lower in kw for kw in keywords):
                matched_symptoms += 1
        if symptoms_lower:
            relevance_score += 0.3 * (matched_symptoms / len(symptoms_lower))

        # 2. Vitals/Lab triggers matching document context
        vitals = patient_data.get("vitals") or {}
        labs = patient_data.get("labs") or {}
        history = patient_data.get("history") or []
        history_lower = [h.lower() for h in history]
        
        # Check hypertension triggers
        sbp = vitals.get("systolic_bp")
        dbp = vitals.get("diastolic_bp")
        if (sbp is not None and sbp >= 140) or (dbp is not None and dbp >= 90):
            if "hypertension" in content_lower or "blood pressure" in content_lower:
                relevance_score += 0.2
                
        # Check diabetes triggers
        fbg = labs.get("fasting_glucose")
        hba1c = labs.get("hba1c")
        if (
            (fbg is not None and fbg >= 126)
            or (hba1c is not None and hba1c >= 6.5)
            or any("diabetes" in h for h in history_lower)
        ):
            if "diabetes" in content_lower or "metformin" in content_lower or "glucose" in content_lower:
                relevance_score += 0.2
                
        # Check heart failure triggers
        lvef = vitals.get("lvef")
        bnp = labs.get("bnp") if labs.get("bnp") is not None else labs.get("nt_probnp")
        if (
            (lvef is not None and lvef <= 40)
            or (bnp is not None and bnp >= 125)
            or any("heart failure" in h for h in history_lower)
        ):
            if "heart failure" in content_lower or "lvef" in content_lower or "arni" in content_lower or "hfref" in content_lower:
                relevance_score += 0.2

        # Check asthma/oxygen triggers
        spo2 = vitals.get("spo2")
        rr = vitals.get("resp_rate")
        if (
            (spo2 is not None and spo2 < 93)
            or (rr is not None and rr > 24)
            or any("asthma" in s or "wheezing" in s for s in symptoms_lower)
            or any("asthma" in h for h in history_lower)
        ):
            if "asthma" in content_lower or "exacerbation" in content_lower or "saba" in content_lower or "albuterol" in content_lower:
                relevance_score += 0.2
                
        # 3. Demographic/History match
        age = patient_data.get("age")
        if age is not None:
            if age >= 80 and "80 years" in content_lower:
                relevance_score += 0.1
            elif age >= 55 and "55 years" in content_lower:
                relevance_score += 0.1
            elif age < 55 and "under 55" in content_lower:
                relevance_score += 0.1
                
        matched_history = 0
        for hist_lower in history_lower:
            if hist_lower in content_lower:
                matched_history += 1
        if history_lower:
            relevance_score += 0.2 * (matched_history / len(history_lower))
            
        return min(1.0, relevance_score)

    def rank(self, retrieved_docs, patient_data):
        """
        Scores and ranks the retrieved documents based on multidimensional reliability.
        Returns a list of documents sorted by reliability score.
        """
        ranked_docs = []
        
        for doc in retrieved_docs:
            similarity = doc.get("hybrid_score", 0.5)
            credibility = doc.get("source_credibility", 0.8)
            pub_year = doc.get("publication_year")
            
            # Calculate component scores
            recency = self.calculate_recency_score(pub_year)
            clinical = self.calculate_clinical_relevance(doc, patient_data)
            
            # Compute reliability score
            reliability = (
                self.w_similarity * similarity +
                self.w_credibility * credibility +
                self.w_recency * recency +
                self.w_clinical * clinical
            )
            
            scored_doc = doc.copy()
            scored_doc["reliability_breakdown"] = {
                "similarity": float(similarity),
                "credibility": float(credibility),
                "recency": float(recency),
                "clinical_relevance": float(clinical)
            }
            scored_doc["reliability_score"] = float(reliability)
            ranked_docs.append(scored_doc)
            
        # Re-sort by reliability score descending
        ranked_docs.sort(key=lambda x: x["reliability_score"], reverse=True)
        return ranked_docs

if __name__ == "__main__":
    # Self-test code
    ranker = ReliabilityRanker()
    mock_docs = [
        {
            "id": "DOC-001",
            "title": "NICE Guidelines",
            "content": "First-line beta blockers or ACE inhibitors for heart failure",
            "source_credibility": 0.98,
            "publication_year": 2023,
            "hybrid_score": 0.85,
            "keywords": ["heart failure", "ace inhibitor"]
        },
        {
            "id": "DOC-009",
            "title": "Old Journal Article",
            "content": "Using Metformin for renal patients in diabetes care",
            "source_credibility": 0.88,
            "publication_year": 2012,
            "hybrid_score": 0.70,
            "keywords": ["metformin", "diabetes"]
        }
    ]
    patient = {
        "age": 65,
        "symptoms": ["shortness of breath", "fatigue"],
        "vitals": {"lvef": 35},
        "labs": {"nt_probnp": 400},
        "history": ["Heart Failure"]
    }
    
    results = ranker.rank(mock_docs, patient)
    print("Ranked Documents:")
    for doc in results:
        print(f"- [{doc['id']}] {doc['title']}")
        print(f"  Reliability Score: {doc['reliability_score']:.4f}")
        print(f"  Breakdown: {doc['reliability_breakdown']}")
