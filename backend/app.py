import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Dict, Optional, Any

from retriever import HybridRetriever
from reliability_ranker import ReliabilityRanker
from llm_generator import ClinicalGenerator
from hallucination_detector import HallucinationDetector

app = FastAPI(title="TrustRAG-CDSS API", description="Reliability-Aware Retrieval-Augmented Clinical Decision Support System")

# Initialize modules globally (with lazy loading if needed)
print("Initializing TrustRAG-CDSS Modules...")
retriever = HybridRetriever()
ranker = ReliabilityRanker()
generator = ClinicalGenerator()
hallucination_detector = HallucinationDetector(dense_retriever=retriever)
print("Modules Initialized Successfully!")

# Define Pydantic Models for request validation
class Vitals(BaseModel):
    systolic_bp: Optional[int] = None
    diastolic_bp: Optional[int] = None
    heart_rate: Optional[int] = None
    resp_rate: Optional[int] = None
    spo2: Optional[int] = None
    temperature: Optional[float] = None
    lvef: Optional[int] = None
    pef: Optional[int] = None

class Labs(BaseModel):
    fasting_glucose: Optional[float] = None
    hba1c: Optional[float] = None
    nt_probnp: Optional[float] = None
    bnp: Optional[float] = None
    egfr: Optional[float] = None

class PatientData(BaseModel):
    age: Optional[int] = None
    gender: Optional[str] = None
    symptoms: List[str] = []
    history: List[str] = []
    medications: List[str] = []
    allergies: List[str] = []
    vitals: Optional[Vitals] = None
    labs: Optional[Labs] = None
    notes: Optional[str] = None

@app.post("/api/diagnose")
async def diagnose(patient: PatientData):
    """
    Main TrustRAG-CDSS Pipeline:
    1. Extract query from patient data.
    2. Hybrid Retrieve.
    3. Reliability Rank.
    4. LLM Generate.
    5. Hallucination Check.
    """
    try:
        patient_dict = patient.model_dump()
        
        # 1. Formulate Search Query
        # Combine symptoms, history, and relevant notes
        query_parts = []
        if patient.symptoms:
            query_parts.extend(patient.symptoms)
        if patient.history:
            query_parts.extend(patient.history)
        if patient.notes:
            query_parts.append(patient.notes)
            
        # Add vital triggers to query explicitly
        if patient.vitals and patient.vitals.systolic_bp is not None and patient.vitals.systolic_bp >= 140:
            query_parts.append("hypertension")
        if patient.vitals and patient.vitals.lvef is not None and patient.vitals.lvef <= 40:
            query_parts.append("heart failure")
        if patient.labs and patient.labs.hba1c is not None and patient.labs.hba1c >= 6.5:
            query_parts.append("diabetes")
            
        search_query = " ".join(query_parts)
        if not search_query.strip():
            search_query = "general medical evaluation"

        # 2. Hybrid Retrieve (top 10 candidates)
        retrieved_docs = retriever.retrieve(search_query, top_k=10)
        
        # 3. Reliability Rank (sort and select top 5)
        ranked_docs = ranker.rank(retrieved_docs, patient_dict)[:5]
        
        # 4. Generate Clinical Report
        report_text = generator.generate(patient_dict, ranked_docs)
        if not report_text:
            raise HTTPException(status_code=500, detail="Failed to generate clinical report.")
            
        # 5. Hallucination Detection & Verification
        verification_results = hallucination_detector.verify_report(report_text, ranked_docs)
        
        # 6. Self-Correcting RAG (Auto-Reflection)
        if verification_results["metrics"]["unsupported"] > 0 and generator.has_gemini:
            print("Self-Correcting RAG: Unsupported claims detected. Attempting rewrite...")
            report_text = generator.rewrite_report(report_text, verification_results["claims"], patient_dict, ranked_docs)
            # Re-verify the corrected report
            verification_results = hallucination_detector.verify_report(report_text, ranked_docs)
            
        # 7. Multi-Agent Peer Review & Pharmacovigilance (Critic Agent)
        if generator.has_gemini:
            print("Multi-Agent Review: Running Critic Agent for Pharmacovigilance...")
            review_notes = generator.critic_review(report_text, patient_dict, ranked_docs)
            if review_notes:
                report_text += "\n\n## 🧑‍⚕️ SENIOR REVIEWER'S NOTES & SAFETY CHECK\n" + review_notes
        
        # Calculate overall system confidence
        # Confidence is a product of average evidence reliability and grounding rate
        avg_reliability = sum(d["reliability_score"] for d in ranked_docs) / len(ranked_docs) if ranked_docs else 0.0
        confidence_score = avg_reliability * verification_results["grounding_rate"]
        
        return {
            "status": "success",
            "search_query": search_query,
            "evidence": ranked_docs,
            "report": report_text,
            "verification": verification_results,
            "confidence_score": confidence_score,
            "is_offline_mode": not generator.has_gemini
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    patient_data: PatientData
    evidence: List[Dict[str, Any]]
    chat_history: List[ChatMessage]
    user_message: str

@app.post("/api/chat")
async def chat(request: ChatRequest):
    try:
        patient_dict = request.patient_data.model_dump()
        response = generator.generate_chat_response(
            patient_dict, 
            request.evidence, 
            [msg.model_dump() for msg in request.chat_history], 
            request.user_message
        )
        if not response:
            raise HTTPException(status_code=500, detail="Failed to generate chat response.")
        return {"response": response}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/evidence")
async def get_evidence():
    """Returns the full corpus (for the frontend explorer)."""
    return {"evidence": retriever.documents}

# Serve Frontend Static Files
# We mount the frontend directory so HTML/CSS/JS is accessible
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'frontend')
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(os.path.join(frontend_dir, 'index.html'))
else:
    @app.get("/")
    async def serve_index():
        return {"message": "TrustRAG-CDSS API is running. Frontend directory not found."}
