import logging
import os
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure repository root and backend dir are importable regardless of CWD
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BACKEND_DIR)
for _p in (REPO_ROOT, BACKEND_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from retriever import HybridRetriever
from reliability_ranker import ReliabilityRanker
from llm_generator import ClinicalGenerator
from hallucination_detector import HallucinationDetector
from tricmednet.app.inference_service import TriCMedNetInferenceService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("trustrag.api")

app = FastAPI(
    title="TrustRAG-CDSS API",
    description="Reliability-Aware Retrieval-Augmented Clinical Decision Support System",
)

# Initialize modules globally
logger.info("Initializing TrustRAG-CDSS Modules...")
retriever = HybridRetriever()
ranker = ReliabilityRanker()
generator = ClinicalGenerator()
hallucination_detector = HallucinationDetector(dense_retriever=retriever)
tricmednet_service = TriCMedNetInferenceService()
logger.info("Modules Initialized Successfully!")


# Define Pydantic Models for request validation
class Vitals(BaseModel):
    systolic_bp: Optional[float] = Field(default=None, ge=0, le=350)
    diastolic_bp: Optional[float] = Field(default=None, ge=0, le=250)
    heart_rate: Optional[float] = Field(default=None, ge=0, le=350)
    resp_rate: Optional[float] = Field(default=None, ge=0, le=120)
    spo2: Optional[float] = Field(default=None, ge=0, le=100)
    temperature: Optional[float] = Field(default=None, ge=20, le=115)
    lvef: Optional[float] = Field(default=None, ge=0, le=100)
    pef: Optional[float] = Field(default=None, ge=0, le=1000)
    map: Optional[float] = Field(default=None, ge=0, le=300)


class Labs(BaseModel):
    fasting_glucose: Optional[float] = Field(default=None, ge=0)
    hba1c: Optional[float] = Field(default=None, ge=0, le=30)
    nt_probnp: Optional[float] = Field(default=None, ge=0)
    bnp: Optional[float] = Field(default=None, ge=0)
    egfr: Optional[float] = Field(default=None, ge=0, le=300)
    creatinine: Optional[float] = Field(default=None, ge=0)
    potassium: Optional[float] = Field(default=None, ge=0, le=20)
    lactate: Optional[float] = Field(default=None, ge=0)
    wbc: Optional[float] = Field(default=None, ge=0)
    platelets: Optional[float] = Field(default=None, ge=0)


class PatientData(BaseModel):
    age: Optional[int] = Field(default=None, ge=0, le=130)
    gender: Optional[str] = None
    symptoms: List[str] = Field(default_factory=list)
    history: List[str] = Field(default_factory=list)
    medications: List[str] = Field(default_factory=list)
    proposed_medications: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)
    vitals: Optional[Vitals] = None
    labs: Optional[Labs] = None
    visits: Optional[List[Dict[str, Any]]] = None
    notes: Optional[str] = None


@app.get("/api/health")
def health_check():
    """Lightweight healthcheck endpoint for container orchestrators and launchers."""
    return {
        "status": "ok",
        "corpus_size": len(retriever.documents),
        "dense_retrieval": bool(retriever.dense_available),
        "llm_online": bool(generator.has_gemini),
        "tricmednet_checkpoint": bool(tricmednet_service.checkpoint_loaded),
    }


@app.post("/api/tricmednet/predict")
def tricmednet_predict(patient: PatientData):
    """Run calibrated TriC-MedNet three-branch inference, VoI test ranking, and DDI safety audit."""
    try:
        return tricmednet_service.predict(patient.model_dump())
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error during TriC-MedNet prediction")
        raise HTTPException(status_code=500, detail="Internal error during TriC-MedNet inference.")


@app.post("/api/diagnose")
def diagnose(patient: PatientData):
    """
    Main TrustRAG-CDSS Pipeline:
    1. Extract query from patient data.
    2. Hybrid Retrieve.
    3. Reliability Rank.
    4. LLM Generate.
    5. Hallucination Check + Auto-Reflection.
    6. TriC-MedNet Three-Branch Inference & Deterministic DDI Guardrail.
    """
    try:
        patient_dict = patient.model_dump()
        
        # 1. Formulate Search Query
        query_parts = []
        if patient.symptoms:
            query_parts.extend(patient.symptoms)
        if patient.history:
            query_parts.extend(patient.history)
        if patient.notes:
            query_parts.append(patient.notes)
            
        # Add vital/lab triggers to query explicitly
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
            logger.info("Self-Correcting RAG: Unsupported claims detected. Attempting rewrite...")
            report_text = generator.rewrite_report(report_text, verification_results["claims"], patient_dict, ranked_docs)
            verification_results = hallucination_detector.verify_report(report_text, ranked_docs)
            
        # 7. TriC-MedNet Neural Inference (Three-branch temporal/conflict/missingness + DDI verifier)
        tricmednet_result = tricmednet_service.predict(patient_dict)

        # 8. Multi-Agent Peer Review & Pharmacovigilance (Critic Agent + Always-On Deterministic DDI Guard)
        review_sections = []
        if generator.has_gemini:
            logger.info("Multi-Agent Review: Running Critic Agent for Pharmacovigilance...")
            review_notes = generator.critic_review(report_text, patient_dict, ranked_docs)
            if review_notes:
                review_sections.append(review_notes)

        if tricmednet_result["safety_audit"]["alerts"]:
            alert_lines = "\n".join(
                f"- **[{al['severity']}] {al['drugs']}**: {al['message']}"
                for al in tricmednet_result["safety_audit"]["alerts"]
            )
            review_sections.append(alert_lines)

        if review_sections:
            report_text += "\n\n## 🧑‍⚕️ SENIOR REVIEWER'S NOTES & SAFETY CHECK\n" + "\n\n".join(review_sections)
        
        # Calculate overall system confidence
        avg_reliability = sum(d["reliability_score"] for d in ranked_docs) / len(ranked_docs) if ranked_docs else 0.0
        confidence_score = avg_reliability * verification_results["grounding_rate"]
        
        return {
            "status": "success",
            "search_query": search_query,
            "evidence": ranked_docs,
            "report": report_text,
            "verification": verification_results,
            "confidence_score": confidence_score,
            "is_offline_mode": not generator.has_gemini,
            "tricmednet": tricmednet_result,
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("Error during clinical diagnosis pipeline")
        raise HTTPException(status_code=500, detail="Internal error during clinical diagnosis.")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    patient_data: PatientData
    evidence: List[Dict[str, Any]]
    chat_history: List[ChatMessage]
    user_message: str


@app.post("/api/chat")
def chat(request: ChatRequest):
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
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error during clinical chat generation")
        raise HTTPException(status_code=500, detail="Internal error during clinical chat.")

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
