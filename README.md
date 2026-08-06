# TrustRAG-CDSS: Multi-Agent AI Clinical Decision Support System

TrustRAG-CDSS is a highly reliable, multi-agent Retrieval-Augmented Generation (RAG) framework featuring automated hallucination detection and pharmacovigilance safety guardrails for high-stakes clinical environments.

## 🚀 Key Features

*   **Self-Correcting Architecture**: Intercepts and automatically rewrites unsupported LLM hallucinations mid-flight to guarantee evidence-grounded outputs.
*   **Multi-Agent Safety Guard**: A dual-agent system featuring a Pharmacovigilance Critic that cross-references patient allergies and medications to prevent Adverse Drug Events (ADEs).
*   **Hybrid Semantic Retrieval**: Combines Dense Vector Embeddings (FAISS via `all-MiniLM-L6-v2`) and sparse keyword matching for precision ranking of trusted medical guidelines (e.g., WHO, NICE).
*   **Explainable AI (XAI) Dashboard**: A full-stack glassmorphism interface featuring sentence-level semantic alignment, interactive inline citations for 100% transparency, and Chart.js reliability telemetry.
*   **High-Availability Fallback**: A deterministic, offline Python rule-engine capable of safely parsing patient data and generating diagnostic reports if cloud LLM APIs experience downtime.
*   **Conversational Memory**: A context-aware clinical chat interface allowing healthcare professionals to interact with the LLM and query specific evidence sources seamlessly.

## 🛠️ Tech Stack

*   **Backend:** Python, FastAPI, Pydantic
*   **AI/ML:** FAISS, SentenceTransformers (`all-MiniLM-L6-v2`), NLTK, Google Gemini API (or local Ollama/LLaMA3)
*   **Frontend:** Vanilla JavaScript (ES6), HTML5, CSS3, Chart.js

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/TrustRAG-CDSS.git
   cd TrustRAG-CDSS/backend
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   # source .venv/bin/activate  # On Mac/Linux
   pip install -r requirements.txt
   ```

3. **Set up Environment Variables:**
   Create a `.env` file in the `backend/` directory and add your Gemini API Key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

4. **Run the Application:**
   ```bash
   python -m uvicorn app:app --host 127.0.0.1 --port 8080 --reload
   ```

5. **Access the Dashboard:**
   Open your browser and navigate to `http://127.0.0.1:8080`

## 🧠 Architecture Overview

1. **Retrieval**: User enters vitals/symptoms. The backend uses a Hybrid Search (FAISS + Keyword) to retrieve the top clinical guidelines.
2. **Generation**: The primary LLM generates a diagnostic report based *strictly* on the retrieved context.
3. **Verification**: The `HallucinationDetector` tokenizes the report and runs Cosine Similarity against the ground-truth evidence. If a claim scores below the threshold (0.30), the Auto-Reflection pipeline rewrites it.
4. **Critic Review**: The secondary Pharmacovigilance AI reviews the final safe draft against the patient's allergy and medication profiles to flag any contraindications.
5. **Presentation**: The final verified, peer-reviewed report is streamed to the XAI dashboard with inline citations.

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
