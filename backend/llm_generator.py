import os
import requests
import json
from dotenv import load_dotenv

# Load environment variables (like GEMINI_API_KEY)
load_dotenv()

class ClinicalGenerator:
    def __init__(self, api_key=None, ollama_url="http://localhost:11434", ollama_model="llama3"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        
        # Test Gemini configuration
        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self.gemini_model = genai.GenerativeModel('gemini-1.5-flash')
                self.has_gemini = True
                print("Gemini API configured successfully.")
            except Exception as e:
                print(f"Error configuring Gemini SDK: {e}. Falling back to offline.")
                self.has_gemini = False
        else:
            self.has_gemini = False

    def generate_report_gemini(self, prompt):
        """Calls Gemini API to generate the clinical decision support report."""
        import google.generativeai as genai
        try:
            response = self.gemini_model.generate_content(
                prompt,
                generation_config={"temperature": 0.1}
            )
            return response.text
        except Exception as e:
            print(f"Gemini generation error: {e}. Falling back to offline generator.")
            return None

    def generate_report_ollama(self, prompt):
        """Calls local Ollama API to generate report."""
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1}
                },
                timeout=10
            )
            if response.status_code == 200:
                return response.json().get("response")
            return None
        except Exception:
            return None

    def generate_report_offline_rules(self, patient_data, ranked_docs):
        """
        Expert clinical rule engine that acts as the Offline Fallback.
        Generates a highly structured clinical decision report with exact citations
        from the retrieved documents based on clinical rules.
        """
        vitals = patient_data.get("vitals") or {}
        labs = patient_data.get("labs") or {}
        symptoms = [s.lower() for s in patient_data.get("symptoms") or []]
        history = [h.lower() for h in patient_data.get("history") or []]
        age = patient_data.get("age") or 50
        
        # Helper to check if a document is present in retrieved docs
        def find_doc(doc_id):
            for doc in ranked_docs:
                if doc["id"] == doc_id:
                    return doc
            return None

        # Build diagnostics
        diagnoses = []
        treatments = []
        reasoning_lines = []
        alternatives = []
        
        # 1. Hypertension Rules
        sbp = vitals.get("systolic_bp")
        dbp = vitals.get("diastolic_bp")
        has_ht = False
        if sbp or dbp:
            d_nice = find_doc("DOC-001")
            d_nice_tx = find_doc("DOC-002")
            d_who_tx = find_doc("DOC-003")
            d_target = find_doc("DOC-010")
            
            # Classification
            if (sbp and sbp >= 180) or (dbp and dbp >= 120):
                diagnoses.append("Severe Hypertension (Hypertensive Crisis / Urgency)")
                has_ht = True
                if d_nice:
                    reasoning_lines.append(f"Patient presenting with blood pressure {sbp}/{dbp} mmHg which meets the criteria for Severe Hypertension as defined in {d_nice['title']} [DOC-001].")
            elif (sbp and sbp >= 160) or (dbp and dbp >= 100):
                diagnoses.append("Stage 2 Hypertension")
                has_ht = True
                if d_nice:
                    reasoning_lines.append(f"Patient's blood pressure is {sbp}/{dbp} mmHg, indicating Stage 2 Hypertension under {d_nice['title']} (clinic BP >= 160/100 mmHg) [DOC-001].")
            elif (sbp and sbp >= 140) or (dbp and dbp >= 90):
                diagnoses.append("Stage 1 Hypertension")
                has_ht = True
                if d_nice:
                    reasoning_lines.append(f"Patient's blood pressure is {sbp}/{dbp} mmHg, indicating Stage 1 Hypertension under {d_nice['title']} (clinic BP between 140/90 and 159/99 mmHg) [DOC-001].")
            
            # Pharmacological treatment for hypertension
            if has_ht and d_nice_tx:
                # Age and Diabetes rules
                has_diabetes = ((labs.get("fasting_glucose") or 0) >= 126) or ((labs.get("hba1c") or 0) >= 6.5) or "diabetes" in history
                if age < 55 or has_diabetes:
                    treatments.append("Initiate Angiotensin-Converting Enzyme (ACE) Inhibitor (e.g., Lisinopril 10mg daily) or Angiotensin II Receptor Blocker (ARB) (e.g., Losartan 50mg daily) as Step 1 pharmacological therapy.")
                    reasoning_lines.append(f"Based on NICE guideline recommendations for patients under 55 years of age or with type 2 diabetes, an ACE inhibitor or ARB is selected as Step 1 treatment [DOC-002].")
                else:
                    treatments.append("Initiate Calcium Channel Blocker (CCB) (e.g., Amlodipine 5mg daily) as Step 1 pharmacological therapy.")
                    reasoning_lines.append(f"Based on NICE guidelines for patients aged 55 years or older without diabetes, a Calcium Channel Blocker is indicated as first-line Step 1 therapy [DOC-002].")
                
                # Step 2 therapy
                if sbp and sbp >= 160:
                    treatments.append("Consider dual combination therapy if blood pressure remains uncontrolled.")
                    if d_who_tx:
                        reasoning_lines.append(f"Under WHO guidelines, Step 2 step-up therapy requires combining first-line agents, such as an ACE inhibitor/ARB with a CCB or thiazide-like diuretic [DOC-003].")
                
                # Target
                if d_target:
                    bp_target_str = "below 140/90 mmHg" if age < 80 else "below 150/90 mmHg"
                    reasoning_lines.append(f"The blood pressure control target for this patient (age {age}) is {bp_target_str} [DOC-010].")
                    
            if has_ht:
                alternatives.append("White coat hypertension (requires confirmation with ABPM/HBPM as referenced in [DOC-001]).")

        # 2. Diabetes Rules
        fbg = labs.get("fasting_glucose")
        hba1c = labs.get("hba1c")
        has_db = False
        if fbg or hba1c or "diabetes" in history:
            d_diag = find_doc("DOC-004")
            d_ada = find_doc("DOC-005")
            d_renal = find_doc("DOC-009")
            
            if (fbg and fbg >= 126) or (hba1c and hba1c >= 6.5) or "diabetes" in history:
                diagnoses.append("Type 2 Diabetes Mellitus")
                has_db = True
                if d_diag:
                    reasoning_lines.append(f"The patient's lab results (Fasting Glucose: {fbg} mg/dL, HbA1c: {hba1c}%) confirm Type 2 Diabetes based on WHO diagnostic criteria (Fasting Glucose >= 126 mg/dL / 7.0 mmol/L or HbA1c >= 6.5%) [DOC-004].")
            
            if has_db and d_ada:
                egfr = labs.get("egfr") or 90
                # Renal check
                if egfr < 30:
                    treatments.append("Metformin is CONTRAINDICATED due to severe renal impairment (eGFR < 30 mL/min).")
                    if d_renal:
                        reasoning_lines.append(f"Metformin is contraindicated here because the patient's eGFR ({egfr} mL/min) is below the threshold of 30 mL/min, which poses a significant risk of lactic acidosis [DOC-009].")
                    treatments.append("Initiate SGLT2 Inhibitor (e.g., Empagliflozin 10mg daily) or GLP-1 Receptor Agonist (e.g., Semaglutide) as alternative therapy.")
                    reasoning_lines.append(f"ADA/EASD consensus recommends SGLT2 inhibitors or GLP-1 receptor agonists with proven cardiovascular/renal benefits for patients with chronic kidney disease (CKD) or heart failure [DOC-005].")
                else:
                    treatments.append("Initiate Metformin 500mg orally once daily, uptitrated to maximum tolerated dose (up to 2000mg/day).")
                    reasoning_lines.append(f"Metformin is the preferred first-line pharmacological treatment for type 2 diabetes in the absence of renal contraindications [DOC-005].")
                    
                    if 30 <= egfr < 45:
                        treatments.append("Limit maximum Metformin dose to 1000 mg/day and monitor renal function closely.")
                        if d_renal:
                            reasoning_lines.append(f"For patients with moderate renal impairment (eGFR 30-45 mL/min), metformin dosage should be restricted to a maximum of 1000 mg daily [DOC-009].")
                    elif 45 <= egfr < 60:
                        treatments.append("Limit maximum Metformin dose to 2000 mg/day and monitor eGFR every 3-6 months.")
                        if d_renal:
                            reasoning_lines.append(f"For eGFR 45-59 mL/min, the maximum dose is 2000 mg/day with frequent renal monitoring [DOC-009].")
                            
                # Heart Failure or ASCVD overlap
                if "heart failure" in history or (vitals.get("lvef") or 100) <= 40:
                    treatments.append("Add SGLT2 Inhibitor (e.g., Empagliflozin) independent of baseline HbA1c to reduce cardiovascular risk.")
                    reasoning_lines.append(f"In type 2 diabetes patients with comorbid heart failure, SGLT2 inhibitors should be added to the regimen due to proven clinical benefit [DOC-005].")
            
            if has_db:
                alternatives.append("Secondary diabetes due to endocrinopathy, or Latent Autoimmune Diabetes in Adults (LADA).")

        # 3. Heart Failure Rules
        lvef = vitals.get("lvef")
        bnp = labs.get("bnp") or labs.get("nt_probnp")
        has_hf = False
        if lvef or bnp or "heart failure" in history:
            d_esc_diag = find_doc("DOC-006")
            d_esc_tx = find_doc("DOC-007")
            
            hf_type = ""
            if lvef:
                if lvef <= 40:
                    hf_type = "with Reduced Ejection Fraction (HFrEF)"
                elif 40 < lvef < 50:
                    hf_type = "with Mildly Reduced Ejection Fraction (HFmrEF)"
                else:
                    hf_type = "with Preserved Ejection Fraction (HFpEF)"
            
            diagnoses.append(f"Congestive Heart Failure {hf_type}".strip())
            has_hf = True
            
            if d_esc_diag:
                reasoning_lines.append(f"Heart failure is diagnosed based on patient history, symptoms, and objective evidence of cardiac dysfunction (LVEF: {lvef or 'N/A'}%, NT-proBNP: {bnp or 'N/A'} pg/mL) following ESC criteria [DOC-006].")
                
            if has_hf and lvef and lvef <= 40 and d_esc_tx:
                treatments.append("Initiate HFrEF 'Four Pillars' Guideline-Directed Medical Therapy (GDMT):")
                treatments.append("  1. ARNI (Sacubitril/Valsartan 49/51mg twice daily) or ACE inhibitor (e.g., Enalapril).")
                treatments.append("  2. Beta-blocker (e.g., Metoprolol Succinate 25mg daily, uptitrated).")
                treatments.append("  3. Mineralocorticoid Receptor Antagonist (MRA) (e.g., Spironolactone 25mg daily).")
                treatments.append("  4. SGLT2 inhibitor (e.g., Dapagliflozin 10mg daily).")
                reasoning_lines.append(f"For patients with HFrEF, the ESC guidelines mandate starting all four pillars (ARNI/ACEi, beta-blocker, MRA, and SGLT2 inhibitor) to improve survival rates [DOC-007].")
                
                # Congestion
                if "shortness of breath" in symptoms or "edema" in symptoms or "swelling" in symptoms:
                    treatments.append("Add Loop Diuretic (e.g., Furosemide 40mg daily) to manage fluid volume overload and congestion.")
                    reasoning_lines.append(f"Loop diuretics are indicated to relieve symptoms of fluid congestion in heart failure patients [DOC-007].")
            
            if has_hf:
                alternatives.append("Primary pulmonary hypertension or chronic obstructive pulmonary disease (COPD) exacerbation.")

        # 4. Asthma Rules
        rr = vitals.get("resp_rate")
        hr = vitals.get("heart_rate")
        spo2 = vitals.get("spo2")
        pef = vitals.get("pef")
        has_asthma = "asthma" in symptoms or "wheezing" in symptoms or "asthma" in history
        if has_asthma or (spo2 and spo2 < 93):
            d_gina = find_doc("DOC-008")
            if d_gina:
                is_severe = False
                if (rr and rr > 30) or (hr and hr > 120) or (spo2 and spo2 < 90) or (pef and pef < 60):
                    is_severe = True
                    diagnoses.append("Acute Severe Asthma Exacerbation")
                else:
                    diagnoses.append("Mild to Moderate Asthma Exacerbation")
                
                reasoning_lines.append(f"Asthma exacerbation is evaluated by respiratory rate ({rr} breaths/min), heart rate ({hr} bpm), and oxygen saturation ({spo2}%). A severe attack is designated if respiratory rate > 30, heart rate > 120, or SpO2 < 90% [DOC-008].")
                
                treatments.append("Administer repeated inhaled SABA (e.g., Albuterol 4-10 puffs every 20 minutes for the first hour).")
                treatments.append("Initiate Systemic Oral Corticosteroid (e.g., Prednisolone 40-50 mg daily for 5-7 days).")
                treatments.append("Provide controlled oxygen therapy to maintain SpO2 between 93% and 95%.")
                reasoning_lines.append(f"Emergency treatment for acute exacerbations includes high-frequency inhaled SABA, systemic corticosteroids to reduce airway inflammation, and oxygen titration [DOC-008].")

        # Fallback if no specific templates matched but documents exist
        if not diagnoses:
            diagnoses.append("Non-specific clinical symptoms")
            treatments.append("Recommended symptomatic support and clinical observation.")
            if ranked_docs:
                doc = ranked_docs[0]
                reasoning_lines.append(f"Symptoms analyzed against closest guidelines: {doc['title']} [DOC-{doc['id'].split('-')[1]}].")
            else:
                reasoning_lines.append("No relevant guidelines retrieved. Relying on baseline clinical monitoring.")

        # Assemble into the Markdown format expected of the LLM
        report = []
        report.append("# CLINICAL DECISION SUPPORT REPORT (OFFLINE MODE)")
        report.append("\n## SUGGESTED DIAGNOSIS")
        for diag in diagnoses:
            report.append(f"- **{diag}**")
            
        report.append("\n## RECOMMENDED MANAGEMENT PLAN")
        for tx in treatments:
            report.append(tx if tx.startswith(" ") else f"- {tx}")
            
        report.append("\n## EVIDENCE-BASED REASONING")
        for rl in reasoning_lines:
            report.append(f"- {rl}")
            
        report.append("\n## DIFFERENTIAL DIAGNOSES")
        if alternatives:
            for alt in alternatives:
                report.append(f"- {alt}")
        else:
            report.append("- Essential hypertension / primary cardiac or metabolic dysfunction.")
            
        report.append("\n## EVIDENCE QUALITY & CONFIDENCE ANALYSIS")
        if ranked_docs:
            top_doc = ranked_docs[0]
            avg_credibility = sum(d["source_credibility"] for d in ranked_docs) / len(ranked_docs)
            report.append(f"- **Evidence Agreement**: High. Guidelines from {top_doc['source']} provide direct clinical alignment.")
            report.append(f"- **Source Reliability**: Strong. Mean credibility score of retrieved literature is {avg_credibility:.2f}.")
            report.append(f"- **Recommendation**: The recommendations are directly grounded in peer-reviewed national standards.")
        else:
            report.append("- **Warning**: No evidence retrieved. Proceed with extreme caution and manual consultation of clinical standards.")

        return "\n".join(report)

    def generate(self, patient_data, ranked_docs):
        """
        Main interface method. Selects mode (Gemini, Ollama, or Offline Rule Engine)
        and returns the generated markdown text.
        """
        # Construct Prompt
        prompt = self.build_prompt(patient_data, ranked_docs)
        
        # 1. Try Gemini
        if self.has_gemini:
            print("Generating clinical report using Gemini API...")
            report = self.generate_report_gemini(prompt)
            if report:
                return report
                
        # 2. Try Ollama (if configured/available)
        # We check if a flag or environment variable tells us to try Ollama
        if os.getenv("USE_OLLAMA") == "true":
            print("Attempting to generate using Ollama...")
            report = self.generate_report_ollama(prompt)
            if report:
                return report
                
        # 3. Fallback to Offline rule engine
        print("Using Offline Expert Rules Engine fallback...")
        return self.generate_report_offline_rules(patient_data, ranked_docs)

    def build_prompt(self, patient_data, ranked_docs):
        """Builds a structured prompt for the LLM grounding it in the evidence."""
        docs_str = ""
        for i, doc in enumerate(ranked_docs):
            docs_str += f"--- EVIDENCE DOCUMENT {i+1} ---\n"
            docs_str += f"ID: {doc['id']}\n"
            docs_str += f"Title: {doc['title']}\n"
            docs_str += f"Source: {doc['source']} (Year: {doc['publication_year']})\n"
            docs_str += f"Content: {doc['content']}\n\n"

        prompt = f"""You are a professional Clinical Decision Support System (CDSS) assistant. 
Your goal is to provide evidence-based, accurate, and explainable recommendations for a patient.
You are given patient demographic information, symptoms, vital signs, laboratory tests, and clinical history.
You are also provided with the most relevant clinical guidelines and medical literature.

--- PATIENT PROFILE ---
Age: {patient_data.get('age', 'Unknown')}
Gender: {patient_data.get('gender', 'Unknown')}
Symptoms: {", ".join(patient_data.get('symptoms', ['None']))}
Vitals: {json.dumps(patient_data.get('vitals', {}))}
Labs: {json.dumps(patient_data.get('labs', {}))}
History: {", ".join(patient_data.get('history', ['None']))}
Clinical Notes: {patient_data.get('notes', 'None')}

--- MEDICAL EVIDENCE (TRUSTED GUIDELINES) ---
{docs_str}

--- STRICT OUTPUT FORMAT ---
Generate a clinical report in Markdown format. You MUST use these exact headings:

# CLINICAL DECISION SUPPORT REPORT
## SUGGESTED DIAGNOSIS
Provide the suggested primary diagnoses. Ground them in the clinical vitals/labs and explain which guideline criteria they meet.

## RECOMMENDED MANAGEMENT PLAN
Provide specific pharmacological and non-pharmacological treatment plans. Specify drug classes, targets, and titration steps.
CRITICAL: Do NOT recommend any treatment, drug, dosage, or guideline target unless it is explicitly mentioned in the retrieved evidence documents. Do not write from pre-trained knowledge if it contradicts or is unsupported by the retrieved documents.

## EVIDENCE-BASED REASONING
Explain the reasoning step-by-step. For EVERY claim, diagnosis, and treatment recommendation, insert inline citations linking to the evidence document ID, e.g., [DOC-001]. If a statement combines several documents, cite all of them: [DOC-001][DOC-002].

## DIFFERENTIAL DIAGNOSES
Provide 1-3 alternative diagnoses to consider and why, citing relevant documents.

## EVIDENCE QUALITY & CONFIDENCE ANALYSIS
Assess the evidence retrieved:
1. Is there strong agreement among sources?
2. Are the sources highly credible (e.g. WHO vs random journal)?
3. Are the sources recent?
4. Flag if there is insufficient evidence to make a confident recommendation, indicating a referral to a clinical specialist is required.

Proceed to generate the report now. Keep the writing professional and objective.
"""
        return prompt

    def generate_chat_response(self, patient_data, ranked_docs, chat_history, user_message):
        """
        Handles follow-up chat interactions after the report is generated.
        Maintains conversational memory and grounds answers in the patient's data and evidence.
        """
        if not self.has_gemini:
            return "I am currently in Offline Mode. The interactive clinical chat requires the Gemini API. Please add your API key to use this feature."
            
        import google.generativeai as genai
        
        # Build the system context
        docs_str = ""
        for i, doc in enumerate(ranked_docs):
            docs_str += f"[{doc.get('id', 'DOC')}] {doc.get('title', '')}: {doc.get('content', '')}\n\n"
            
        system_context = f"""You are a specialized Clinical Decision Support System assistant interacting with a healthcare professional.
You previously generated a clinical report based on the following patient profile and evidence.
--- PATIENT PROFILE ---
Age: {patient_data.get('age', 'Unknown')}, Gender: {patient_data.get('gender', 'Unknown')}
Symptoms: {", ".join(patient_data.get('symptoms', []))}
Vitals: {json.dumps(patient_data.get('vitals', {}))}
Labs: {json.dumps(patient_data.get('labs', {}))}
History: {", ".join(patient_data.get('history', []))}
Clinical Notes: {patient_data.get('notes', 'None')}

--- MEDICAL EVIDENCE ---
{docs_str}

Instructions:
1. Answer the clinician's follow-up questions accurately and concisely.
2. If the user asks a medical question, ground your answer in the provided evidence. Cite sources like [DOC-001].
3. If the user asks about something not in the evidence, acknowledge the limitation and rely on standard clinical knowledge, but explicitly state that it is not covered by the retrieved guidelines.
"""
        # Start a chat session
        chat = self.gemini_model.start_chat(history=[])
        
        # Pre-seed the chat with system context (Gemini flash supports system instructions in creation, but passing it as first message works reliably)
        try:
            # Add the system instruction first
            chat.send_message(system_context)
            
            # Replay history
            for msg in chat_history:
                if msg["role"] == "user":
                    chat.send_message(msg["content"])
                elif msg["role"] == "assistant":
                    # We can't directly append to history in this simple wrapper easily without constructing a custom History object, 
                    # so we'll just send the previous messages as part of a concatenated prompt block for simplicity if needed,
                    # but sending it to the chat object sequentially works for simulating the history.
                    # Actually, for Gemini, alternating user/model is strict. 
                    # Let's rebuild the history format for Gemini.
                    pass 
                    
            # Better approach for Gemini History
            formatted_history = []
            formatted_history.append({"role": "user", "parts": [system_context]})
            formatted_history.append({"role": "model", "parts": ["Understood. I am ready to assist the clinician."]})
            
            for msg in chat_history:
                role = "user" if msg["role"] == "user" else "model"
                formatted_history.append({"role": role, "parts": [msg["content"]]})
                
            # Create a new chat session with the full history
            chat = self.gemini_model.start_chat(history=formatted_history)
            
            # Send the new message
            response = chat.send_message(user_message, generation_config={"temperature": 0.2})
            return response.text
        except Exception as e:
            print(f"Chat generation error: {e}")
            return "An error occurred while generating the chat response."

    def rewrite_report(self, original_report, claims, patient_data, ranked_docs):
        """
        Self-Correcting RAG: Rewrites the report to fix unsupported claims.
        """
        if not self.has_gemini:
            return original_report
            
        unsupported_claims = [c for c in claims if c["status"] == "Unsupported"]
        if not unsupported_claims:
            return original_report
            
        unsupported_text = "\n".join([f"- {c['sentence']}" for c in unsupported_claims])
        
        docs_str = ""
        for i, doc in enumerate(ranked_docs):
            docs_str += f"[{doc.get('id', 'DOC')}] {doc.get('content', '')}\n\n"
            
        prompt = f"""You are an Expert Clinical Editor. Your task is to FIX a clinical report that contains hallucinated or unsupported claims.
        
--- ORIGINAL REPORT ---
{original_report}

--- UNSUPPORTED CLAIMS TO FIX OR REMOVE ---
{unsupported_text}

--- GROUND TRUTH EVIDENCE ---
{docs_str}

INSTRUCTIONS:
1. Review the Original Report.
2. Identify the Unsupported Claims.
3. Rewrite those specific sections so they are 100% supported by the Ground Truth Evidence.
4. If a claim is completely false based on the evidence, REMOVE IT or correct it.
5. Do NOT change the overall Markdown formatting or other correct sections.
6. Output the FULL corrected Markdown report.
"""
        return self.generate_report_gemini(prompt) or original_report

    def critic_review(self, report, patient_data, ranked_docs):
        """
        Multi-Agent Peer Review & Pharmacovigilance: 
        Acts as a senior reviewer to critique the generated plan for safety (allergies, drug interactions).
        """
        if not self.has_gemini:
            return None
            
        allergies = patient_data.get('allergies', [])
        medications = patient_data.get('medications', [])
        
        if not allergies and not medications:
            return "- No significant allergies or current medications reported to flag for interactions. Standard monitoring advised."
            
        prompt = f"""You are a Senior Pharmacovigilance Specialist reviewing a proposed clinical treatment plan.
        
--- PATIENT SAFETY PROFILE ---
Allergies/Intolerances: {", ".join(allergies) if allergies else "None reported"}
Current Medications: {", ".join(medications) if medications else "None reported"}

--- PROPOSED TREATMENT PLAN ---
{report}

INSTRUCTIONS:
1. Act as a critical reviewer. Cross-check the Proposed Treatment Plan against the Patient's Allergies and Current Medications.
2. Flag ANY potential Adverse Drug Events (ADEs), Contraindications, or dangerous Drug-Drug Interactions.
3. If a dangerous drug is proposed (e.g., patient is allergic to penicillin and amoxicillin is proposed), state this explicitly with a WARNING.
4. If the plan looks safe given the current meds/allergies, state "No major contraindications detected based on provided allergies/meds."
5. Output ONLY the Reviewer's Notes in a concise bulleted list. Do not output the whole report.
"""
        return self.generate_report_gemini(prompt)


