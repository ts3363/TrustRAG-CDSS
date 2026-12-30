import re
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    HAS_DENSE = True
except ImportError:
    HAS_DENSE = False

class HallucinationDetector:
    def __init__(self, dense_retriever=None):
        """
        Takes an optional retriever instance to reuse its embedding model,
        saving memory and preventing duplicate model loads.
        """
        self.retriever = dense_retriever
        self.model = None
        
        if self.retriever and hasattr(self.retriever, 'model') and self.retriever.model:
            self.model = self.retriever.model
            self.dense_available = True
        elif HAS_DENSE:
            try:
                try:
                    self.model = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)
                except Exception:
                    self.model = SentenceTransformer('all-MiniLM-L6-v2')
                self.dense_available = True
            except Exception:
                self.dense_available = False
        else:
            self.dense_available = False

        # Patterns that indicate meta/summary sentences (NOT clinical claims)
        # These are system-generated quality assessments, not LLM hallucinations
        self.meta_patterns = [
            r"evidence\s+agreement",
            r"source\s+reliability",
            r"mean\s+credibility",
            r"credibility\s+score",
            r"recommendation.*grounded",
            r"directly\s+grounded",
            r"peer.?reviewed\s+national\s+standards",
            r"clinical\s+alignment",
            r"proceed\s+with.*caution",
            r"manual\s+consultation",
            r"no\s+evidence\s+retrieved",
            r"referral\s+to\s+a\s+clinical",
            r"insufficient\s+evidence",
            r"guidelines\s+from.*provide\s+direct",
            r"confidence\s+analysis",
            r"evidence\s+quality",
            r"offline\s+mode",
        ]

    def is_meta_sentence(self, sentence):
        """
        Detect if a sentence is a meta/system-generated quality statement
        rather than a clinical claim that needs evidence verification.
        """
        s_lower = sentence.lower()
        for pattern in self.meta_patterns:
            if re.search(pattern, s_lower):
                return True
        return False

    def clean_sentence(self, text):
        """Remove markdown symbols, list markers, and citations like [DOC-001]."""
        cleaned = re.sub(r'\[DOC-\d+\]', '', text)
        # Remove markdown bold/italic markers but keep the text
        cleaned = re.sub(r'\*\*([^*]+)\*\*', r'\1', cleaned)
        cleaned = re.sub(r'\*([^*]+)\*', r'\1', cleaned)
        # Remove heading markers
        cleaned = re.sub(r'^#+\s*', '', cleaned)
        # Remove list markers
        cleaned = re.sub(r'^[\-\*]\s+', '', cleaned)
        # Remove numbering like "1." or "1)"
        cleaned = re.sub(r'^\d+[\.\)]\s*', '', cleaned)
        return cleaned.strip()

    def get_sentences(self, text):
        """Splits text into clinical claims (roughly sentences)."""
        raw_sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = []
        for s in raw_sentences:
            s_clean = s.strip()
            # Skip headers, empty lines, and very short fragments
            if not s_clean:
                continue
            if s_clean.startswith('#'):
                continue
            # Skip lines that are just markdown formatting or section labels
            stripped = re.sub(r'[#\*\-\s]', '', s_clean)
            if len(stripped) < 10:
                continue
            sentences.append(s_clean)
        return sentences

    def check_entity_overlap(self, sentence, evidence_docs):
        """
        A rule-based clinical entity checker. Checks if key clinical entities
        (drug names, vitals figures) mentioned in the generated sentence
        are present in the evidence documents.
        """
        sentence_lower = sentence.lower()
        
        # Drug names and clinical entities to verify
        medical_entities = [
            "metformin", "lisinopril", "losartan", "amlodipine", "spironolactone", 
            "dapagliflozin", "empagliflozin", "furosemide", "albuterol", "prednisolone",
            "sacubitril", "valsartan", "carvedilol", "metoprolol", "bisoprolol", "eplerenone",
            "semaglutide", "liraglutide", "indapamide", "chlorthalidone", "enalapril"
        ]
        
        # Only check actual drug name entities with word-boundary matching
        mentioned_entities = [
            ent for ent in medical_entities
            if re.search(rf'\b{re.escape(ent)}\b', sentence_lower)
        ]
        
        # Build combined evidence text
        all_evidence_text = " ".join([d["content"].lower() for d in evidence_docs])
        # Also include keywords in evidence matching
        all_keywords = " ".join([
            " ".join(d.get("keywords", [])) for d in evidence_docs
        ]).lower()
        combined_evidence = all_evidence_text + " " + all_keywords
        
        for ent in mentioned_entities:
            if not re.search(rf'\b{re.escape(ent)}\b', combined_evidence):
                return False, f"Unsupported drug/entity: '{ent}' not found in retrieved guidelines."
                
        return True, "All clinical entities supported."

    def _prepare_evidence_embeddings(self, evidence_docs):
        """Split evidence docs into sentences and batch-encode once per report."""
        evidence_contents = [d["content"] for d in evidence_docs]
        evidence_with_titles = [
            d.get("title", "") + " " + d["content"]
            for d in evidence_docs
        ]
        all_evidence_sentences = []
        for content in evidence_contents:
            all_evidence_sentences.extend(self.get_sentences(content))
        if not all_evidence_sentences:
            all_evidence_sentences = evidence_with_titles

        doc_embs = None
        if self.dense_available and self.model and all_evidence_sentences:
            try:
                doc_embs = np.asarray(
                    self.model.encode(all_evidence_sentences, show_progress_bar=False),
                    dtype=np.float32,
                )
                doc_norms = np.linalg.norm(doc_embs, axis=1, keepdims=True)
                doc_norms[doc_norms == 0] = 1.0
                doc_embs = doc_embs / doc_norms
            except Exception:
                doc_embs = None
        return evidence_contents, evidence_with_titles, all_evidence_sentences, doc_embs

    def verify_sentence(self, sentence, evidence_docs, _precomputed=None, _sent_emb=None):
        """
        Verify a single sentence against the evidence.
        Returns:
            status: 'Grounded', 'Partially Grounded', or 'Unsupported'
            score: float value of alignment
            details: reason or info
            source_sentence: best matching evidence sentence (or empty string)
        """
        cleaned = self.clean_sentence(sentence)
        if not cleaned or len(cleaned) < 8:
            return "Grounded", 1.0, "Structural/formatting text.", ""
        
        # 1. Check if this is a meta/system statement (not a clinical claim)
        if self.is_meta_sentence(sentence):
            return "Grounded", 0.95, "System-generated quality assessment (not a clinical claim).", ""

        if not evidence_docs:
            return "Unsupported", 0.0, "No retrieved evidence documents available for verification.", ""

        # 2. Run clinical entity overlap check
        entities_ok, msg = self.check_entity_overlap(sentence, evidence_docs)
        if not entities_ok:
            return "Unsupported", 0.15, msg, ""

        # 3. Calculate semantic/token similarity
        if _precomputed is not None:
            evidence_contents, evidence_with_titles, all_evidence_sentences, doc_embs = _precomputed
        else:
            evidence_contents, evidence_with_titles, all_evidence_sentences, doc_embs = (
                self._prepare_evidence_embeddings(evidence_docs)
            )
        source_sentence = ""
        
        if doc_embs is not None and len(all_evidence_sentences) > 0:
            try:
                if _sent_emb is not None:
                    sent_emb = _sent_emb
                else:
                    sent_emb = np.asarray(
                        self.model.encode([cleaned], show_progress_bar=False),
                        dtype=np.float32,
                    )[0]
                    norm = float(np.linalg.norm(sent_emb))
                    if norm > 0:
                        sent_emb = sent_emb / norm
                
                similarities = np.dot(doc_embs, sent_emb).flatten()
                max_idx = int(np.argmax(similarities))
                max_score = float(similarities[max_idx])
                
                if max_score >= 0.30:
                    source_sentence = all_evidence_sentences[max_idx]
                
            except Exception:
                max_score = self._token_overlap_score(cleaned, evidence_with_titles)
        else:
            max_score = self._token_overlap_score(cleaned, evidence_with_titles)

        # 4. Boost score if sentence contains direct citation references
        # A sentence citing [DOC-XXX] shows explicit grounding intent
        has_citation = bool(re.search(r'\[DOC-\d+\]', sentence))
        if has_citation:
            max_score = min(1.0, max_score + 0.20)
        
        # 5. Boost score if sentence contains clinical terms that appear in evidence
        clinical_boost = self._clinical_term_boost(cleaned, evidence_contents)
        max_score = min(1.0, max_score + clinical_boost)

        # 6. Classify based on adjusted score
        if max_score >= 0.50:
            status = "Grounded"
            details = "Claim is aligned with retrieved medical guidelines."
        elif max_score >= 0.30:
            status = "Partially Grounded"
            details = "Plausible clinical statement with partial evidence support."
        else:
            status = "Unsupported"
            details = "No matching evidence found in the retrieved guidelines."

        return status, max_score, details, source_sentence

    def _clinical_term_boost(self, sentence, evidence_contents):
        """
        Give a small score boost if the sentence contains specific clinical
        terms (conditions, drug classes) that appear in the evidence.
        """
        clinical_terms = [
            "hypertension", "blood pressure", "diabetes", "glucose", "hba1c",
            "heart failure", "lvef", "ejection fraction", "asthma", "exacerbation",
            "ace inhibitor", "arb", "ccb", "calcium channel", "diuretic",
            "beta-blocker", "sglt2", "glp-1", "metformin", "insulin",
            "systolic", "diastolic", "renal", "kidney", "egfr",
            "arni", "mra", "mineralocorticoid", "spironolactone",
            "saba", "corticosteroid", "prednisolone", "albuterol",
            "dyspnea", "edema", "congestion", "wheezing",
            "bnp", "nt-probnp", "echocardiogram", "pharmacological",
            "step 1", "step 2", "step 3", "step 4", "first-line",
            "gdmt", "four pillars", "guideline"
        ]
        
        sentence_lower = sentence.lower()
        all_evidence = " ".join(evidence_contents).lower()
        
        matches = 0
        for term in clinical_terms:
            if term in sentence_lower and term in all_evidence:
                matches += 1
        
        # Cap the boost at 0.15
        return min(0.15, matches * 0.03)

    def _token_overlap_score(self, sentence, documents):
        """Computes token coverage: what fraction of sentence words appear in any document."""
        def get_tokens(text):
            # Get meaningful tokens (3+ chars to skip small words)
            return set(w for w in re.findall(r'\w+', text.lower()) if len(w) >= 3)
            
        s_tokens = get_tokens(sentence)
        if not s_tokens:
            return 0.0
            
        max_overlap = 0.0
        for doc in documents:
            d_tokens = get_tokens(doc)
            if not d_tokens:
                continue
            # Coverage: fraction of sentence tokens found in document
            intersection = s_tokens.intersection(d_tokens)
            coverage = len(intersection) / len(s_tokens)
            if coverage > max_overlap:
                max_overlap = coverage
        return max_overlap

    def verify_report(self, generated_report, evidence_docs):
        """
        Splits the report into sentences and runs batched grounding checks on all.
        Returns a summary dict with grounding rate, counts, and per-claim details.
        """
        sentences = self.get_sentences(generated_report)
        results = []
        
        supported_count = 0
        partial_count = 0
        hallucination_count = 0

        # Precompute evidence embeddings and batch-encode claim sentences once
        precomputed = self._prepare_evidence_embeddings(evidence_docs) if evidence_docs else None
        sent_embs = None
        if precomputed is not None and precomputed[3] is not None and sentences:
            try:
                cleaned_sentences = [self.clean_sentence(s) or " " for s in sentences]
                raw_embs = np.asarray(
                    self.model.encode(cleaned_sentences, show_progress_bar=False),
                    dtype=np.float32,
                )
                norms = np.linalg.norm(raw_embs, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                sent_embs = raw_embs / norms
            except Exception:
                sent_embs = None
        
        for idx, s in enumerate(sentences):
            s_emb = sent_embs[idx] if sent_embs is not None else None
            status, score, details, source_sentence = self.verify_sentence(
                s, evidence_docs, _precomputed=precomputed, _sent_emb=s_emb
            )
            
            if status == "Grounded":
                supported_count += 1
            elif status == "Partially Grounded":
                partial_count += 1
            else:
                hallucination_count += 1
                
            results.append({
                "sentence": s,
                "status": status,
                "score": round(score, 3),
                "details": details,
                "source_sentence": source_sentence
            })
            
        total = len(sentences) if len(sentences) > 0 else 1
        grounding_rate = (supported_count + 0.5 * partial_count) / total
        
        return {
            "grounding_rate": round(grounding_rate, 3),
            "hallucination_detected": hallucination_count > 0,
            "metrics": {
                "total_claims": len(sentences),
                "grounded": supported_count,
                "partially_grounded": partial_count,
                "unsupported": hallucination_count
            },
            "claims": results
        }

if __name__ == "__main__":
    detector = HallucinationDetector()
    mock_docs = [
        {
            "content": "First-line beta blockers or ACE inhibitors for heart failure in patients with LVEF <= 40%.",
            "title": "ESC Guidelines: Heart Failure",
            "keywords": ["heart failure", "ace inhibitor", "beta-blocker"]
        }
    ]
    test_report = "We recommend ACE inhibitors for heart failure [DOC-001]. Source Reliability: Strong. Mean credibility score is 0.95."
    res = detector.verify_report(test_report, mock_docs)
    print("Hallucination Report:")
    print(f"Grounding Rate: {res['grounding_rate']:.2%}")
    print(f"Hallucination Detected: {res['hallucination_detected']}")
    for claim in res["claims"]:
        print(f"  [{claim['status']}] {claim['sentence']} (Score: {claim['score']:.2f}) — {claim['details']}")
