"""Evidence corpus index, metadata credibility priors, and cached passage token embeddings."""

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from tricmednet.data.rules.make_pairs import load_rules

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


SOURCE_CREDIBILITY_MAP = {
    "who": 1.00,
    "nice": 0.98,
    "esc": 0.96,
    "kdigo": 0.96,
    "surviving sepsis": 0.96,
    "ada": 0.95,
    "acc": 0.95,
    "bts": 0.94,
    "erc": 0.94,
    "gina": 0.96,
}

STUDY_TYPE_SCORE = {
    "guideline": 1.00,
    "meta_analysis": 0.95,
    "rct": 0.90,
    "cohort": 0.78,
    "case_report": 0.55,
}


def compute_credibility_vector(passage: dict, current_year: int = 2026) -> List[float]:
    """Return 3D credibility prior [source_score, recency_score, study_type_score]."""
    src = str(passage.get("source", "")).lower()
    src_score = 0.80
    for key, val in SOURCE_CREDIBILITY_MAP.items():
        if key in src:
            src_score = val
            break
    if "source_credibility" in passage:
        src_score = float(passage["source_credibility"])

    year = int(passage.get("year", passage.get("publication_year", 2022)))
    age = max(0, current_year - year)
    recency = math.exp(-0.04 * age)

    stype = str(passage.get("study_type", "guideline")).lower()
    stype_score = STUDY_TYPE_SCORE.get(stype, 0.80)
    return [float(src_score), float(recency), float(stype_score)]


def _tokenize_simple(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _hash_token_embedding(token: str, dim: int = 768) -> np.ndarray:
    """Deterministic unit-norm token embedding in R^dim for fast offline/CPU execution."""
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0 / math.sqrt(dim), size=dim).astype(np.float32)
    return vec


class PassageIndex:
    """
    Holds clinical evidence passages (rules + optional paraphrases + guidelines),
    dense vectors (FAISS), metadata priors, and cached [L, 768] token tensors.
    """

    def __init__(
        self,
        rules_path: Optional[str | Path] = None,
        guidelines_path: Optional[str | Path] = None,
        include_paraphrases: bool = True,
        allowed_splits: Optional[List[str]] = None,
        passage_len: int = 64,
        hidden_dim: int = 768,
        encoder_mode: str = "lightweight",
        biobert_model_name: str = "dmis-lab/biobert-base-cased-v1.2",
        use_sentence_transformer: bool = False,
    ):
        self.passage_len = passage_len
        self.hidden_dim = hidden_dim
        self.encoder_mode = encoder_mode
        self.passages: List[dict] = []

        rules = load_rules(rules_path)
        for rule in rules:
            split = rule.get("split", "train")
            if allowed_splits is not None and split not in allowed_splits:
                continue
            base_entry = dict(rule)
            base_entry["passage_id"] = rule["id"]
            self.passages.append(base_entry)

            if include_paraphrases:
                for p_idx, p_text in enumerate(rule.get("paraphrases", [])):
                    para = dict(rule)
                    para["passage_id"] = f"{rule['id']}_P{p_idx + 1}"
                    para["text"] = p_text
                    para["is_paraphrase"] = True
                    self.passages.append(para)

        if guidelines_path is not None and Path(guidelines_path).exists():
            with open(guidelines_path, "r", encoding="utf-8") as f:
                gdocs = json.load(f)
            for g in gdocs:
                self.passages.append({
                    "id": g["id"],
                    "passage_id": g["id"],
                    "source": g.get("source", "Guideline"),
                    "year": g.get("publication_year", 2022),
                    "study_type": "guideline",
                    "domain": g.get("category", "General"),
                    "text": g["content"],
                    "split": "train",
                })

        self.texts = [p["text"] for p in self.passages]
        self.credibility = np.array(
            [compute_credibility_vector(p) for p in self.passages], dtype=np.float32
        )

        # Build dense vector representation (dim = 384) for FAISS retrieval
        self._st_model = None
        if use_sentence_transformer:
            try:
                from sentence_transformers import SentenceTransformer
                self._st_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
            except Exception:
                self._st_model = None

        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.ones(1, dtype=np.float32)
        self.dense_matrix = self._build_dense_vectors(self.texts)
        self.faiss_index = None
        if HAS_FAISS and len(self.passages) > 0:
            self.faiss_index = faiss.IndexFlatIP(self.dense_matrix.shape[1])
            self.faiss_index.add(self.dense_matrix)

        # Precompute & cache token embeddings [N_passages, L, 768] for PCER
        self.token_cache, self.token_mask_cache = self._build_token_cache(
            biobert_model_name=biobert_model_name
        )

    def _fit_hashed_tfidf_proj(self, texts: List[str], out_dim: int = 384) -> np.ndarray:
        """Deterministic TF-IDF + random projection embeddings in R^384."""
        tokenized = [_tokenize_simple(t) for t in texts]
        vocab_terms = sorted({tok for doc in tokenized for tok in doc})
        self.vocab = {t: i for i, t in enumerate(vocab_terms)}
        n_docs = max(1, len(texts))
        df = np.zeros(len(vocab_terms), dtype=np.float32)
        for doc in tokenized:
            for tok in set(doc):
                df[self.vocab[tok]] += 1.0
        self.idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0

        rng = np.random.default_rng(1337)
        proj = rng.normal(0.0, 1.0 / math.sqrt(out_dim), size=(max(1, len(vocab_terms)), out_dim)).astype(np.float32)
        self._proj = proj

        vecs = np.zeros((n_docs, out_dim), dtype=np.float32)
        for i, doc in enumerate(tokenized):
            if not doc or not self.vocab:
                continue
            tf_vec = np.zeros(len(self.vocab), dtype=np.float32)
            for tok in doc:
                if tok in self.vocab:
                    tf_vec[self.vocab[tok]] += 1.0
            tf_vec *= self.idf
            v = tf_vec @ proj
            norm = np.linalg.norm(v)
            if norm > 1e-8:
                v /= norm
            vecs[i] = v
        return vecs

    def encode_query_dense(self, query: str) -> np.ndarray:
        if self._st_model is not None:
            vec = self._st_model.encode([query], normalize_embeddings=True, show_progress_bar=False)
            return vec.astype(np.float32)
        tokens = _tokenize_simple(query)
        tf_vec = np.zeros(max(1, len(self.vocab)), dtype=np.float32)
        for tok in tokens:
            if tok in self.vocab:
                tf_vec[self.vocab[tok]] += 1.0
        if len(self.vocab) > 0:
            tf_vec *= self.idf
            v = tf_vec @ self._proj
        else:
            v = np.zeros(384, dtype=np.float32)
        norm = np.linalg.norm(v)
        if norm > 1e-8:
            v /= norm
        return v[None, :].astype(np.float32)

    def _build_dense_vectors(self, texts: List[str]) -> np.ndarray:
        if self._st_model is not None:
            vecs = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return vecs.astype(np.float32)
        return self._fit_hashed_tfidf_proj(texts, out_dim=384)

    def _build_token_cache(self, biobert_model_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        n_p = len(self.texts)
        L = self.passage_len
        D_hid = self.hidden_dim

        if self.encoder_mode == "biobert":
            try:
                from transformers import AutoModel, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(biobert_model_name, local_files_only=True)
                enc = AutoModel.from_pretrained(biobert_model_name, local_files_only=True)
                enc.eval()
                chunks_emb, chunks_mask = [], []
                with torch.no_grad():
                    for start in range(0, n_p, 16):
                        batch_texts = self.texts[start : start + 16]
                        batch = tok(
                            batch_texts,
                            padding="max_length",
                            truncation=True,
                            max_length=L,
                            return_tensors="pt",
                        )
                        out = enc(**batch).last_hidden_state.cpu()
                        chunks_emb.append(out)
                        chunks_mask.append(batch["attention_mask"].float().cpu())
                return torch.cat(chunks_emb, dim=0), torch.cat(chunks_mask, dim=0)
            except Exception:
                pass

        # Lightweight deterministic token representation cache [N_p, L, 768]
        token_emb = torch.zeros((n_p, L, D_hid), dtype=torch.float32)
        token_mask = torch.zeros((n_p, L), dtype=torch.float32)
        vocab_cache: Dict[str, torch.Tensor] = {}

        for i, text in enumerate(self.texts):
            toks = _tokenize_simple(text)[:L]
            for pos, t in enumerate(toks):
                if t not in vocab_cache:
                    vocab_cache[t] = torch.from_numpy(_hash_token_embedding(t, dim=D_hid))
                token_emb[i, pos] = vocab_cache[t]
                token_mask[i, pos] = 1.0
            if len(toks) == 0:
                token_mask[i, 0] = 1.0
        return token_emb, token_mask
