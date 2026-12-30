"""Hybrid FAISS + BM25 clinical retriever with reranking & Tier-3 policy support."""

import re
from typing import Dict, List, Optional, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

from tricmednet.retrieval.index import PassageIndex


class HybridEvidenceRetriever:
    """Combines normalized FAISS dense similarity and BM25 lexical scores."""

    def __init__(self, index: PassageIndex, alpha: float = 0.55):
        self.index = index
        self.alpha = alpha
        tokenized = [re.findall(r"[a-z0-9_]+", t.lower()) for t in index.texts]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        rerank_by_credibility: bool = False,
        allowed_indices: Optional[np.ndarray] = None,
    ) -> Tuple[List[int], np.ndarray, np.ndarray]:
        """
        Retrieve top_k passage indices for query.
        Returns: (indices [k], hybrid_scores [k], credibility_vectors [k, 3])
        """
        n_total = len(self.index.passages)
        q_tokens = re.findall(r"[a-z0-9_]+", query.lower())
        bm25_raw = np.array(self.bm25.get_scores(q_tokens), dtype=np.float32)
        bm25_min, bm25_max = float(bm25_raw.min()), float(bm25_raw.max())
        bm25_norm = (bm25_raw - bm25_min) / (bm25_max - bm25_min + 1e-8)

        q_vec = self.index.encode_query_dense(query)
        if self.index.faiss_index is not None:
            sims, idxs = self.index.faiss_index.search(q_vec, n_total)
            dense_raw = np.zeros(n_total, dtype=np.float32)
            for idx, score in zip(idxs[0], sims[0]):
                if idx >= 0:
                    dense_raw[idx] = float(score)
        else:
            dense_raw = (self.index.dense_matrix @ q_vec[0]).astype(np.float32)

        d_min, d_max = float(dense_raw.min()), float(dense_raw.max())
        dense_norm = (dense_raw - d_min) / (d_max - d_min + 1e-8)

        scores = self.alpha * dense_norm + (1.0 - self.alpha) * bm25_norm

        if rerank_by_credibility:
            cred_mean = self.index.credibility.mean(axis=1)
            scores = 0.65 * scores + 0.35 * cred_mean

        if allowed_indices is not None:
            mask = np.full(n_total, -1e9, dtype=np.float32)
            mask[allowed_indices] = 0.0
            scores = scores + mask

        k_eff = min(top_k, n_total)
        top_idx = np.argsort(scores)[::-1][:k_eff].tolist()
        top_scores = np.clip(scores[top_idx], 0.0, 1.0).astype(np.float32)
        top_cred = self.index.credibility[top_idx].astype(np.float32)
        return top_idx, top_scores, top_cred
