"""PyTorch Dataset pairing ICU stay tensors with retrieved passages and rule labels."""

from typing import Dict, List, Optional
import numpy as np
import torch
from torch.utils.data import Dataset

from tricmednet.data.rules.make_pairs import (
    build_patient_feature_dict,
    label_patient_passages,
)
from tricmednet.retrieval.hybrid import HybridEvidenceRetriever
from tricmednet.retrieval.index import PassageIndex
from tricmednet.retrieval.query_builder import build_clinical_query


class TriCMedNetDataset(Dataset):
    """
    Precomputes leakage-free clinical retrieval + programmatic rule labels per stay
    for fast, memory-efficient CPU/GPU training.
    """

    def __init__(
        self,
        bundle: Dict[str, object],
        passage_index: PassageIndex,
        retriever: HybridEvidenceRetriever,
        top_k: int = 8,
        allowed_passage_indices: Optional[np.ndarray] = None,
    ):
        self.x = bundle["x"].float()
        self.m = bundle["m"].float()
        self.delta = bundle["delta"].float()
        self.s = bundle["s"].float()
        self.y = bundle["y"].long()
        self.raw_last = bundle["raw_last"]
        self.s_raw = bundle["s_raw"]
        self.medications = bundle["medications"]
        self.passage_index = passage_index
        self.top_k = top_k

        n_stays = len(self.y)
        self.passage_idx = torch.zeros((n_stays, top_k), dtype=torch.long)
        self.ret_scores = torch.zeros((n_stays, top_k), dtype=torch.float32)
        self.cred_feats = torch.zeros((n_stays, top_k, 3), dtype=torch.float32)
        self.app_labels = torch.zeros((n_stays, top_k), dtype=torch.long)
        self.unknown_mask = torch.zeros((n_stays, top_k), dtype=torch.float32)
        self.conflict_matrix = torch.zeros((n_stays, top_k, top_k), dtype=torch.float32)

        for i in range(n_stays):
            pfeats = build_patient_feature_dict(self.raw_last[i], self.s_raw[i])
            query = build_clinical_query(pfeats, medications=self.medications[i])
            idxs, scores, creds = retriever.retrieve(
                query, top_k=top_k, allowed_indices=allowed_passage_indices
            )
            passages = [passage_index.passages[j] for j in idxs]
            app_lbl, unk_msk, conf_mat = label_patient_passages(passages, pfeats)

            self.passage_idx[i] = torch.tensor(idxs, dtype=torch.long)
            self.ret_scores[i] = torch.from_numpy(scores)
            self.cred_feats[i] = torch.from_numpy(creds)
            self.app_labels[i] = torch.from_numpy(app_lbl)
            self.unknown_mask[i] = torch.from_numpy(unk_msk)
            self.conflict_matrix[i] = torch.from_numpy(conf_mat)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        p_idx = self.passage_idx[idx]
        return {
            "x": self.x[idx],
            "m": self.m[idx],
            "delta": self.delta[idx],
            "s": self.s[idx],
            "y": self.y[idx],
            "passage_idx": p_idx,
            "passage_tok_emb": self.passage_index.token_cache[p_idx],
            "passage_tok_mask": self.passage_index.token_mask_cache[p_idx],
            "ret_scores": self.ret_scores[idx],
            "cred_feats": self.cred_feats[idx],
            "app_labels": self.app_labels[idx],
            "unknown_mask": self.unknown_mask[idx],
            "conflict_matrix": self.conflict_matrix[idx],
            "stay_idx": torch.tensor(idx, dtype=torch.long),
        }
