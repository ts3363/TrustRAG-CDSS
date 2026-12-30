"""Stage 3: Mondrian conformal calibration partitioned by patient missingness-rate bins."""

from typing import Dict, List
import numpy as np
import torch
from torch.utils.data import DataLoader

from tricmednet.models.tricmednet import TriCMedNet


class MondrianConformalCalibrator:
    """
    Computes Mondrian conformal abstention thresholds per missingness-rate bin so that
    target coverage (1 - alpha) holds across low-, medium-, and high-missingness regimes.
    """

    def __init__(self, n_bins: int = 3, alpha: float = 0.15):
        self.n_bins = n_bins
        self.alpha = alpha
        self.bin_edges: np.ndarray = np.linspace(0.0, 1.0, n_bins + 1)
        self.u_thresholds: np.ndarray = np.full(n_bins, 0.45, dtype=np.float32)
        self.nonconf_quantiles: np.ndarray = np.full(n_bins, 0.50, dtype=np.float32)

    @torch.no_grad()
    def fit(self, model: TriCMedNet, cal_loader: DataLoader, device: torch.device) -> Dict[str, object]:
        model.eval()
        miss_rates, uncertainties, probs_all, y_all = [], [], [], []
        for batch in cal_loader:
            out = model(
                batch["x"].to(device),
                batch["m"].to(device),
                batch["delta"].to(device),
                batch["s"].to(device),
                batch["passage_tok_emb"].to(device),
                batch["passage_tok_mask"].to(device),
                batch["cred_feats"].to(device),
                batch["ret_scores"].to(device),
            )
            miss_rates.append(out["missing_rate"].squeeze(-1).cpu().numpy())
            uncertainties.append(out["uncertainty"].squeeze(-1).cpu().numpy())
            probs_all.append(out["probs"].cpu().numpy())
            y_all.append(batch["y"].numpy())

        mr = np.concatenate(miss_rates)
        u = np.concatenate(uncertainties)
        probs = np.concatenate(probs_all)
        y = np.concatenate(y_all)

        # Quantile-based missingness bins so each Mondrian group has comparable support
        self.bin_edges = np.quantile(mr, np.linspace(0.0, 1.0, self.n_bins + 1))
        self.bin_edges[0] = 0.0
        self.bin_edges[-1] = 1.0 + 1e-6

        # Nonconformity score: 1 - P(true class)
        true_probs = probs[np.arange(len(y)), y]
        nonconf = 1.0 - true_probs

        self.u_thresholds = np.zeros(self.n_bins, dtype=np.float32)
        self.nonconf_quantiles = np.zeros(self.n_bins, dtype=np.float32)

        for b in range(self.n_bins):
            mask = (mr >= self.bin_edges[b]) & (mr < self.bin_edges[b + 1])
            n_b = int(mask.sum())
            if n_b == 0:
                self.u_thresholds[b] = float(np.quantile(u, 1.0 - self.alpha))
                self.nonconf_quantiles[b] = float(np.quantile(nonconf, 1.0 - self.alpha))
                continue

            q_level = min(1.0, ((1.0 - self.alpha) * (n_b + 1)) / n_b)
            # Finite-sample split conformal quantile uses ceiling ("higher") order statistic
            self.nonconf_quantiles[b] = float(np.quantile(nonconf[mask], q_level, method="higher"))
            # Calibrate abstention uncertainty threshold targeting desired retained accuracy
            self.u_thresholds[b] = float(np.quantile(u[mask], q_level, method="higher"))

        return {
            "bin_edges": self.bin_edges.tolist(),
            "u_thresholds": self.u_thresholds.tolist(),
            "nonconf_quantiles": self.nonconf_quantiles.tolist(),
        }

    def get_thresholds(self, missing_rates: torch.Tensor) -> torch.Tensor:
        mr_np = missing_rates.detach().cpu().numpy().reshape(-1)
        thrs = np.zeros_like(mr_np, dtype=np.float32)
        for i, val in enumerate(mr_np):
            b = int(np.searchsorted(self.bin_edges[1:-1], val, side="right"))
            b = min(max(0, b), self.n_bins - 1)
            thrs[i] = self.u_thresholds[b]
        return torch.from_numpy(thrs).to(missing_rates.device)

    @torch.no_grad()
    def evaluate_coverage(self, model: TriCMedNet, test_loader: DataLoader, device: torch.device) -> Dict[str, float]:
        model.eval()
        covered_list, accepted_list, correct_accepted = [], [], []
        for batch in test_loader:
            out = model(
                batch["x"].to(device),
                batch["m"].to(device),
                batch["delta"].to(device),
                batch["s"].to(device),
                batch["passage_tok_emb"].to(device),
                batch["passage_tok_mask"].to(device),
                batch["cred_feats"].to(device),
                batch["ret_scores"].to(device),
            )
            mr = out["missing_rate"].squeeze(-1).cpu().numpy()
            u = out["uncertainty"].squeeze(-1).cpu().numpy()
            probs = out["probs"].cpu().numpy()
            y = batch["y"].numpy()
            preds = np.argmax(probs, axis=-1)

            for i in range(len(y)):
                b = min(max(0, int(np.searchsorted(self.bin_edges[1:-1], mr[i], side="right"))), self.n_bins - 1)
                nonconf_y = 1.0 - probs[i, y[i]]
                covered_list.append(float(nonconf_y <= self.nonconf_quantiles[b]))
                is_acc = u[i] <= self.u_thresholds[b]
                accepted_list.append(float(is_acc))
                if is_acc:
                    correct_accepted.append(float(preds[i] == y[i]))

        return {
            "conformal_coverage": float(np.mean(covered_list)) if covered_list else 0.0,
            "selective_coverage": float(np.mean(accepted_list)) if accepted_list else 0.0,
            "selective_accuracy": float(np.mean(correct_accepted)) if correct_accepted else 0.0,
        }
