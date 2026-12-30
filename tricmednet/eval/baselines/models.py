"""GRU-D, LSTM, and Transformer clinical mortality baselines."""

from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tricmednet.eval.metrics import compute_classification_metrics, find_optimal_f1_threshold


class GRUD(nn.Module):
    """
    Che et al. (2018) GRU-D for multivariate irregular time series with missingness masks & decay:
      x_hat_t = m_t * x_t + (1 - m_t) * (gamma_x_t * x_last + (1 - gamma_x_t) * x_mean)
      h_t     = GRUCell([x_hat_t, m_t], gamma_h_t * h_{t-1})
    """

    def __init__(self, n_features: int = 40, n_static: int = 4, hidden_dim: int = 128, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim

        # Trainable feature-wise decay for inputs and hidden state
        self.w_gamma_x = nn.Parameter(torch.zeros(n_features))
        self.b_gamma_x = nn.Parameter(torch.ones(n_features) * -1.0)
        self.w_gamma_h = nn.Linear(n_features, hidden_dim)

        self.x_mean = nn.Parameter(torch.zeros(n_features), requires_grad=False)
        self.gru_cell = nn.GRUCell(n_features * 2, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + n_static, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, m: torch.Tensor, delta: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = torch.zeros((B, self.hidden_dim), device=x.device, dtype=x.dtype)
        x_last = torch.zeros((B, D), device=x.device, dtype=x.dtype)

        for t in range(T):
            x_t = x[:, t, :]
            m_t = m[:, t, :]
            d_t = delta[:, t, :].clamp(min=0.0)

            gamma_x = torch.exp(-F.relu(d_t * F.softplus(self.w_gamma_x) + self.b_gamma_x))
            gamma_h = torch.exp(-F.relu(self.w_gamma_h(d_t)))

            x_imp = gamma_x * x_last + (1.0 - gamma_x) * self.x_mean.unsqueeze(0)
            x_hat = m_t * x_t + (1.0 - m_t) * x_imp
            x_last = m_t * x_t + (1.0 - m_t) * x_last

            h_decayed = gamma_h * h
            h = self.gru_cell(torch.cat([x_hat, m_t], dim=-1), h_decayed)

        return self.head(torch.cat([h, s], dim=-1))


class LSTMBaseline(nn.Module):
    """Standard LSTM reading [x * m, m, log1p(delta)] + static s."""

    def __init__(self, n_features: int = 40, n_static: int = 4, hidden_dim: int = 128, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features * 3,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + n_static, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, m: torch.Tensor, delta: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x * m, m, torch.log1p(delta.clamp(min=0.0))], dim=-1)
        out, _ = self.lstm(inp)
        return self.head(torch.cat([out[:, -1, :], s], dim=-1))


class TransformerBaseline(nn.Module):
    """Temporal Transformer encoder reading [x * m, m, log1p(delta)] + positional encodings + static s."""

    def __init__(
        self,
        n_features: int = 40,
        n_static: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        max_len: int = 48,
        num_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(n_features * 3, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model + n_static, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, m: torch.Tensor, delta: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x * m, m, torch.log1p(delta.clamp(min=0.0))], dim=-1)
        h = self.in_proj(inp) + self.pos_emb[:, : inp.shape[1], :]
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.head(torch.cat([pooled, s], dim=-1))


def train_and_eval_baseline(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int = 10,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
    extra_loaders: Optional[Dict[str, DataLoader]] = None,
    return_preds: bool = False,
) -> Dict[str, object]:
    """Train a temporal baseline (GRU-D, LSTM, or Transformer) and evaluate across splits."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_auroc = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    def _predict(loader: DataLoader):
        model.eval()
        ps, ys = [], []
        with torch.no_grad():
            for batch in loader:
                logits = model(
                    batch["x"].to(device),
                    batch["m"].to(device),
                    batch["delta"].to(device),
                    batch["s"].to(device),
                )
                prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                ps.append(prob)
                ys.append(batch["y"].numpy())
        return np.concatenate(ps), np.concatenate(ys)

    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            x = batch["x"].to(device)
            m = batch["m"].to(device)
            delta = batch["delta"].to(device)
            s = batch["s"].to(device)
            y = batch["y"].to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(x, m, delta, s)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        vp, vy = _predict(val_loader)
        vm = compute_classification_metrics(vp, vy)
        if vm["auroc"] > best_auroc:
            best_auroc = vm["auroc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    vp, vy = _predict(val_loader)
    val_thr = find_optimal_f1_threshold(vp, vy)

    tp, ty = _predict(test_loader)
    # Use predictive binary entropy as uncertainty proxy for AURC comparison
    ent = -(
        np.clip(tp, 1e-6, 1 - 1e-6) * np.log(np.clip(tp, 1e-6, 1 - 1e-6))
        + np.clip(1 - tp, 1e-6, 1 - 1e-6) * np.log(np.clip(1 - tp, 1e-6, 1 - 1e-6))
    )
    results = {
        "val": compute_classification_metrics(vp, vy, val_threshold=val_thr),
        "test": compute_classification_metrics(tp, ty, uncertainty=ent, val_threshold=val_thr),
    }

    if extra_loaders:
        for name, ldr in extra_loaders.items():
            ep, ey = _predict(ldr)
            e_ent = -(
                np.clip(ep, 1e-6, 1 - 1e-6) * np.log(np.clip(ep, 1e-6, 1 - 1e-6))
                + np.clip(1 - ep, 1e-6, 1 - 1e-6) * np.log(np.clip(1 - ep, 1e-6, 1 - 1e-6))
            )
            results[name] = compute_classification_metrics(ep, ey, uncertainty=e_ent, val_threshold=val_thr)

    if return_preds:
        results["test_preds"] = {"probs_pos": tp, "y": ty, "uncertainty": ent}

    return results
