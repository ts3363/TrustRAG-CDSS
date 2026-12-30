"""Stage 0a: Pretrain MG-SSM with masked-value reconstruction on observed ICU trajectories."""

from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tricmednet.models.mgssm import MGSSM
from tricmednet.training.corruptor import compute_delta_torch


def pretrain_mgssm(
    mgssm: MGSSM,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    mask_ratio: float = 0.25,
    grad_clip: float = 1.0,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = False,
    checkpoint_path: Optional[str | Path] = None,
) -> Dict[str, list]:
    """
    Mask `mask_ratio` of observed cells in (x, m, delta) and train MGSSM.recon_head
    to reconstruct normalized values at the masked locations.
    """
    mgssm.to(device)
    optimizer = torch.optim.AdamW(mgssm.parameters(), lr=lr, weight_decay=weight_decay)
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history = {"train_recon_mse": [], "val_recon_mse": []}

    for epoch in range(epochs):
        mgssm.train()
        total_loss, total_cnt = 0.0, 0
        for batch in train_loader:
            x = batch["x"].to(device)
            m = batch["m"].to(device)

            # Randomly hide mask_ratio of observed cells
            hide_rand = torch.rand_like(m)
            hide_mask = ((hide_rand < mask_ratio) & (m > 0.5)).float()
            m_in = (m - hide_mask).clamp(0.0, 1.0)
            delta_in = compute_delta_torch(m_in)
            x_in = x * m_in

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = mgssm(x_in, m_in, delta_in)
                sq_err = (out["x_recon"] - x) ** 2
                # Focus loss primarily on masked observed cells (+ small anchor on visible cells)
                loss = (sq_err * hide_mask).sum() / hide_mask.sum().clamp(min=1.0)
                if hide_mask.sum() < 1:
                    loss = (sq_err * m).sum() / m.sum().clamp(min=1.0)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(mgssm.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item()) * x.shape[0]
            total_cnt += x.shape[0]

        history["train_recon_mse"].append(total_loss / max(1, total_cnt))

        if val_loader is not None:
            mgssm.eval()
            v_loss, v_cnt = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    x = batch["x"].to(device)
                    m = batch["m"].to(device)
                    hide_mask = ((torch.rand_like(m) < mask_ratio) & (m > 0.5)).float()
                    m_in = (m - hide_mask).clamp(0.0, 1.0)
                    delta_in = compute_delta_torch(m_in)
                    out = mgssm(x * m_in, m_in, delta_in)
                    loss = (((out["x_recon"] - x) ** 2) * hide_mask).sum() / hide_mask.sum().clamp(min=1.0)
                    v_loss += float(loss.item()) * x.shape[0]
                    v_cnt += x.shape[0]
            history["val_recon_mse"].append(v_loss / max(1, v_cnt))

    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(mgssm.state_dict(), checkpoint_path)

    return history
