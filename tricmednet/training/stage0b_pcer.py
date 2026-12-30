"""Stage 0b: Fine-tune PCER evidence reader on applicability & conflict-pair labels."""

from pathlib import Path
from typing import Dict, Optional
import torch
from torch.utils.data import DataLoader

from tricmednet.models.mgssm import MGSSM
from tricmednet.models.pcer import PCER
from tricmednet.training.losses import nli_and_conflict_loss


def train_pcer_stage0b(
    mgssm: MGSSM,
    pcer: PCER,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 12,
    lr_new: float = 1e-3,
    lr_lora: float = 2e-5,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = False,
    checkpoint_path: Optional[str | Path] = None,
) -> Dict[str, list]:
    """
    Fine-tune PCER LoRA adapters and applicability/conflict heads using frozen or low-lr MGSSM states H.
    """
    mgssm.to(device).eval()
    pcer.to(device)

    lora_params = []
    other_params = []
    for name, p in pcer.named_parameters():
        if "lora_" in name:
            lora_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr_new},
            {"params": lora_params, "lr": lr_lora if lora_params else lr_new},
        ],
        weight_decay=weight_decay,
    )
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history = {"train_nli_loss": [], "val_nli_loss": []}

    for epoch in range(epochs):
        pcer.train()
        total_loss, total_cnt = 0.0, 0
        for batch in train_loader:
            x = batch["x"].to(device)
            m = batch["m"].to(device)
            delta = batch["delta"].to(device)
            p_emb = batch["passage_tok_emb"].to(device)
            p_mask = batch["passage_tok_mask"].to(device)
            cred = batch["cred_feats"].to(device)
            app_labels = batch["app_labels"].to(device)
            unk_mask = batch["unknown_mask"].to(device)
            conf_mat = batch["conflict_matrix"].to(device)

            with torch.no_grad():
                H = mgssm(x, m, delta)["H"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                p_out = pcer(H, p_emb, p_mask, cred)
                loss = nli_and_conflict_loss(
                    p_out["app_logits"], app_labels, unk_mask, p_out["conflict_logits"], conf_mat
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(pcer.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item()) * x.shape[0]
            total_cnt += x.shape[0]

        history["train_nli_loss"].append(total_loss / max(1, total_cnt))

        if val_loader is not None:
            pcer.eval()
            v_loss, v_cnt = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    x = batch["x"].to(device)
                    m = batch["m"].to(device)
                    delta = batch["delta"].to(device)
                    p_emb = batch["passage_tok_emb"].to(device)
                    p_mask = batch["passage_tok_mask"].to(device)
                    cred = batch["cred_feats"].to(device)
                    app_labels = batch["app_labels"].to(device)
                    unk_mask = batch["unknown_mask"].to(device)
                    conf_mat = batch["conflict_matrix"].to(device)
                    H = mgssm(x, m, delta)["H"]
                    p_out = pcer(H, p_emb, p_mask, cred)
                    loss = nli_and_conflict_loss(
                        p_out["app_logits"], app_labels, unk_mask, p_out["conflict_logits"], conf_mat
                    )
                    v_loss += float(loss.item()) * x.shape[0]
                    v_cnt += x.shape[0]
            history["val_nli_loss"].append(v_loss / max(1, v_cnt))

    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(pcer.state_dict(), checkpoint_path)

    return history
