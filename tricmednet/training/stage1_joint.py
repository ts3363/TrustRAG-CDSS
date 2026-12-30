"""Stage 1: Joint min-max training of TriC-MedNet and AdversarialCorruptor with EMA causal attribution."""

from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tricmednet.eval.metrics import compute_classification_metrics
from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.training.corruptor import (
    AdversarialCorruptor,
    compute_delta_torch,
    corrupt_evidence_contradicting,
    corrupt_evidence_irrelevant,
    corrupt_staleness,
    simulate_hospital_ordering,
)
from tricmednet.training.curriculum import (
    CorruptionCurriculum,
    clone_frozen_ema,
    update_ema,
)
from tricmednet.training.losses import (
    TriCMedNetLoss,
    evidential_loss,
    intervention_loss,
)


@torch.no_grad()
def compute_causal_attribution_targets(
    ema_model: TriCMedNet,
    x: torch.Tensor,
    m: torch.Tensor,
    delta: torch.Tensor,
    s: torch.Tensor,
    p_emb: torch.Tensor,
    p_mask: torch.Tensor,
    cred: torch.Tensor,
    ret_scores: torch.Tensor,
) -> torch.Tensor:
    """
    Compute faithful causal doubt targets Delta u_c = max(0, u'(corrupted by c) - u'(clean))
    using a frozen EMA copy of the model, with 'inherent' as clean uncertainty residual.
    Order matches ATTRIBUTION_COMPONENTS: [missing, stale, conflict, retrieval, inherent].
    """
    u_clean = ema_model(x, m, delta, s, p_emb, p_mask, cred, ret_scores)["uncertainty"].squeeze(-1)

    # 1. Missing corruption alone (drop 25% of observed cells randomly)
    drop_m = ((torch.rand_like(m) < 0.25) & (m > 0.5)).float()
    m_miss = (m - drop_m).clamp(0.0, 1.0)
    u_miss = ema_model(x * m_miss, m_miss, compute_delta_torch(m_miss), s, p_emb, p_mask, cred, ret_scores)[
        "uncertainty"
    ].squeeze(-1)
    du_miss = F.relu(u_miss - u_clean)

    # 2. Stale corruption alone
    x_st, m_st, d_st, _ = corrupt_staleness(x, m, delta, drop_recent_hours=10)
    u_stale = ema_model(x_st, m_st, d_st, s, p_emb, p_mask, cred, ret_scores)["uncertainty"].squeeze(-1)
    du_stale = F.relu(u_stale - u_clean)

    # 3. Conflict corruption alone
    emb_c, msk_c, cred_c, ret_c = corrupt_evidence_contradicting(p_emb, p_mask, cred, ret_scores)
    u_conf = ema_model(x, m, delta, s, emb_c, msk_c, cred_c, ret_c)["uncertainty"].squeeze(-1)
    du_conf = F.relu(u_conf - u_clean)

    # 4. Retrieval degradation alone
    emb_r, msk_r, cred_r, ret_r = corrupt_evidence_irrelevant(p_emb, p_mask, cred, ret_scores)
    u_ret = ema_model(x, m, delta, s, emb_r, msk_r, cred_r, ret_r)["uncertainty"].squeeze(-1)
    du_ret = F.relu(u_ret - u_clean)

    # 5. Inherent residual
    du_inh = u_clean.clamp(min=1e-3)

    raw_shares = torch.stack([du_miss, du_stale, du_conf, du_ret, du_inh], dim=-1) + 1e-4
    return raw_shares / raw_shares.sum(dim=-1, keepdim=True)


def evaluate_model(
    model: TriCMedNet,
    loader: DataLoader,
    device: torch.device,
    use_reliability_discount: bool = True,
    use_conflict_inflation: bool = True,
) -> Dict[str, object]:
    model.eval()
    probs_all, y_all, u_all = [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(
                batch["x"].to(device),
                batch["m"].to(device),
                batch["delta"].to(device),
                batch["s"].to(device),
                batch["passage_tok_emb"].to(device),
                batch["passage_tok_mask"].to(device),
                batch["cred_feats"].to(device),
                batch["ret_scores"].to(device),
                use_reliability_discount=use_reliability_discount,
                use_conflict_inflation=use_conflict_inflation,
            )
            probs_all.append(out["probs"][:, 1].cpu().numpy())
            y_all.append(batch["y"].numpy())
            u_all.append(out["uncertainty"].squeeze(-1).cpu().numpy())

    probs_np = np.concatenate(probs_all)
    y_np = np.concatenate(y_all)
    u_np = np.concatenate(u_all)
    metrics = compute_classification_metrics(probs_np, y_np, uncertainty=u_np)
    return {"metrics": metrics, "probs_pos": probs_np, "y": y_np, "uncertainty": u_np}


def train_joint_stage1(
    model: TriCMedNet,
    corruptor: AdversarialCorruptor,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg_stage1: Dict[str, object],
    target_ordering_rates: Optional[torch.Tensor] = None,
    device: torch.device = torch.device("cpu"),
    use_corruptor: bool = True,
    use_intervention_loss: bool = True,
    use_reliability_discount: bool = True,
    use_conflict_inflation: bool = True,
    checkpoint_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """
    Joint min-max training loop with curriculum, EMA causal attribution, intervention & invariance losses.
    """
    model.to(device)
    corruptor.to(device)
    ema_model = clone_frozen_ema(model).to(device)

    epochs = int(cfg_stage1.get("epochs", 15))
    lr_new = float(cfg_stage1.get("lr_new", 1e-3))
    lr_adapter = float(cfg_stage1.get("lr_adapter", 1e-4))
    lr_corr = float(cfg_stage1.get("lr_corruptor", 5e-4))
    weight_decay = float(cfg_stage1.get("weight_decay", 1e-4))
    grad_clip = float(cfg_stage1.get("grad_clip", 1.0))
    ema_decay = float(cfg_stage1.get("ema_decay", 0.995))
    use_amp = bool(cfg_stage1.get("amp", True)) and device.type == "cuda"

    cur_cfg = cfg_stage1.get("curriculum", {})
    curriculum = CorruptionCurriculum(
        warmup_epochs=int(cur_cfg.get("warmup_epochs", 2)),
        mild_epochs=int(cur_cfg.get("mild_epochs", 3)),
        total_epochs=epochs,
        beta_start=float(cur_cfg.get("beta_start", 0.05)),
        beta_max=float(cur_cfg.get("beta_max", 0.35)),
    )
    entropy_bonus = float(cur_cfg.get("entropy_bonus", 0.05))
    budget_penalty_w = float(cur_cfg.get("budget_penalty", 2.0))

    loss_weights = cfg_stage1.get("loss_weights", {})
    criterion = TriCMedNetLoss(loss_weights)

    adapter_params, main_params = [], []
    for name, p in model.named_parameters():
        if "lora_" in name:
            adapter_params.append(p)
        else:
            main_params.append(p)

    opt_pred = torch.optim.AdamW(
        [
            {"params": main_params, "lr": lr_new},
            {"params": adapter_params, "lr": lr_adapter if adapter_params else lr_new},
        ],
        weight_decay=weight_decay,
    )
    opt_corr = torch.optim.AdamW(corruptor.parameters(), lr=lr_corr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1e9
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    history = {"train_loss": [], "val_auroc": [], "val_ece": []}

    for epoch in range(epochs):
        sched = curriculum.get_stage_and_beta(epoch)
        beta = float(sched["beta"])
        corr_active = use_corruptor and (float(sched["corruptor_active"]) > 0.5)

        model.train()
        corruptor.train()
        epoch_loss, count = 0.0, 0

        for step_idx, batch in enumerate(train_loader):
            x = batch["x"].to(device)
            m = batch["m"].to(device)
            delta = batch["delta"].to(device)
            s = batch["s"].to(device)
            y = batch["y"].to(device)
            p_emb = batch["passage_tok_emb"].to(device)
            p_mask = batch["passage_tok_mask"].to(device)
            cred = batch["cred_feats"].to(device)
            ret_scores = batch["ret_scores"].to(device)
            app_labels = batch["app_labels"].to(device)
            unk_mask = batch["unknown_mask"].to(device)
            conf_mat = batch["conflict_matrix"].to(device)
            B = x.shape[0]

            # 1. Corruptor maximization step (when curriculum is active)
            if corr_active:
                opt_corr.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    c_out = corruptor(x, m, delta, beta=beta, hard=True)
                    p_on_corr = model(
                        c_out["x"],
                        c_out["m"],
                        c_out["delta"],
                        s,
                        p_emb,
                        p_mask,
                        cred,
                        ret_scores,
                        use_reliability_discount=use_reliability_discount,
                        use_conflict_inflation=use_conflict_inflation,
                    )
                    task_loss_corr = evidential_loss(p_on_corr["alpha"], y, epoch=epoch)
                    # Corruptor maximizes task_loss_corr - budget_penalty + entropy_bonus
                    corr_obj = -(
                        task_loss_corr
                        - budget_penalty_w * c_out["budget_penalty"]
                        + entropy_bonus * c_out["entropy"]
                    )
                scaler.scale(corr_obj).backward()
                scaler.unscale_(opt_corr)
                torch.nn.utils.clip_grad_norm_(corruptor.parameters(), grad_clip)
                scaler.step(opt_corr)
                scaler.update()

            # 2. Predictor minimization step
            opt_pred.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                # Decide clean vs corrupted trajectory for this batch
                intensities = torch.zeros((B, 3), device=device, dtype=x.dtype)
                x_in, m_in, delta_in = x, m, delta
                emb_in, msk_in, cred_in, ret_in = p_emb, p_mask, cred, ret_scores

                if corr_active and (step_idx % 2 == 1):
                    with torch.no_grad():
                        c_det = corruptor(x, m, delta, beta=beta, hard=True)
                    x_in, m_in, delta_in = c_det["x"], c_det["m"], c_det["delta"]
                    x_in, m_in, delta_in, stale_int = corrupt_staleness(x_in, m_in, delta_in, drop_recent_hours=4)
                    # Branch intensities: [temporal, evidence, completeness]
                    t_int = (c_det["drop_rate"] + 0.5 * stale_int).clamp(0.0, 1.0)
                    c_int = (1.0 - m_in.mean(dim=(1, 2))).clamp(0.0, 1.0)
                    if step_idx % 4 == 3:
                        emb_in, msk_in, cred_in, ret_in = corrupt_evidence_contradicting(
                            p_emb, p_mask, cred, ret_scores
                        )
                        e_int = torch.full((B,), 0.6, device=device, dtype=x.dtype)
                    else:
                        e_int = torch.zeros((B,), device=device, dtype=x.dtype)
                    intensities = torch.stack([t_int, e_int, c_int], dim=-1)

                out_main = model(
                    x_in,
                    m_in,
                    delta_in,
                    s,
                    emb_in,
                    msk_in,
                    cred_in,
                    ret_in,
                    use_reliability_discount=use_reliability_discount,
                    use_conflict_inflation=use_conflict_inflation,
                )

                # Intervention loss (on clean subset)
                l_int_val = None
                if use_intervention_loss:
                    empty_mask = torch.zeros((B, p_emb.shape[1]), device=device, dtype=x.dtype)
                    out_empty = model(
                        x, m, delta, s, p_emb, p_mask, cred, ret_scores,
                        passage_valid_mask=empty_mask,
                        use_reliability_discount=use_reliability_discount,
                        use_conflict_inflation=use_conflict_inflation,
                    )
                    emb_irr, msk_irr, cred_irr, ret_irr = corrupt_evidence_irrelevant(p_emb, p_mask, cred, ret_scores)
                    out_irr = model(
                        x, m, delta, s, emb_irr, msk_irr, cred_irr, ret_irr,
                        use_reliability_discount=use_reliability_discount,
                        use_conflict_inflation=use_conflict_inflation,
                    )
                    emb_con, msk_con, cred_con, ret_con = corrupt_evidence_contradicting(
                        p_emb, p_mask, cred, ret_scores
                    )
                    out_con = model(
                        x, m, delta, s, emb_con, msk_con, cred_con, ret_con,
                        use_reliability_discount=use_reliability_discount,
                        use_conflict_inflation=use_conflict_inflation,
                    )
                    out_clean_int = model(
                        x, m, delta, s, p_emb, p_mask, cred, ret_scores,
                        use_reliability_discount=use_reliability_discount,
                        use_conflict_inflation=use_conflict_inflation,
                    )
                    l_int_val = intervention_loss(
                        p_clean=out_clean_int["probs"],
                        u_clean=out_clean_int["uncertainty"],
                        p_irr=out_irr["probs"],
                        p_no_evid=out_empty["probs"],
                        u_no_evid=out_empty["uncertainty"],
                        u_sup=out_clean_int["uncertainty"],
                        u_con=out_con["uncertainty"],
                        margin=float(loss_weights.get("int_margin", 0.10)),
                    )

                # Invariance loss under simulated hospital ordering rates
                l_inv_val = None
                if target_ordering_rates is not None:
                    x_hosp, m_hosp, d_hosp = simulate_hospital_ordering(x, m, target_ordering_rates)
                    out_hosp = model(
                        x_hosp, m_hosp, d_hosp, s, p_emb, p_mask, cred, ret_scores,
                        use_reliability_discount=use_reliability_discount,
                        use_conflict_inflation=use_conflict_inflation,
                    )
                    p_main = out_main["probs"].clamp(1e-6, 1.0)
                    p_hosp = out_hosp["probs"].clamp(1e-6, 1.0)
                    kl_inv = F.kl_div(torch.log(p_hosp), p_main.detach(), reduction="batchmean")
                    rep_dist = F.mse_loss(out_hosp["z_fused"], out_main["z_fused"].detach())
                    l_inv_val = kl_inv + 0.1 * rep_dist

                # Causal attribution target via frozen EMA copy
                attr_target = compute_causal_attribution_targets(
                    ema_model, x, m, delta, s, p_emb, p_mask, cred, ret_scores
                )

                loss_dict = criterion(
                    out=out_main,
                    y=y,
                    app_labels=app_labels,
                    unknown_mask=unk_mask,
                    conflict_matrix=conf_mat,
                    epoch=epoch,
                    corruption_intensities=intensities,
                    attr_target=attr_target,
                    int_loss_val=l_int_val,
                    inv_loss_val=l_inv_val,
                )
                total_loss = loss_dict["total"]

            scaler.scale(total_loss).backward()
            scaler.unscale_(opt_pred)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt_pred)
            scaler.update()

            update_ema(ema_model, model, decay=ema_decay)

            epoch_loss += float(total_loss.item()) * B
            count += B

        history["train_loss"].append(epoch_loss / max(1, count))

        val_res = evaluate_model(
            model,
            val_loader,
            device,
            use_reliability_discount=use_reliability_discount,
            use_conflict_inflation=use_conflict_inflation,
        )
        v_auroc = val_res["metrics"]["auroc"]
        v_ece = val_res["metrics"]["ece"]
        history["val_auroc"].append(v_auroc)
        history["val_ece"].append(v_ece)

        score = v_auroc - 0.5 * v_ece
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_path)

    return history
