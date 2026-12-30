"""Train and save a calibrated TriC-MedNet dashboard checkpoint on RTX 4060 CUDA (or CPU)."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from tricmednet.configs import load_all_configs
from tricmednet.data.build_tensors import load_prepared_splits, prepare_splits_from_dataframes
from tricmednet.data.dataset import TriCMedNetDataset
from tricmednet.data.synthetic import generate_synthetic_icu_cohort
from tricmednet.models.tricmednet import TriCMedNet
from tricmednet.retrieval.hybrid import HybridEvidenceRetriever
from tricmednet.retrieval.index import PassageIndex
from tricmednet.training.calibrate import MondrianConformalCalibrator
from tricmednet.training.corruptor import AdversarialCorruptor
from tricmednet.training.curriculum import resolve_device, set_seed
from tricmednet.training.stage0a_mgssm import pretrain_mgssm
from tricmednet.training.stage0b_pcer import train_pcer_stage0b
from tricmednet.training.stage1_joint import evaluate_model, train_joint_stage1
from tricmednet.training.stage2_voi import train_voi_and_bandit_stage2


DEFAULT_CKPT_PATH = Path("tricmednet/checkpoints/tricmednet_dashboard.pt")


def train_and_save_dashboard_checkpoint(
    n_stays: int = 320,
    epochs: int = 5,
    batch_size: int = 32,
    device_str: str = "auto",
    seed: int = 42,
    output_path: str | Path = DEFAULT_CKPT_PATH,
    data_dir: str | Path | None = None,
) -> Path:
    set_seed(seed)
    device = resolve_device(device_str)
    cfgs = load_all_configs()
    cfg_data = cfgs["data"]
    cfg_model = cfgs["model"]
    cfg_s1 = dict(cfgs["stage1"])
    cfg_s1["epochs"] = epochs
    cfg_s1["curriculum"]["warmup_epochs"] = max(1, epochs // 3)
    cfg_s1["curriculum"]["mild_epochs"] = max(1, epochs // 3)

    if data_dir is not None:
        splits = load_prepared_splits(data_dir)
    else:
        mimic_stays, mimic_hourly, mimic_meds, _ = generate_synthetic_icu_cohort(
            n_stays=n_stays, horizon_hours=48, seed=seed, hospital_style="mimic"
        )
        eicu_stays, eicu_hourly, eicu_meds, _ = generate_synthetic_icu_cohort(
            n_stays=max(80, n_stays // 4), horizon_hours=48, seed=seed + 1, hospital_style="eicu"
        )
        splits = prepare_splits_from_dataframes(
            mimic_stays, mimic_hourly, mimic_meds, eicu_stays, eicu_hourly, eicu_meds, T=48, seed=seed
        )

    passage_index = PassageIndex(
        rules_path=cfg_data["paths"]["rules_file"],
        guidelines_path=cfg_data["paths"]["guidelines_file"],
        include_paraphrases=True,
        passage_len=int(cfg_model["pcer"]["passage_len"]),
        hidden_dim=int(cfg_model["pcer"]["hidden_dim"]),
        encoder_mode=str(cfg_model["pcer"]["encoder_mode"]),
    )
    retriever = HybridEvidenceRetriever(passage_index)
    train_rule_idx = np.array(
        [i for i, p in enumerate(passage_index.passages) if p.get("split", "train") == "train"],
        dtype=np.int64,
    )

    k = int(cfg_data["dimensions"]["k"])
    train_ds = TriCMedNetDataset(splits["train"], passage_index, retriever, top_k=k, allowed_passage_indices=train_rule_idx)
    val_ds = TriCMedNetDataset(splits["val"], passage_index, retriever, top_k=k, allowed_passage_indices=train_rule_idx)
    test_ds = TriCMedNetDataset(splits["test"], passage_index, retriever, top_k=k)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    D, S = int(cfg_data["dimensions"]["D"]), int(cfg_data["dimensions"]["S"])
    model = TriCMedNet(
        n_features=D,
        n_static=S,
        d=int(cfg_model["model"]["d"]),
        num_classes=int(cfg_data["dimensions"]["K"]),
        ssm_state_dim=int(cfg_model["mgssm"]["ssm_state_dim"]),
        mgssm_layers=int(cfg_model["mgssm"]["num_layers"]),
        hidden_dim_text=int(cfg_model["pcer"]["hidden_dim"]),
        query_steps=int(cfg_model["pcer"]["query_steps"]),
        num_heads=int(cfg_model["pcer"]["num_heads"]),
        lora_r=int(cfg_model["pcer"]["lora_r"]),
        lora_alpha=float(cfg_model["pcer"]["lora_alpha"]),
        dropout=float(cfg_model["model"]["dropout"]),
    )
    corruptor = AdversarialCorruptor(n_features=D)
    eicu_rates = torch.from_numpy(splits["eicu_ordering_rates"])

    pretrain_mgssm(model.mgssm, train_loader, val_loader, epochs=max(2, epochs), device=device)
    train_pcer_stage0b(model.mgssm, model.pcer, train_loader, val_loader, epochs=max(2, epochs), device=device)
    train_joint_stage1(
        model, corruptor, train_loader, val_loader, cfg_s1, target_ordering_rates=eicu_rates, device=device
    )
    train_voi_and_bandit_stage2(model, train_loader, epochs=max(2, epochs), device=device)

    calibrator = MondrianConformalCalibrator(n_bins=3, alpha=0.15)
    cal_summary = calibrator.fit(model, val_loader, device)
    test_eval = evaluate_model(model, test_loader, device)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {k_name: v.cpu() for k_name, v in model.state_dict().items()},
            "stats": splits["stats"],
            "calibrator": cal_summary,
            "model_cfg": cfg_model,
            "data_cfg": cfg_data,
            "test_metrics": test_eval["metrics"],
        },
        out_p,
    )
    print(
        f"Saved TriC-MedNet dashboard checkpoint to {out_p} | "
        f"device={device} | test_auroc={test_eval['metrics']['auroc']:.3f} | "
        f"test_ece={test_eval['metrics']['ece']:.3f}"
    )
    return out_p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train calibrated TriC-MedNet dashboard checkpoint")
    parser.add_argument("--n_stays", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=str(DEFAULT_CKPT_PATH))
    parser.add_argument("--data_dir", type=str, default=None)
    args = parser.parse_args()

    train_and_save_dashboard_checkpoint(
        n_stays=args.n_stays,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device_str=args.device,
        output_path=args.output,
        data_dir=args.data_dir,
    )
