"""Unified CLI preprocessor for raw PhysioNet MIMIC-IV and eICU CSV/GZ archives."""

import argparse
from pathlib import Path
from typing import Dict, Optional

from tricmednet.data.build_tensors import prepare_splits_from_dataframes
from tricmednet.data.extract_eicu import extract_eicu_from_physionet
from tricmednet.data.extract_mimic import extract_mimic_from_physionet


def run_prepare_physionet(
    mimic_dir: str | Path,
    eicu_dir: Optional[str | Path] = None,
    out_dir: str | Path = "tricmednet/data/processed",
    max_stays: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Stream raw PhysioNet MIMIC-IV (and optional eICU) CSV/CSV.GZ tables,
    enforce strict <=48h zero-leakage filtering, build patient-ID grouped +
    temporal splits, normalize strictly on train observed cells, and save `.pt` bundles.
    """
    print(f"Extracting MIMIC-IV cohort from {mimic_dir} (max_stays={max_stays})...", flush=True)
    mimic_stays, mimic_hourly, mimic_meds = extract_mimic_from_physionet(
        mimic_dir=mimic_dir,
        max_stays=max_stays,
    )

    eicu_stays = eicu_hourly = eicu_meds = None
    if eicu_dir is not None:
        print(f"Extracting external eICU cohort from {eicu_dir} (max_stays={max_stays})...", flush=True)
        eicu_stays, eicu_hourly, eicu_meds = extract_eicu_from_physionet(
            eicu_dir=eicu_dir,
            max_stays=max_stays,
        )

    splits = prepare_splits_from_dataframes(
        mimic_stays=mimic_stays,
        mimic_hourly=mimic_hourly,
        mimic_meds=mimic_meds,
        eicu_stays=eicu_stays,
        eicu_hourly=eicu_hourly,
        eicu_meds=eicu_meds,
        T=48,
        seed=seed,
        save_dir=out_dir,
    )

    # Data quality & leakage verification summary
    train_p = set(splits["train"]["patient_ids"])
    val_p = set(splits["val"]["patient_ids"])
    test_p = set(splits["test"]["patient_ids"])
    overlap = len(train_p & val_p) + len(train_p & test_p) + len(val_p & test_p)

    print(f"\nSaved prepared splits to: {out_dir}")
    for name in ("train", "val", "test", "temporal_test", "eicu_test"):
        if name in splits:
            b = splits[name]
            n = len(b["y"])
            mort = float(b["y"].float().mean().item()) if n > 0 else 0.0
            obs_rate = float(b["m"].mean().item()) if n > 0 else 0.0
            print(f"  {name:14s}: stays={n:5d} | mortality={mort:.1%} | obs_rate={obs_rate:.1%}")
    print(f"  Patient-ID cross-split overlap count: {overlap}")
    return splits


def main():
    parser = argparse.ArgumentParser(description="Preprocess PhysioNet MIMIC-IV and eICU cohorts for TriC-MedNet")
    parser.add_argument("--mimic_dir", type=str, required=True, help="Root folder of MIMIC-IV CSV/CSV.GZ files")
    parser.add_argument("--eicu_dir", type=str, default=None, help="Optional root folder of eICU CSV/CSV.GZ files")
    parser.add_argument("--out_dir", type=str, default="tricmednet/data/processed", help="Output folder for .pt splits")
    parser.add_argument("--max_stays", type=int, default=None, help="Optional max stays cap for pilot experiments")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_prepare_physionet(
        mimic_dir=args.mimic_dir,
        eicu_dir=args.eicu_dir,
        out_dir=args.out_dir,
        max_stays=args.max_stays,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
