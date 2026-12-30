"""Integration tests for PhysioNet MIMIC-IV / eICU CSV.GZ extractors, prepare_physionet CLI, and data_dir benchmark."""

import pandas as pd
import torch

from tricmednet.data.harmonize import FEATURE_INDEX
from tricmednet.data.prepare_physionet import run_prepare_physionet
from tricmednet.eval.multi_seed_benchmark import run_multi_seed_benchmark


def _create_mock_physionet_dirs(tmp_path):
    mimic_dir = tmp_path / "mimic"
    (mimic_dir / "hosp").mkdir(parents=True)
    (mimic_dir / "icu").mkdir(parents=True)

    # 12 stays: 10 valid adults >=24h, 1 pediatric (age 16), 1 short stay (<24h)
    n_valid = 12
    stays_rows = []
    pat_rows = []
    adm_rows = []
    base_time = pd.Timestamp("2023-01-01 00:00:00")
    for i in range(n_valid + 2):
        pid = 1000 + i
        hid = 2000 + i
        sid = 3000 + i
        age = 16 if i == n_valid else (25 + (i * 5) % 60)
        los_days = 0.5 if i == n_valid + 1 else 3.0  # 12h vs 72h
        stays_rows.append({
            "subject_id": pid,
            "hadm_id": hid,
            "stay_id": sid,
            "intime": (base_time + pd.Timedelta(days=i)).strftime("%Y-%m-%d %H:%M:%S"),
            "los": los_days,
        })
        pat_rows.append({"subject_id": pid, "gender": "F" if i % 2 == 0 else "M", "anchor_age": age})
        adm_rows.append({
            "subject_id": pid,
            "hadm_id": hid,
            "admission_type": "EW EMER.",
            "hospital_expire_flag": 1 if i % 3 == 0 else 0,
        })

    pd.DataFrame(stays_rows).to_csv(mimic_dir / "icu" / "icustays.csv.gz", index=False, compression="gzip")
    pd.DataFrame(pat_rows).to_csv(mimic_dir / "hosp" / "patients.csv.gz", index=False, compression="gzip")
    pd.DataFrame(adm_rows).to_csv(mimic_dir / "hosp" / "admissions.csv.gz", index=False, compression="gzip")

    pd.DataFrame([
        {"itemid": 220045, "label": "Heart Rate"},
        {"itemid": 223761, "label": "Temperature Fahrenheit"},
        {"itemid": 223835, "label": "Inspired O2 Fraction"},
    ]).to_csv(mimic_dir / "icu" / "d_items.csv.gz", index=False, compression="gzip")

    pd.DataFrame([
        {"itemid": 50912, "label": "Creatinine"},
        {"itemid": 50971, "label": "Potassium"},
        {"itemid": 50813, "label": "Lactate"},
    ]).to_csv(mimic_dir / "hosp" / "d_labitems.csv.gz", index=False, compression="gzip")

    chart_rows = []
    lab_rows = []
    rx_rows = []
    for i in range(n_valid + 2):
        sid = 3000 + i
        hid = 2000 + i
        it = base_time + pd.Timedelta(days=i)
        # Valid <=48h events: Fahrenheit temp (100.4F -> 38.0C), fractional FiO2 (0.6 -> 60%)
        chart_rows.extend([
            {"stay_id": sid, "itemid": 220045, "charttime": (it + pd.Timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S"), "valuenum": 92.0 + i, "valueuom": "bpm"},
            {"stay_id": sid, "itemid": 223761, "charttime": (it + pd.Timedelta(hours=4)).strftime("%Y-%m-%d %H:%M:%S"), "valuenum": 100.4, "valueuom": "F"},
            {"stay_id": sid, "itemid": 223835, "charttime": (it + pd.Timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S"), "valuenum": 0.6, "valueuom": ""},
            # Post-48h leakage row -> MUST be dropped
            {"stay_id": sid, "itemid": 220045, "charttime": (it + pd.Timedelta(hours=55)).strftime("%Y-%m-%d %H:%M:%S"), "valuenum": 199.0, "valueuom": "bpm"},
        ])
        lab_rows.extend([
            {"hadm_id": hid, "itemid": 50912, "charttime": (it + pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S"), "valuenum": 1.2 + 0.1 * i, "valueuom": "mg/dL"},
            {"hadm_id": hid, "itemid": 50971, "charttime": (it + pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S"), "valuenum": 4.2, "valueuom": "mEq/L"},
            {"hadm_id": hid, "itemid": 50813, "charttime": (it + pd.Timedelta(hours=8)).strftime("%Y-%m-%d %H:%M:%S"), "valuenum": 1.8 + 0.2 * (i % 4), "valueuom": "mmol/L"},
        ])
        rx_rows.append({"hadm_id": hid, "starttime": (it + pd.Timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S"), "drug": "Lisinopril"})

    pd.DataFrame(chart_rows).to_csv(mimic_dir / "icu" / "chartevents.csv.gz", index=False, compression="gzip")
    pd.DataFrame(lab_rows).to_csv(mimic_dir / "hosp" / "labevents.csv.gz", index=False, compression="gzip")
    pd.DataFrame(rx_rows).to_csv(mimic_dir / "hosp" / "prescriptions.csv.gz", index=False, compression="gzip")

    # Mock eICU folder
    eicu_dir = tmp_path / "eicu"
    eicu_dir.mkdir(parents=True)
    eicu_pat = []
    eicu_vit = []
    eicu_lab = []
    eicu_med = []
    for j in range(6):
        esid = 9000 + j
        eicu_pat.append({
            "patientunitstayid": esid,
            "uniquepid": f"eP{j}",
            "gender": "Female" if j % 2 == 0 else "Male",
            "age": "> 89" if j == 0 else str(55 + j),
            "unitdischargeoffset": 3000,  # 50h >= 24h
            "hospitaldischargestatus": "Expired" if j % 2 == 0 else "Alive",
            "hospitaladmitsource": "Emergency Department",
        })
        eicu_vit.append({
            "patientunitstayid": esid,
            "observationoffset": 180,  # hour 3
            "heartrate": 88.0,
            "systemicmean": 72.0,
            "systemicsystolic": 115.0,
            "systemicdiastolic": 68.0,
            "respiration": 18.0,
            "sao2": 96.0,
            "temperature": 37.1,
        })
        eicu_lab.append({
            "patientunitstayid": esid,
            "labresultoffset": 240,  # hour 4
            "labname": "creatinine",
            "labresult": 1.4,
        })
        eicu_med.append({"patientunitstayid": esid, "drugstartoffset": 120, "drugname": "Furosemide"})

    pd.DataFrame(eicu_pat).to_csv(eicu_dir / "patient.csv.gz", index=False, compression="gzip")
    pd.DataFrame(eicu_vit).to_csv(eicu_dir / "vitalPeriodic.csv.gz", index=False, compression="gzip")
    pd.DataFrame(eicu_lab).to_csv(eicu_dir / "lab.csv.gz", index=False, compression="gzip")
    pd.DataFrame(eicu_med).to_csv(eicu_dir / "medication.csv.gz", index=False, compression="gzip")

    return mimic_dir, eicu_dir


def test_physionet_prepare_and_benchmark_end_to_end(tmp_path):
    mimic_dir, eicu_dir = _create_mock_physionet_dirs(tmp_path)
    out_dir = tmp_path / "processed"
    splits = run_prepare_physionet(mimic_dir=mimic_dir, eicu_dir=eicu_dir, out_dir=out_dir, seed=42)

    total_mimic = len(splits["train"]["y"]) + len(splits["val"]["y"]) + len(splits["test"]["y"])
    # Pediatric (age 16) and short (<24h) stays must be excluded -> exactly 12 valid stays
    assert total_mimic == 12
    assert len(splits["eicu_test"]["y"]) == 6

    # Verify unit conversion: Fahrenheit 100.4F -> 38.0C, FiO2 0.6 -> 60.0
    temp_idx = FEATURE_INDEX["temp"]
    fio2_idx = FEATURE_INDEX["fio2"]
    all_raw_last = torch.cat([
        torch.tensor(splits["train"]["raw_last"]),
        torch.tensor(splits["val"]["raw_last"]),
        torch.tensor(splits["test"]["raw_last"]),
    ], dim=0)
    assert torch.allclose(all_raw_last[:, temp_idx], torch.full((12,), 38.0), atol=0.1)
    assert torch.allclose(all_raw_last[:, fio2_idx], torch.full((12,), 60.0), atol=0.1)

    # Verify eICU '> 89' age parsing -> 90.0
    assert float(splits["eicu_test"]["s_raw"][0, 0]) == 90.0

    # Verify multi_seed_benchmark can consume `--data_dir` end-to-end
    paper_dir = tmp_path / "paper_out"
    summary = run_multi_seed_benchmark(
        seeds=[42],
        epochs=1,
        batch_size=4,
        device_str="cpu",
        out_dir=paper_dir,
        data_dir=out_dir,
    )
    assert (paper_dir / "tables.md").exists()
    assert (paper_dir / "fig1_risk_coverage.png").exists()
    assert "TriC-MedNet" in summary["models"]
