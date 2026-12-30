# TriC-MedNet Real-Data Preparation Guide (PhysioNet MIMIC-IV & eICU)

This guide explains how to plug real PhysioNet **MIMIC-IV** and **eICU Collaborative Research Database** exports into TriC-MedNet once your credentialed access is approved (or using the open PhysioNet MIMIC-IV / eICU Demo datasets).

---

## 1. Expected Directory Layout

Point `--mimic_dir` and `--eicu_dir` to folders containing standard PhysioNet `.csv.gz` or `.csv` tables:

```text
data/raw/mimic-iv/
├── hosp/
│   ├── patients.csv.gz
│   ├── admissions.csv.gz
│   ├── d_labitems.csv.gz
│   ├── labevents.csv.gz
│   └── prescriptions.csv.gz      # optional (<=48h active meds for safety module)
└── icu/
    ├── icustays.csv.gz
    ├── d_items.csv.gz
    └── chartevents.csv.gz

data/raw/eicu/
├── patient.csv.gz
├── vitalPeriodic.csv.gz
├── lab.csv.gz
└── medication.csv.gz             # optional
```

*(Flat directories without `hosp/` or `icu/` subfolders are also automatically detected.)*

---

## 2. Build Harmonized Zero-Leakage `.pt` Splits

Activate your RTX 4060 CUDA environment first:

```powershell
.venv\Scripts\activate
```

### Pilot Run (e.g., first 2,000 stays)
```powershell
python -m tricmednet.data.prepare_physionet `
  --mimic_dir D:\physionet\mimic-iv-3.1 `
  --eicu_dir  D:\physionet\eicu-2.0 `
  --out_dir   tricmednet\data\processed `
  --max_stays 2000
```

### Full Cohort Run
```powershell
python -m tricmednet.data.prepare_physionet `
  --mimic_dir D:\physionet\mimic-iv-3.1 `
  --eicu_dir  D:\physionet\eicu-2.0 `
  --out_dir   tricmednet\data\processed
```

What this enforces automatically:
1. **Cohort Filter:** Adult stays (`age >= 18`) with ICU length of stay `>= 24` hours.
2. **Strict 48h Leakage Guard:** Drops any chart/lab/prescription timestamp outside `[0, 48)` hours from ICU `intime` (never reads discharge summaries or post-48h outcomes).
3. **Unit Harmonization:** Converts Fahrenheit to Celsius, fractional `FiO2` to `%`, SI units to canonical units, and handles `> 89` eICU age strings.
4. **Train-Only Normalization & Disjoint Splits:** Patient-ID grouped `70/15/15` splits (`train.pt`, `val.pt`, `test.pt`), chronological `temporal_test.pt`, and external `eicu_test.pt` normalized strictly using `train` observed statistics.

---

## 3. Train & Benchmark on Prepared PhysioNet Splits (RTX 4060 CUDA)

### A. Run 5-Seed Paper Benchmark + Generate LaTeX Tables & 300 DPI Plots
```powershell
python -m tricmednet.eval.multi_seed_benchmark `
  --data_dir tricmednet\data\processed `
  --seeds 42 43 44 45 46 `
  --epochs 25 `
  --batch_size 32 `
  --device cuda `
  --out_dir tricmednet\eval\paper_outputs_physionet
```

### B. Train Calibrated Dashboard Checkpoint on Real Cohort
```powershell
python -m tricmednet.app.train_dashboard_ckpt `
  --data_dir tricmednet\data\processed `
  --epochs 20 `
  --device cuda
```

---

## 4. Optional: Enable Pre-Trained BioBERT Passage Cache

On your machine with HuggingFace internet access, download `dmis-lab/biobert-base-cased-v1.2` once and set `encoder_mode: "biobert"` in [model.yaml](configs/model.yaml):

```powershell
python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('dmis-lab/biobert-base-cased-v1.2'); AutoModel.from_pretrained('dmis-lab/biobert-base-cased-v1.2')"
```
