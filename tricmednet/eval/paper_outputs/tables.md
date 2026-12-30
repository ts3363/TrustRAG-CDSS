# TriC-MedNet Multi-Seed Benchmark Results (5 Seeds, n=300 stays)

## Table 1: Main Clinical Mortality Prediction & Calibration (MIMIC-sim Test)

| Model | AUROC ↑ | AUPRC ↑ | F1 ↑ | ECE ↓ | Brier ↓ | AURC ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRU-D** | 0.791 ± 0.082 | 0.690 ± 0.103 | 0.585 ± 0.064 | 0.149 ± 0.066 | 0.172 ± 0.042 | 0.120 ± 0.063 |
| **LSTM** | 0.801 ± 0.093 | 0.721 ± 0.109 | 0.564 ± 0.101 | 0.129 ± 0.044 | 0.188 ± 0.031 | 0.138 ± 0.062 |
| **Transformer** | 0.789 ± 0.124 | 0.696 ± 0.151 | 0.630 ± 0.139 | 0.207 ± 0.075 | 0.219 ± 0.030 | 0.172 ± 0.098 |
| **TriC-MedNet** | 0.779 ± 0.100 | 0.654 ± 0.128 | 0.605 ± 0.103 | 0.133 ± 0.034 | 0.178 ± 0.040 | 0.140 ± 0.076 |

## Table 2: Temporal Drift & Cross-Hospital Generalization (eICU External)

| Model | Temporal AUROC ↑ | Temporal ECE ↓ | eICU External AUROC ↑ | eICU External ECE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **GRU-D** | 0.775 ± 0.103 | 0.085 ± 0.023 | 0.766 ± 0.061 | 0.082 ± 0.025 |
| **LSTM** | 0.759 ± 0.079 | 0.113 ± 0.061 | 0.775 ± 0.069 | 0.093 ± 0.040 |
| **Transformer** | 0.748 ± 0.097 | 0.116 ± 0.052 | 0.778 ± 0.060 | 0.136 ± 0.066 |
| **TriC-MedNet** | 0.720 ± 0.097 | 0.069 ± 0.017 | 0.757 ± 0.060 | 0.079 ± 0.016 |

## Table 3: Ablation Study (MIMIC-sim Test)

| Variant | AUROC ↑ | ECE ↓ | Brier ↓ | AURC ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **TriC-MedNet (Full)** | 0.779 ± 0.100 | 0.133 ± 0.034 | 0.178 ± 0.040 | 0.140 ± 0.076 |
| w/o Reliability Discount | 0.758 ± 0.093 | 0.114 ± 0.048 | 0.217 ± 0.029 | 0.246 ± 0.150 |
| w/o Conflict Inflation | 0.774 ± 0.094 | 0.127 ± 0.066 | 0.211 ± 0.035 | 0.191 ± 0.072 |
| w/o Adversarial Corruptor | 0.785 ± 0.097 | 0.096 ± 0.062 | 0.200 ± 0.025 | 0.152 ± 0.066 |
| w/o Intervention Loss | 0.772 ± 0.106 | 0.120 ± 0.051 | 0.209 ± 0.031 | 0.147 ± 0.065 |

## Table 4: Mondrian Conformal Coverage & VoI Acquisition

- **Conformal Coverage (Target 85%):** 0.855 ± 0.044
- **Selective Coverage / Accuracy:** 0.834 ± 0.078 / 0.804 ± 0.109
- **Attribution Spearman Fidelity:** 0.347 ± 0.077
- **VoI Top-1 Δu Reduction:** -0.0002 ± 0.0003 (vs Random: -0.0002 ± 0.0001)
