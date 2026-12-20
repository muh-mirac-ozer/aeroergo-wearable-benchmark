# PhysGuard-CfC: Physics-Informed Reliability-Gated Continuous-Time Sensing and Conformal Risk Control for Fault-Resilient Wearable Ergonomics

Deterministic, zero-leakage benchmarking, fault-resilient continuous-time neural sensing (`PhysGuard-CfC`), out-of-distribution (OOD) sensor fault detection, two-tier Conformal Risk Control (CRC) for occupational REBA ergonomics, and `INT8` ARM Cortex-M4/M7 deployment profiling across seven public wearable corpora: **UCI HAR**, **mHealth**, **PAMAP2 Protocol**, **UCI HAPT**, **LARa**, **Skoda Mini Checkpoint**, and **UCI OPPORTUNITY**.

The V1 benchmark, Streamlit telemetry cockpit, and original scripts remain archived under `src/`, `scripts/reproduce_all.sh`, and `results/`.

---

## Summary of V2 Results

- **Zero-Leakage Multi-Domain Audit (7 Corpora):** Strict subject- or episode-disjoint splits (`overlap = 0`), `100%` pure-activity windows, train-only normalization, `0` non-finite entries, and physical accelerometer norm verification (`UCI HAR` gravity-subtracted `body_acc` = `0.1446 g` vs gravity-inclusive `total_acc` = `1.0151 g`).
- **Compact `PhysGuard-CfC` Architecture:** Combines causal finite stabilization, AC-centered magnetometer decomposition (`Delta B` invariance), `S_tr`-referenced 6D channel quality gating (`alpha_c in (0, 1)`), channel-isolated multi-scale 2D convolutions, and a sparse `AutoNCP + CfC` head within `78.05–122.23 KB` FP32 (`21.56–34.99 KB` MCU `INT8` Flash).
- **Clean Accuracy and 22-Fold GroupKFold CV (12 Models):** Ranks #1 of 12 on `UCI HAR` (`0.9340`) and #1 of 7 CV models on industrial `LARa` (`0.6639 ± 0.0420`). Reaches `0.9982` on `mHealth`, `0.8975` on `Skoda` (`min_class_recall = 0.4938`), `0.8756` on `PAMAP2`, `0.6952` on `UCI HAPT`, and `0.5712` on `Opportunity`. Friedman tests are significant on all 5 CV corpora (`p = 0.0008–0.0220`); Exact McNemar reaches `p < 0.05` on `57/77` clean test comparisons.
- **Heavy Field Stress Resilience:** Across all 7 corpora, `PhysGuard-CfC` ranks #1 under severe Gaussian noise (`sigma = 1.0`: `0.6530` mean Macro-F1 vs `BiLSTM` `0.6188`, `ModernTCNLite` `0.6020`, `TinyHAR` `0.2618`, `ExtraTrees` `0.1208`) and complete 1-IMU node failure (`0.6044` vs `ModernTCNLite` `0.5338`), with flat ferromagnetic bias response from `Delta B = 30` (`0.7699`) to `Delta B = 120` (`0.7704`).
- **Zero-Shot OOD Sensor Fault Detection:** Raw reliability gate scores (`1 - alpha`) achieve `1.0000` AUROC on all 7 `1-IMU Failure` scenarios (suppressed `alpha = 0.0336–0.2575` vs healthy `0.7033–0.8404`), `0.9698` on `Gaussian Noise (sigma = 0.50)` (`0.9912` combined), and `0.9972` on `Gaussian Noise (sigma = 1.00)` (`0.9997` combined).
- **Split-Conformal Prediction and Two-Tier REBA CRC:** Validation-only temperature scaling with `RAPS (alpha = 0.10)` yields `0.9453` mean coverage and `2.09` mean set size (`66.89%` singleton rate) across 7 corpora. `CRC-Trigger` reduces mean High-Risk REBA FNR from `10.71%` (`Calibrated Argmax`) to `3.07% / 2.01% / 1.36%` at `alpha = 0.05 / 0.02 / 0.01` with average set sizes `1.14 / 1.21 / 1.35`.
- **Real `INT8` ARM Cortex-M4/M7 Deployment:** Fits `7/7` corpora on ARM Cortex-M4 (`256 KB` SRAM budget: `21.56–34.99 KB` MCU Flash, `27.56–128.74 KB` total SRAM) with `-0.0001` mean Macro-F1 change (`0.8007` 7-corpus mean `INT8` Macro-F1).

---

## Repository Structure

```text
.
├── .streamlit/config.toml              # Minimal theme config for the archived V1 cockpit
├── CITATION.cff                        # V2 manuscript and software citation metadata
├── LICENSE                             # MIT License (2026)
├── README.md
├── requirements.txt                    # Verified Python 3.13 dependencies
├── scripts/
│   ├── reproduce_v2.sh                 # End-to-end V2 reproduction pipeline
│   └── reproduce_all.sh                # Archived V1 benchmark pipeline
├── src/
│   ├── v2/                             # V2 PhysGuard-CfC codebase
│   │   ├── datasets_industrial.py      # 7-corpus zero-leakage loaders & CV splits
│   │   ├── download_industrial.py      # Open-access industrial archive fetcher
│   │   ├── validate_v2_pipeline.py     # Leakage, purity, NaN, and SI norm audit
│   │   ├── models/
│   │   │   ├── physguard_cfc.py        # PhysGuard-CfC architecture & 6D quality gate
│   │   │   └── modern_sota.py          # Attend&Discriminate, ModernTCN-lite, HART-lite, ResNet1D-SE
│   │   ├── training_v2.py              # Clean-warmup trainer, KL consistency, gate BCE loss
│   │   ├── run_v2_ablation.py          # Component ablation (a)-(d) across 5 corpora
│   │   ├── run_v2_benchmark_and_stress.py # 12-model benchmark, 22-fold CV, field stress
│   │   ├── conformal_risk.py           # Val-only temp scaling, APS/RAPS, CRC-Trigger/CRC-Set, OOD
│   │   ├── edge_quantization.py        # MACs/FLOPs, INT8 quantization, Cortex-M4/M7 SRAM/Flash
│   │   ├── run_v2_conformal_and_edge.py # Stage 4 & Stage 5 runner
│   │   ├── plot_v2_figures.py          # 600 DPI PNG + vector PDF figure generator (fig1-fig8)
│   │   ├── build_v2_references.py      # Crossref/DataCite HTTP-200 bibliography verifier (107 DOIs)
│   │   ├── generate_v2_report.py       # Markdown research report compiler
│   │   └── prepare_ieee_submission.py  # IEEE Sensors Journal tables, ASCII BibTeX, figures
│   ├── app.py                          # Archived V1 4-tab Streamlit OHS telemetry cockpit
│   └── ...                             # Archived V1 benchmark, SHAP, and REBA modules
├── results_v2/                         # Verified V2 CSV tables, 600 DPI PNG figures, 107-DOI .bib
└── results/                            # Archived V1 benchmark tables, figures, and 92-DOI .bib
```

---

## Public Benchmark Datasets (External Download)

Raw dataset archives are excluded from version control (`.gitignore`). Place V1 corpora under `data/raw/` and V2 industrial corpora under `data/raw_v2/`:

| Dataset | Directory | Sampling / Channels / Classes | Persistent DOI / Source |
|---|---|---|---|
| **UCI HAR** | `data/raw/uci_har/` | 50 Hz, 9 ch (`body_acc`, `gyro`, `total_acc`), 6 classes | [10.24432/C54S4K](https://doi.org/10.24432/C54S4K) |
| **mHealth** | `data/raw/mhealth/` | 50 Hz, 23 ch (3-IMU + 2-lead ECG), 12 classes | [10.1186/1475-925X-14-S2-S6](https://doi.org/10.1186/1475-925X-14-S2-S6) |
| **PAMAP2 Protocol** | `data/raw/pamap2/Protocol/` | 100 Hz, 27 IMU + 1 causal HR, 12 classes | [10.1109/ISWC.2012.13](https://doi.org/10.1109/ISWC.2012.13) |
| **UCI HAPT** | `data/raw/uci_hapt/` | 50 Hz, 6 ch (incl. postural transitions), 12 classes | [10.1016/j.neucom.2015.07.085](https://doi.org/10.1016/j.neucom.2015.07.085) |
| **LARa** (Logistics) | `data/raw_v2/lara/` | 100 Hz, 27 ch (`MotionMiners`), 6 classes | [10.5281/zenodo.8189341](https://doi.org/10.5281/zenodo.8189341) |
| **Skoda Mini Checkpoint** | `data/raw_v2/skoda/` | 98 Hz, 60 ch (20 right-arm nodes), 10 classes | [10.1145/2345770.2345781](https://doi.org/10.1145/2345770.2345781) |
| **UCI OPPORTUNITY** | `data/raw_v2/opportunity/` | 30 Hz, 45 ch (5 body IMUs + null), 17 classes | [10.1016/j.patrec.2012.12.014](https://doi.org/10.1016/j.patrec.2012.12.014) |

---

## Installation

Tested on Python 3.13.7 (macOS arm64 / Linux CPU):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproducing V2 Experiments

Run the 7-stage V2 pipeline from data validation through bibliography verification and report generation:

```bash
bash scripts/reproduce_v2.sh
```

To regenerate only the IEEE Sensors Journal CSV tables, 7-bit ASCII `IEEEtran` BibTeX file, and figure copies locally (gitignored under `IEEE_Submission/`):

```bash
python3 -m src.v2.prepare_ieee_submission
```

To launch the archived V1 interactive Streamlit telemetry cockpit:

```bash
streamlit run src/app.py
```

---

## Citation

```bibtex
@article{ozer2026physguard,
  author  = {{\"O}zer, Muhammed Mira\c{c}},
  title   = {{PhysGuard-CfC}: Physics-Informed Reliability-Gated Continuous-Time Sensing and Conformal Risk Control for Fault-Resilient Wearable Ergonomics},
  journal = {IEEE Sensors Journal},
  year    = {2026},
  note    = {Submitted for publication; repository: https://github.com/muh-mirac-ozer/aeroergo-wearable-benchmark}
}
```
