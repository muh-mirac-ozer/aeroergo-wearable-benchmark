# Subject-Disjoint Evaluation, Perturbation Characterization, and Calibrated Risk Mapping for Wearable Inertial and Physiological Activity Measurement

Zero-leakage benchmarking, single-thread edge latency profiling, industrial signal-perturbation characterization, cross-method Shapley attribution, validation-only probability calibration, and ordinal ergonomic risk mapping (REBA) across four publicly archived wearable sensor corpora (**UCI HAR**, **mHealth**, **PAMAP2 Protocol**, and **UCI HAPT**).

---

## Research Highlights

1. **Leakage-Free Four-Corpus Protocol:** Enforces zero subject intersection across train/validation/test partitions, train-only normalization, causal heart-rate imputation, physical SI range auditing, and 100% pure-activity windowing.
2. **Pinned Single-Thread (`B = 1`) Edge Profiling:** Compares 12 classical, recurrent, convolutional-attention, and closed-form continuous-time (`HybridCNNCfC`) architectures from `106 KB` to `76.4 MB` (`0.02–5.17 ms` median single-window latency).
3. **Industrial Field Perturbation Stress Testing:** Quantifies systematic ranking inversions under unseen Gaussian noise (`sigma = 1.0`), bounds 50% BLE packet-dropout Macro-F1 losses below `0.04` with receiver-side zero-order hold (`ZOH`), and reproduces magnetometer interference collapses.
4. **Cross-Method XAI & Causal Magnetometer Pruning:** Demonstrates rank concordance (`rho = 0.64–0.88`) between `TreeSHAP` and `GradientShap` and raises PAMAP2 worst-class recall from `0.2749` to `0.6212` by stripping 9 magnetometer axes.
5. **Calibrated Selective REBA Risk Control:** Validation-only temperature scaling lowers ECE across `9/9` model–dataset pairs, `20%` selective deferral cuts High-Risk REBA false-negative rates by `58.6%–96.7%`, and causal hysteresis (`k = 5`) reduces continuous-stream null false alarms.

---

## Repository Structure

```text
.
├── .streamlit/config.toml            # Minimal theme configuration for the OHS cockpit
├── CITATION.cff                      # Software & manuscript citation metadata
├── LICENSE                           # MIT License (2026)
├── README.md
├── requirements.txt                  # Exact verified Python 3.13 dependency versions
├── scripts/
│   └── reproduce_all.sh              # End-to-end deterministic reproduction sequence
├── src/
│   ├── config.py                     # Dataset schemas, splits, runtime thread pinning
│   ├── data/                         # Pure-block loaders, weights, zero-leakage validator
│   ├── features/tabular.py           # Vectorized 14-descriptor causal feature extractor Phi(X)
│   ├── models/                       # Classical ML, LSTM/BiLSTM, CNN1D/DeepConvLSTM/TinyHAR, HybridCNNCfC
│   ├── training/                     # Single-source weighted trainers, ECE/metrics, B=1 latency
│   ├── xai/                          # TreeSHAP/GradientShap & unit-consistent REBA risk layer
│   ├── run_benchmark.py              # Primary 76-run benchmark + weighting/scaler/HR ablations
│   ├── run_robustness_cv.py          # 5-fold mHealth GroupKFold & 3-seed stability tests
│   ├── run_xai_pruning_ablation.py   # Causal magnetometer-pruning ablation
│   ├── run_phase6a_sota_ablation.py  # Phase 6A architectural ablations & TinyHAR/DeepConvLSTM
│   ├── run_phase6b_stress_test.py    # Phase 6B Gaussian, BLE dropout (ZOH/zero), Mag bias, dt jitter
│   ├── run_phase6c_calibration.py    # Phase 6C val-only temperature scaling & selective REBA risk
│   ├── run_phase6d_stream_and_external.py # Phase 6D continuous stream hysteresis & external UCI HAPT
│   ├── run_phase6e_pamap2_cv_and_sota.py  # Phase 6E 4-fold PAMAP2 GroupKFold & DOI-verified SOTA table
│   ├── build_verified_references.py  # Live Crossref & DataCite HTTP-200 bibliography builder (92 DOIs)
│   ├── generate_cover_figure.py      # 600 DPI graphical abstract & cockpit diagram
│   ├── build_submission_package.py   # IOP MST submission & double-anonymous packaging
│   ├── verify_submission_package.py  # Automated PII, citation, and artifact integrity audit
│   ├── cockpit_engine.py             # Real-time causal inference & shift REBA ledger engine
│   └── app.py                        # 4-tab Streamlit OHS telemetry & XAI cockpit
└── results/                          # Verified benchmark CSV tables, 300 DPI figures, and .bib references
```

---

## Public Benchmark Datasets (External Download)

Raw dataset archives are excluded from version control (`.gitignore`) and must be placed under `data/raw/`:

| Dataset | Directory (`data/raw/...`) | Sampling / Channels | Primary Citation / Persistent DOI |
|---|---|---|---|
| **UCI HAR** | `data/raw/uci_har/` | 50 Hz, 9 raw IMU (+561 tabular) | [10.24432/C54S4K](https://doi.org/10.24432/C54S4K) |
| **mHealth** | `data/raw/mhealth/` | 50 Hz, 23 ch (3-IMU + 2-lead ECG) | [10.1186/1475-925X-14-S2-S6](https://doi.org/10.1186/1475-925X-14-S2-S6) |
| **PAMAP2 Protocol** | `data/raw/pamap2/Protocol/` | 100 Hz, 27 IMU (+1 causal HR) | [10.1109/ISWC.2012.13](https://doi.org/10.1109/ISWC.2012.13) |
| **UCI HAPT** (External) | `data/raw/uci_hapt/` | 50 Hz, 6 raw IMU (12 classes incl. transitions) | [10.1016/j.neucom.2015.07.085](https://doi.org/10.1016/j.neucom.2015.07.085) |

---

## Installation & Setup

Tested on Python 3.13.7 (macOS arm64 / Linux CPU):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproducing Experiments

Run the complete leakage-checked pipeline from data ingestion through Phase 6E and bibliography verification:

```bash
bash scripts/reproduce_all.sh
```

Or run individual verification and submission checks directly:

```bash
python3 -m src.data.validate_pipeline
python3 -m src.verify_submission_package
```

---

## Launching the Live OHS Telemetry Cockpit

The interactive 4-tab Streamlit cockpit (`src/app.py`) supports held-out subject replay, custom `.csv` / `.log` streams, live signal-perturbation stress testing, shift REBA exposure ledgers, and frozen SHAP/Pareto audits:

```bash
streamlit run src/app.py
```

---

## Citation

If you use this codebase, evaluation protocol, or verified benchmark tables, please cite:

```bibtex
@article{ozer2026aeroergo,
  author  = {{\"O}zer, Muhammed Mira\c{c}},
  title   = {Subject-Disjoint Evaluation, Perturbation Characterization, and Calibrated Risk Mapping for Wearable Inertial and Physiological Activity Measurement},
  journal = {Measurement Science and Technology},
  year    = {2026},
  note    = {Submitted for publication; repository: https://github.com/muh-mirac-ozer/aeroergo-wearable-benchmark}
}
```
