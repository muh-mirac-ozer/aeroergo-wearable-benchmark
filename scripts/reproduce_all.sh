#!/usr/bin/env bash
set -euo pipefail

# End-to-end deterministic reproduction pipeline (CPU-only, leakage-free)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

echo "[1/11] Verifying zero-leakage splits, pure windows, and SI telemetry schemas..."
python3 -m src.data.validate_pipeline

echo "[2/11] Running primary benchmark + weighting, scaler, and heart-rate ablations..."
python3 -m src.run_benchmark

echo "[3/11] Generating primary benchmark confusion matrices and Pareto figures..."
python3 -m src.plot_benchmark

echo "[4/11] Running cross-method SHAP attribution (TreeSHAP & GradientShap)..."
python3 -m src.xai.shap_analysis

echo "[5/11] Running unit-consistent mHealth biomechanics & ordinal REBA risk layer..."
python3 -m src.xai.ergonomics

echo "[6/11] Running causal magnetometer-pruning ablation..."
python3 -m src.run_xai_pruning_ablation

echo "[7/11] Running 5-fold mHealth GroupKFold & 3-seed stability tests..."
python3 -m src.run_robustness_cv

echo "[8/11] Running Phase 6A architectural ablations & lightweight SOTA baselines..."
python3 -m src.run_phase6a_sota_ablation

echo "[9/11] Running Phase 6B perturbation stress & Phase 6C calibration/selective deferral..."
python3 -m src.run_phase6b_stress_test
python3 -m src.run_phase6c_calibration

echo "[10/11] Running Phase 6D stream hysteresis/UCI HAPT & Phase 6E PAMAP2 4-fold CV..."
python3 -m src.run_phase6d_stream_and_external
python3 -m src.run_phase6e_pamap2_cv_and_sota

echo "[11/11] Generating graphical abstract, building submission package, and running audit..."
python3 -m src.generate_cover_figure
python3 -m src.build_submission_package
python3 -m src.verify_submission_package
