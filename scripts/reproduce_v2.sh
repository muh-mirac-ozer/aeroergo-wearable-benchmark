#!/usr/bin/env bash
set -euo pipefail

# End-to-end deterministic reproduction pipeline for AeroErgo V2 (PhysGuard-CfC)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

echo "[1/7] Validating zero-leakage splits, pure windows, and SI norms across 7 corpora..."
python3 -m src.v2.validate_v2_pipeline

echo "[2/7] Running PhysGuard-CfC component ablation across 5 corpora..."
python3 -m src.v2.run_v2_ablation

echo "[3/7] Running 12-model benchmark, 22-fold GroupKFold CV, statistical tests, and stress suites..."
python3 -m src.v2.run_v2_benchmark_and_stress

echo "[4/7] Running val-only calibration, split-conformal prediction, CRC, OOD, and INT8 MCU profiling..."
python3 -m src.v2.run_v2_conformal_and_edge

echo "[5/7] Generating publication figures (600 DPI PNG + vector PDF)..."
python3 -m src.v2.plot_v2_figures

echo "[6/7] Verifying 107-entry Crossref/DataCite bibliography..."
python3 -m src.v2.build_v2_references

echo "[7/7] Compiling V2 research report..."
python3 -m src.v2.generate_v2_report
