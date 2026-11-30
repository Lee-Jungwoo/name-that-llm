#!/usr/bin/env bash
set -euo pipefail
mkdir -p analysis_v12/AUG_pairs/logs out/aug_pairs
trap 'echo "== S5_V12_NIM_FINAL_FAIL (line $LINENO, rc $?) ==" >&2' ERR
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -I -W ignore analysis_v12/AUG_pairs/eval_nim_final.py
