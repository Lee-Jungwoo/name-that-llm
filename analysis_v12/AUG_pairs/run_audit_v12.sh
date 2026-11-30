#!/usr/bin/env bash
set -euo pipefail
mkdir -p analysis_v12/AUG_pairs/logs out/aug_pairs data/aug_pairs/filtered_v12
trap 'echo "== S5_V12_AUDIT_FAIL (line $LINENO, rc $?) ==" >&2' ERR
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -I -W ignore analysis_v12/AUG_pairs/audit_v12_public_and_filters.py
