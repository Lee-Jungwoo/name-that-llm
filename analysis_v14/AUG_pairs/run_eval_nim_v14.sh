#!/usr/bin/env bash
set -euo pipefail
mkdir -p analysis_v14/AUG_pairs/logs out/aug_pairs
echo "=== $(date '+%F %T %Z') S5 v14 NIM 통합 평가 시작 ==="
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -u analysis_v14/AUG_pairs/eval_nim_v14.py
echo "=== $(date '+%F %T %Z') S5 v14 NIM 통합 평가 종료 ==="
