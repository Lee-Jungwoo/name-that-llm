#!/usr/bin/env bash
set -euo pipefail
mkdir -p analysis_v14/AUG_pairs/logs data/aug_pairs/filtered_v14 out/aug_pairs
echo "=== $(date '+%F %T %Z') S5 v14 ystsuji audit 시작 ==="
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -u analysis_v14/AUG_pairs/audit_v14_ystsuji.py
echo "=== $(date '+%F %T %Z') S5 v14 ystsuji audit 종료 ==="
