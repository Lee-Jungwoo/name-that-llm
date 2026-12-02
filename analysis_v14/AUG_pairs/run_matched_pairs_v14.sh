#!/usr/bin/env bash
set -euo pipefail
mkdir -p analysis_v14/AUG_pairs/logs data/aug_pairs/matched_v14 out/aug_pairs
echo "=== $(date '+%F %T %Z') S5 v14 matched pairs build 시작 ==="
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -u analysis_v14/AUG_pairs/build_matched_pairs_v14.py
echo "=== $(date '+%F %T %Z') S5 v14 matched pairs build 종료 ==="
