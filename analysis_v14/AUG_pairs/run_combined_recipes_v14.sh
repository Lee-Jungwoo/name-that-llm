#!/usr/bin/env bash
set -euo pipefail
mkdir -p analysis_v14/AUG_pairs/logs data/aug_pairs/matched_v14 out/aug_pairs
echo "=== $(date '+%F %T %Z') S5 v14 combined recipes eval 시작 ==="
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -u analysis_v14/AUG_pairs/eval_v14_combined_recipes.py
echo "=== $(date '+%F %T %Z') S5 v14 combined recipes eval 종료 ==="
