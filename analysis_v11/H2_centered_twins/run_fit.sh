#!/usr/bin/env bash
# 실험 11-H2 무거운 작업 (CPU, 4코어): cent 모델 5-fold fit -> 평가. run_prep.sh가 먼저 끝나야 함. 저장소 루트에서 실행.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v11/H2_centered_twins
.venv/bin/python -I -W ignore $D/centered_fit.py > $D/logs/centered_fit.log 2>&1
.venv/bin/python -I -W ignore $D/centered_eval.py > $D/logs/centered_eval.log 2>&1
echo "H2_FIT_DONE"
