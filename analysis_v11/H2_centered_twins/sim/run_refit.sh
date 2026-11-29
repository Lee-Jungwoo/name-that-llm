#!/bin/bash
# design.md 8.1: cent 모델 재fit + fold별 가중치 저장 (expq cpu, 무거움)
set -e
cd "$(dirname "$0")/../../.."
.venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/sim/fit_coef.py > analysis_v11/H2_centered_twins/sim/logs/fit_coef.log 2>&1
echo "H2_SIM_REFIT_OK"
