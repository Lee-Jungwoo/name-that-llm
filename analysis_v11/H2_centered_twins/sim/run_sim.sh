#!/bin/bash
# design.md 8장: test 구조 시뮬레이션 (expq cpu, 가벼움). run_refit.sh가 먼저 끝나야 합니다.
set -e
cd "$(dirname "$0")/../../.."
.venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/sim/sim_h2.py > analysis_v11/H2_centered_twins/sim/logs/sim_h2.log 2>&1
echo "H2_SIM_OK"
