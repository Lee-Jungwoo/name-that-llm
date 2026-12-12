#!/bin/bash
# v21-H36 P0 (design 71d9db5). expq cpu.
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=/tmp/claude-1001/s/989736026665/scratchpad/pylib
export OMP_NUM_THREADS=1
nice -n 10 .venv/bin/python -u analysis_v21/H36_glmint4/p0_int4.py
echo "H36 P0 RUN 끝"
