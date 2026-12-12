#!/bin/bash
# v21-H42 P0 (design 3172fb3). expq cpu.
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=/tmp/claude-1001/s/989736026665/scratchpad/pylib
export OMP_NUM_THREADS=1
nice -n 10 .venv/bin/python -u analysis_v21/H42_v1rank/p0_h42.py
echo "H42 P0 RUN 끝"
