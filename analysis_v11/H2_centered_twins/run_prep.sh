#!/usr/bin/env bash
# 실험 11-H2 가벼운 작업 묶음 (CPU): 준비(canon) -> 평가 재현 점검 -> fit 코드 점검(smoke). 저장소 루트에서 실행.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v11/H2_centered_twins
mkdir -p $D/logs out/v11/H2
.venv/bin/python -I -W ignore $D/canon.py > $D/logs/canon.log 2>&1
.venv/bin/python -I -W ignore $D/centered_eval.py --check > $D/logs/eval_check.log 2>&1
.venv/bin/python -I -W ignore $D/centered_fit.py --smoke > $D/logs/fit_smoke.log 2>&1
echo "H2_PREP_DONE"
