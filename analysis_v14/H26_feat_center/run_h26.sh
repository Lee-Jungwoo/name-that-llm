#!/usr/bin/env bash
# 실험 14-H26 P0 실행 (design.md 5·8장). 사용: bash analysis_v14/H26_feat_center/run_h26.sh <selftest|p0|all>
# 저장소 루트에서 돕니다. CPU 2코어(joblib 2 프로세스, BLAS 1스레드), 산출물 out/v14/H26/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -I -W ignore"
stage="${1:-all}"
echo "== H26 START ${stage} $(date '+%F %T') =="
git log -1 --format='commit %h %s' -- analysis_v14/H26_feat_center/ || true
if [[ "$stage" == "selftest" || "$stage" == "all" ]]; then
  $PY analysis_v14/H26_feat_center/h26_p0.py --selftest --jobs 2
  echo "== H26 DONE selftest =="
fi
if [[ "$stage" == "p0" || "$stage" == "all" ]]; then
  $PY analysis_v14/H26_feat_center/h26_p0.py --jobs 2
  echo "== H26 DONE p0 =="
fi
