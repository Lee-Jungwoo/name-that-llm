#!/usr/bin/env bash
# 실험 11-H5 평가 실행 (expq cpu 작업). 로그는 expq가 analysis_v11/H5_branch_balance/logs/h5_eval.log로 받습니다.
set -euo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H5 평가 실패 (종료 코드 $rc, $(date "+%F %T"))"; fi' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 H5_JOBS=2
echo "### $(date "+%F %T") H5 평가 시작 (git $(git rev-parse --short HEAD), 호스트 $(hostname))"
.venv/bin/python -I -W ignore analysis_v11/H5_branch_balance/h5_eval.py
echo "### $(date "+%F %T") H5 평가 스크립트 종료"
