#!/usr/bin/env bash
# 실험 11-H12 평가 (expq cpu 작업, 1코어). 저장소 루트에서 실행합니다.
# 로그: analysis_v11/H12_dual_deb/logs/h12_eval.log (expq가 표준 출력·오류를 여기에 덧붙입니다)
set -euo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") H12 평가 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H12 평가 시작 ($(git rev-parse --short HEAD))"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -I -W ignore analysis_v11/H12_dual_deb/h12_eval.py
echo "### $(date '+%F %T') H12 run_h12.sh 정상 종료"
