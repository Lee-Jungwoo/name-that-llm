#!/usr/bin/env bash
# 실험 11-H6 시뮬레이션 (expq cpu 작업). 저장소 루트에서 실행합니다.
# 로그: analysis_v11/H6_gamma_nc/logs/sim_h6.log (expq가 표준 출력·오류를 여기에 덧붙입니다)
set -euo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") H6 시뮬레이션 실패 (종료 코드 $rc)"; echo "### H6 시뮬레이션 실패"; fi' EXIT
echo "### $(date '+%F %T') H6 시뮬레이션 시작 ($(git rev-parse --short HEAD))"
mkdir -p out/v11/H6
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -I -W ignore analysis_v11/H6_gamma_nc/sim_h6.py "$@"
echo "### $(date '+%F %T') H6 run_h6.sh 정상 종료"
