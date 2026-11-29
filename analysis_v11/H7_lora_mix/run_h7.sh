#!/usr/bin/env bash
# 실험 11-H7 평가 (expq cpu 작업). 저장소 루트에서 실행합니다.
# 로그: analysis_v11/H7_lora_mix/logs/h7_eval.log (expq가 표준 출력·오류를 여기에 덧붙입니다)
set -euo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") H7 평가 실패 (종료 코드 $rc)"; echo "### H7 평가 실패"; fi' EXIT
echo "### $(date '+%F %T') H7 평가 시작 ($(git rev-parse --short HEAD))"
mkdir -p out/v11/H7
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -I -W ignore analysis_v11/H7_lora_mix/h7_eval.py "$@"
echo "### $(date '+%F %T') H7 run_h7.sh 정상 종료"
