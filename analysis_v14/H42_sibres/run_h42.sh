#!/usr/bin/env bash
# 실험 14-H42 실행 (design.md 9장). 저장소 루트에서: bash analysis_v14/H42_sibres/run_h42.sh <단계>
#   selftest : h42_p0.py --selftest (R1·R1d·R2(SK)·R4·R4b·R5a·R5b·R5c·R6) → sim_h42.py --selftest (R2(G2 682표본)·R3)
#   all      : h42_p0.py → sim_h42.py → h42_verdict.py (8장 줄) → check_cell.py
#   both     : selftest 뒤 all
set -euo pipefail
STAGE="${1:-all}"
D=analysis_v14/H42_sibres
L=$D/logs
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$L" out/v14/H42
trap 'echo "### run_h42 실패 (단계 $STAGE, 줄 $LINENO, $(date "+%F %T"))"' ERR

run_selftest() {
  $PY $D/h42_p0.py --selftest 2>&1 | tee $L/h42_p0_selftest.log
  grep -q '^### H42 P0 끝' $L/h42_p0_selftest.log
  $PY $D/sim_h42.py --selftest 2>&1 | tee $L/sim_h42_selftest.log
  grep -q '^### H42 시뮬레이션 끝' $L/sim_h42_selftest.log
}

run_all() {
  $PY $D/h42_p0.py 2>&1 | tee $L/h42_p0.log
  grep -q '^### H42 P0 끝' $L/h42_p0.log
  $PY $D/sim_h42.py 2>&1 | tee $L/sim_h42.log
  grep -q '^### H42 시뮬레이션 끝' $L/sim_h42.log
  $PY $D/h42_verdict.py 2>&1 | tee $L/h42_verdict.log
  grep -q '^### H42 판정 입력 끝' $L/h42_verdict.log
  $PY $D/check_cell.py 2>&1 | tee $L/check_cell.log
  grep -q '^### H42 셀 점검 끝' $L/check_cell.log
}

echo "### run_h42 $STAGE 시작 $(date '+%F %T')"
case "$STAGE" in
  selftest) run_selftest ;;
  all) run_all ;;
  both) run_selftest; run_all ;;
  *) echo "모르는 단계: $STAGE"; exit 2 ;;
esac
echo "### run_h42 $STAGE 끝 $(date '+%F %T')"
