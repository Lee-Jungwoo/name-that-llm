#!/usr/bin/env bash
# 실험 14-H40 실행 (design.md 8장). 저장소 루트에서: bash analysis_v14/H40_typo/run_h40.sh <단계>
#   selftest : h40_p0.py --selftest (R1·R2(SK)·R4·R5·R6·R7) → sim_h40.py --selftest (R2(G2 682표본)·R3)
#   all      : h40_p0.py → sim_h40.py → h40_verdict.py (7장 줄) → check_cell.py
#   both     : selftest 뒤 all
set -euo pipefail
STAGE="${1:-all}"
D=analysis_v14/H40_typo
L=$D/logs
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$L" out/v14/H40
trap 'echo "### run_h40 실패 (단계 $STAGE, 줄 $LINENO, $(date "+%F %T"))"' ERR

run_selftest() {
  $PY $D/h40_p0.py --selftest 2>&1 | tee $L/h40_p0_selftest.log
  grep -q '^### H40 P0 끝' $L/h40_p0_selftest.log
  $PY $D/sim_h40.py --selftest 2>&1 | tee $L/sim_h40_selftest.log
  grep -q '^### H40 시뮬레이션 끝' $L/sim_h40_selftest.log
}

run_all() {
  $PY $D/h40_p0.py 2>&1 | tee $L/h40_p0.log
  grep -q '^### H40 P0 끝' $L/h40_p0.log
  $PY $D/sim_h40.py 2>&1 | tee $L/sim_h40.log
  grep -q '^### H40 시뮬레이션 끝' $L/sim_h40.log
  $PY $D/h40_verdict.py 2>&1 | tee $L/h40_verdict.log
  grep -q '^### H40 판정 입력 끝' $L/h40_verdict.log
  $PY $D/check_cell.py 2>&1 | tee $L/check_cell.log
  grep -q '^### H40 셀 점검 끝' $L/check_cell.log
}

echo "### run_h40 $STAGE 시작 $(date '+%F %T')"
case "$STAGE" in
  selftest) run_selftest ;;
  all) run_all ;;
  both) run_selftest; run_all ;;
  *) echo "모르는 단계: $STAGE"; exit 2 ;;
esac
echo "### run_h40 $STAGE 끝 $(date '+%F %T')"
