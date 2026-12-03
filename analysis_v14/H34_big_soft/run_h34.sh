#!/usr/bin/env bash
# 실험 14-H34 실행 (design.md 10장). 저장소 루트에서: bash analysis_v14/H34_big_soft/run_h34.sh <단계>
#   selftest : 모든 후보 ZERO로 h34_p0.py·sim_h34.py(새 난수) → R2, sim_h34.py --oldseed --selftest → R3·R2, check34_cell.py --selftest
#   all      : h34_p0.py → (로그에 'P0 통과'일 때만) sim_h34.py(새 난수 본 실행) → sim_h34.py --oldseed(5.2) → check34_cell.py.
#              P0 거짓이면 sim을 건너뛰고(check34_cell.py는 돌림) 정상 종료
set -euo pipefail
STAGE="${1:-all}"
D=analysis_v14/H34_big_soft
L=$D/logs
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$L" out/v14/H34
trap 'echo "### run_h34 실패 (단계 $STAGE, 줄 $LINENO, $(date "+%F %T"))"' ERR
echo "### run_h34 $STAGE 시작 $(date '+%F %T')"
case "$STAGE" in
  selftest)
    $PY $D/h34_p0.py --selftest 2>&1 | tee $L/h34_p0_selftest.log
    grep -q '^### H34 P0 끝' $L/h34_p0_selftest.log
    $PY $D/sim_h34.py --selftest 2>&1 | tee $L/sim_h34_selftest.log
    grep -q '^### H34 시뮬레이션 끝' $L/sim_h34_selftest.log
    $PY $D/sim_h34.py --selftest --oldseed 2>&1 | tee $L/sim_h34_oldseed_selftest.log
    grep -q '^### H34 시뮬레이션 끝' $L/sim_h34_oldseed_selftest.log
    $PY $D/check34_cell.py --selftest 2>&1 | tee $L/check34_cell_selftest.log
    grep -q '^### H34 셀 점검 끝' $L/check34_cell_selftest.log
    ;;
  all)
    $PY $D/h34_p0.py 2>&1 | tee $L/h34_p0.log
    grep -q '^### H34 P0 끝' $L/h34_p0.log
    if grep -q '^P0 통과' $L/h34_p0.log; then
      $PY $D/sim_h34.py 2>&1 | tee $L/sim_h34.log
      grep -q '^### H34 시뮬레이션 끝' $L/sim_h34.log
      $PY $D/sim_h34.py --oldseed 2>&1 | tee $L/sim_h34_oldseed.log
      grep -q '^### H34 시뮬레이션 끝' $L/sim_h34_oldseed.log
    else
      echo "P0 거짓: sim_h34.py를 건너뜁니다 (design 6장)"
    fi
    $PY $D/check34_cell.py 2>&1 | tee $L/check34_cell.log
    grep -q '^### H34 셀 점검 끝' $L/check34_cell.log
    ;;
  *)
    echo "모르는 단계: $STAGE"; exit 2 ;;
esac
echo "### run_h34 $STAGE 끝 $(date '+%F %T')"
