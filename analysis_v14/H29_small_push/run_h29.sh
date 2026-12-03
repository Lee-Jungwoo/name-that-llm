#!/usr/bin/env bash
# 실험 14-H29 실행 (design.md 10장). 저장소 루트에서: bash analysis_v14/H29_small_push/run_h29.sh <단계>
#   selftest : 모든 후보 ZERO로 h29_p0.py·sim_h29.py(새 난수) → R2(모든 보정 군 Δ 0), sim_h29.py --oldseed --selftest → R3(BASE 302개)·R2
#   all      : h29_p0.py → (로그에 'P0 통과'일 때만) sim_h29.py(새 난수 본 실행) → sim_h29.py --oldseed(5.2 참고).
#              P0 거짓이면 sim을 건너뛰고 정상 종료
set -euo pipefail
STAGE="${1:-all}"
D=analysis_v14/H29_small_push
L=$D/logs
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$L" out/v14/H29
trap 'echo "### run_h29 실패 (단계 $STAGE, 줄 $LINENO, $(date "+%F %T"))"' ERR
echo "### run_h29 $STAGE 시작 $(date '+%F %T')"
case "$STAGE" in
  selftest)
    $PY $D/h29_p0.py --selftest 2>&1 | tee $L/h29_p0_selftest.log
    grep -q '^### H29 P0 끝' $L/h29_p0_selftest.log
    $PY $D/sim_h29.py --selftest 2>&1 | tee $L/sim_h29_selftest.log
    grep -q '^### H29 시뮬레이션 끝' $L/sim_h29_selftest.log
    $PY $D/sim_h29.py --selftest --oldseed 2>&1 | tee $L/sim_h29_oldseed_selftest.log
    grep -q '^### H29 시뮬레이션 끝' $L/sim_h29_oldseed_selftest.log
    ;;
  all)
    $PY $D/h29_p0.py 2>&1 | tee $L/h29_p0.log
    grep -q '^### H29 P0 끝' $L/h29_p0.log
    if grep -q '^P0 통과' $L/h29_p0.log; then
      $PY $D/sim_h29.py 2>&1 | tee $L/sim_h29.log
      grep -q '^### H29 시뮬레이션 끝' $L/sim_h29.log
      $PY $D/sim_h29.py --oldseed 2>&1 | tee $L/sim_h29_oldseed.log
      grep -q '^### H29 시뮬레이션 끝' $L/sim_h29_oldseed.log
    else
      echo "P0 거짓: sim_h29.py를 건너뜁니다 (design 6장)"
    fi
    ;;
  *)
    echo "모르는 단계: $STAGE"; exit 2 ;;
esac
echo "### run_h29 $STAGE 끝 $(date '+%F %T')"
