#!/usr/bin/env bash
# 실험 14-H24 실행 (design.md 10장). 저장소 루트에서: bash analysis_v14/H24_group_push/run_h24.sh <단계>
#   selftest : A = 0(모든 fold)으로 h24_p0.py·sim_h24.py → R2(모든 보정 군 Δ 0)·R3 확인
#   all      : h24_fit.py → h24_p0.py → (로그에 'P0 통과'일 때만) sim_h24.py. P0 거짓이면 sim을 건너뛰고 정상 종료
set -euo pipefail
STAGE="${1:-all}"
D=analysis_v14/H24_group_push
L=$D/logs
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$L" out/v14/H24
trap 'echo "### run_h24 실패 (단계 $STAGE, 줄 $LINENO, $(date "+%F %T"))"' ERR
echo "### run_h24 $STAGE 시작 $(date '+%F %T')"
case "$STAGE" in
  selftest)
    $PY $D/h24_p0.py --selftest 2>&1 | tee $L/h24_p0_selftest.log
    $PY $D/sim_h24.py --selftest 2>&1 | tee $L/sim_h24_selftest.log
    grep -q '^### H24 P0 끝' $L/h24_p0_selftest.log
    grep -q '^### H24 시뮬레이션 끝' $L/sim_h24_selftest.log
    ;;
  all)
    $PY $D/h24_fit.py 2>&1 | tee $L/h24_fit.log
    grep -q '^### H24 학습 끝' $L/h24_fit.log
    $PY $D/h24_p0.py 2>&1 | tee $L/h24_p0.log
    grep -q '^### H24 P0 끝' $L/h24_p0.log
    if grep -q '^P0 통과' $L/h24_p0.log; then
      $PY $D/sim_h24.py 2>&1 | tee $L/sim_h24.log
      grep -q '^### H24 시뮬레이션 끝' $L/sim_h24.log
    else
      echo "P0 거짓: sim_h24.py를 건너뜁니다 (design 6장)"
    fi
    ;;
  *)
    echo "모르는 단계: $STAGE"; exit 2 ;;
esac
echo "### run_h24 $STAGE 끝 $(date '+%F %T')"
