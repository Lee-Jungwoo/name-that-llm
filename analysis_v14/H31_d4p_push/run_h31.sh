#!/usr/bin/env bash
# 실험 14-H31 실행 (design.md 4·5·8장). 저장소 루트에서: bash analysis_v14/H31_d4p_push/run_h31.sh <단계>
#   selftest : h31_eval.py --selftest (R1·R2·R4) → sim_h31.py --selftest (새 난수 682표본: R3·R5) → sim_h31.py --selftest --oldseed (R3b·R5)
#   all      : h31_eval.py (4.2 SK·4.3 m18 OOF, R1·R2·R4·R6·R7) → sim_h31.py --oldseed (4.4, R3b) → sim_h31.py (4.1 새 표본, R3,
#              끝에 5장 P0-1 'P0 통과'/'P0 거짓'과 6장 C1·C2·C3·C7·결론 규칙 줄)
set -euo pipefail
STAGE="${1:-all}"
D=analysis_v14/H31_d4p_push
L=$D/logs
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$L" out/v14/H31
trap 'echo "### run_h31 실패 (단계 $STAGE, 줄 $LINENO, $(date "+%F %T"))"' ERR
echo "### run_h31 $STAGE 시작 $(date '+%F %T')"
case "$STAGE" in
  selftest)
    $PY $D/h31_eval.py --selftest 2>&1 | tee $L/h31_eval_selftest.log
    grep -q '^### H31 평가 끝' $L/h31_eval_selftest.log
    $PY $D/sim_h31.py --selftest 2>&1 | tee $L/sim_h31_selftest.log
    grep -q '^### H31 시뮬레이션 끝' $L/sim_h31_selftest.log
    $PY $D/sim_h31.py --selftest --oldseed 2>&1 | tee $L/sim_h31_oldseed_selftest.log
    grep -q '^### H31 시뮬레이션 끝' $L/sim_h31_oldseed_selftest.log
    ;;
  all)
    $PY $D/h31_eval.py 2>&1 | tee $L/h31_eval.log
    grep -q '^### H31 평가 끝' $L/h31_eval.log
    $PY $D/sim_h31.py --oldseed 2>&1 | tee $L/sim_h31_oldseed.log
    grep -q '^### H31 시뮬레이션 끝' $L/sim_h31_oldseed.log
    $PY $D/sim_h31.py 2>&1 | tee $L/sim_h31.log
    grep -q '^### H31 시뮬레이션 끝' $L/sim_h31.log
    grep -E '^P0 (통과|거짓)' $L/sim_h31.log
    ;;
  *)
    echo "모르는 단계: $STAGE"; exit 2 ;;
esac
echo "### run_h31 $STAGE 끝 $(date '+%F %T')"
