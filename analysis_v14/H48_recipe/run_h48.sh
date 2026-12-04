#!/usr/bin/env bash
# 실험 14-H48 CPU 작업 (expq cpu). 저장소 루트에서 실행합니다. 결과는 out/v14/H48/ (git 제외), 로그는 analysis_v14/H48_recipe/logs/.
#
#   bash analysis_v14/H48_recipe/run_h48.sh selftest   p0_eval·h48_eval·sim_h48 selftest (가짜 입력 = V11 사본 -> 모든 Δ 0)  끝 "### H48 eval 끝"
#   bash analysis_v14/H48_recipe/run_h48.sh p0         P0 평가: p0_eval.py + sim_h48.py --p0 (fold 0 행만 바꾼 G2 경로, 보고만)  끝 "### H48 eval 끝"
#   bash analysis_v14/H48_recipe/run_h48.sh p1         P1 평가: h48_eval.py + sim_h48.py (C1 ~ C5)                              끝 "### H48 eval 끝"
# 실패하면 "### H48 eval 실패"를 찍습니다.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=analysis_v14/H48_recipe
L=$H/logs
PY=".venv/bin/python -I -W ignore"
MODE=${1:-p1}
mkdir -p "$L" out/v14/H48
stamp() { echo "### $(date '+%F %T') $*"; }
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H48 eval 실패 (종료 코드 $rc, $(date "+%F %T"))"; fi' EXIT
stamp "H48 $MODE 시작 (commit $(git rev-parse --short HEAD))"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

run() { # <스크립트> <인자> <로그> <끝 표시>
  stamp "$1 $2 -> $3"
  $PY $H/$1 $2 > $3 2>&1 || { tail -n 30 $3; exit 1; }
  grep -q "$4" $3 || { echo "끝 표시 없음: $4 ($3)"; exit 1; }
  if grep -q 'Traceback (most recent call last)' $3; then echo "Traceback 있음: $3"; exit 1; fi
}

case $MODE in
  selftest)
    run p0_eval.py --selftest $L/p0_eval_selftest.log "### H48 P0 평가 끝"
    grep -E "R5|R6|selftest (통과|실패)" $L/p0_eval_selftest.log
    run h48_eval.py --selftest $L/h48_eval_selftest.log "### H48 평가 끝"
    grep -E "R1|R2|R4|R5" $L/h48_eval_selftest.log
    run sim_h48.py --selftest $L/sim_h48_selftest.log "### H48 시뮬레이션 끝"
    grep -E "R3|selftest:" $L/sim_h48_selftest.log ;;
  p0)
    run p0_eval.py "" $L/p0_eval.log "### H48 P0 평가 끝"
    sed -n '/^== P0 판정 입력/,/P0 (P0-a/p' $L/p0_eval.log
    run sim_h48.py --p0 $L/sim_h48_p0.log "### H48 시뮬레이션 끝"
    sed -n '/^== 판정 입력/,$p' $L/sim_h48_p0.log ;;
  p1)
    run h48_eval.py "" $L/h48_eval.log "### H48 평가 끝"
    sed -n '/^== 판정 입력/,$p' $L/h48_eval.log
    run sim_h48.py "" $L/sim_h48.log "### H48 시뮬레이션 끝"
    sed -n '/^== 판정 입력/,$p' $L/sim_h48.log ;;
  *) echo "모드: selftest | p0 | p1"; exit 2 ;;
esac
echo "### H48 eval 끝 ($MODE, $(date '+%F %T'))"
