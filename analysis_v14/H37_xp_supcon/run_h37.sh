#!/bin/bash
# 실험 14-H37 평가 실행 (expq cpu). 저장소 루트에서: bash analysis_v14/H37_xp_supcon/run_h37.sh <selftest|p0|main>
#   selftest: p0_eval --selftest (R6·R4·R5) -> sim_h37 --p0 --selftest -> h37_eval --selftest (R1'·R6') -> sim_h37 --selftest (R3'·R6')
#   p0      : p0_eval (P0-1 ~ P0-3 입력, R1 ~ R5) -> sim_h37 --p0 (G2 경로 근사)
#   main    : h37_gpu.py assemble (OOF 조립, fold 0 = P0 로짓) -> h37_eval (C1·C5·C6, R1'·R5') -> sim_h37 (C2·C3·C4, R3')
# 로그: analysis_v14/H37_xp_supcon/logs/<단계>.log. 끝 표시 "== RUN_H37 <모드> DONE ==".
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
L=analysis_v14/H37_xp_supcon/logs
H=analysis_v14/H37_xp_supcon
MODE=${1:?selftest|p0|main}
mkdir -p $L
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
case $MODE in
  selftest)
    $PY -I -W ignore $H/p0_eval.py --selftest > $L/p0_eval_selftest.log 2>&1; tail -3 $L/p0_eval_selftest.log
    $PY -I -W ignore $H/sim_h37.py --p0 --selftest > $L/sim_h37_p0_selftest.log 2>&1; tail -2 $L/sim_h37_p0_selftest.log
    $PY -I -W ignore $H/h37_eval.py --selftest > $L/h37_eval_selftest.log 2>&1; tail -2 $L/h37_eval_selftest.log
    $PY -I -W ignore $H/sim_h37.py --selftest > $L/sim_h37_selftest.log 2>&1; tail -2 $L/sim_h37_selftest.log ;;
  p0)
    $PY -I -W ignore $H/p0_eval.py > $L/p0_eval.log 2>&1; tail -3 $L/p0_eval.log
    $PY -I -W ignore $H/sim_h37.py --p0 > $L/sim_h37_p0.log 2>&1; tail -2 $L/sim_h37_p0.log ;;
  main)
    $PY -I $H/h37_gpu.py assemble out/v14/H37/p0 out/v14/H37/main out/v14/H37 > $L/assemble.log 2>&1; tail -2 $L/assemble.log
    $PY -I -W ignore $H/h37_eval.py > $L/h37_eval.log 2>&1; tail -2 $L/h37_eval.log
    $PY -I -W ignore $H/sim_h37.py > $L/sim_h37.log 2>&1; tail -2 $L/sim_h37.log ;;
  *) echo "모드는 selftest|p0|main"; exit 1 ;;
esac
echo "== RUN_H37 $MODE DONE =="
