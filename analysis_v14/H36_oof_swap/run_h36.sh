#!/usr/bin/env bash
# 실험 14-H36 CPU 작업 (expq cpu). 저장소 루트에서 실행합니다. 결과는 out/v14/H36/ (git 제외), 로그는 analysis_v14/H36_oof_swap/logs/.
# (analysis_v14/H25_8b_swap/run_h25.sh 틀)
#
#   bash analysis_v14/H36_oof_swap/run_h36.sh cands      후보 점검 (design 2장): h36_cands.py -> logs/h36_cands.log, out/v14/H36/cands.json
#   bash analysis_v14/H36_oof_swap/run_h36.sh selftest   R6 (후보 = v11 사본) + R7·R8 (plant): h36_eval.py --selftest, --plant
#   bash analysis_v14/H36_oof_swap/run_h36.sh run        본 평가: h36_eval.py (집합 R, 판정은 M), R1 ~ R5, R8, G2 경로
# 끝 표시 "### H36 평가 끝 (run_h36.sh <모드> ...)", 실패하면 "### H36 평가 실패"를 찍습니다.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=analysis_v14/H36_oof_swap
L=$H/logs
PY=".venv/bin/python -I -W ignore"
MODE=${1:-run}
mkdir -p "$L" out/v14/H36
stamp() { echo "### $(date '+%F %T') $*"; }
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H36 평가 실패 (run_h36.sh $MODE, 종료 코드 $rc, $(date "+%F %T"))"; fi' EXIT
stamp "H36 $MODE 시작 (commit $(git rev-parse --short HEAD))"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

run_eval() {  # $1 = 옵션, $2 = 로그
  stamp "h36_eval.py $1 -> $2"
  $PY $H/h36_eval.py $1 > "$2" 2>&1 || { tail -n 30 "$2"; exit 1; }
  grep -q '^### H36 평가 끝' "$2"
  if grep -q 'Traceback (most recent call last)' "$2"; then echo "Traceback 있음: $2"; exit 1; fi
}

if [[ $MODE == cands ]]; then
  stamp "h36_cands.py -> $L/h36_cands.log"
  $PY $H/h36_cands.py > $L/h36_cands.log 2>&1 || { tail -n 30 $L/h36_cands.log; exit 1; }
  grep -q '^### H36 후보 점검 끝' $L/h36_cands.log
  sed -n '/^== 3. 집합/,$p' $L/h36_cands.log
elif [[ $MODE == selftest ]]; then
  run_eval --selftest $L/h36_eval_selftest.log
  run_eval --plant $L/h36_eval_plant.log
  echo "--- 재현 점검"
  grep -E "R6 selftest|^  재현 점검|R7 plant|R8 ->|R3:" $L/h36_eval_selftest.log $L/h36_eval_plant.log || true
elif [[ $MODE == run ]]; then
  run_eval "" $L/h36_eval.log
  echo "--- 재현 점검"
  grep -E "^  R[1-8]|R8 ->|R3:|^  재현 점검" $L/h36_eval.log || true
  echo "--- P0 판정 입력"
  sed -n '/^== P0 판정 입력/,/^### H36 평가 끝/p' $L/h36_eval.log
else
  echo "모르는 모드: $MODE"; exit 1
fi
echo "### H36 평가 끝 (run_h36.sh $MODE, $(date '+%F %T'))"
