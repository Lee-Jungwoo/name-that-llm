#!/usr/bin/env bash
# 실험 14-H25 P0 CPU 작업 (expq cpu). 저장소 루트에서 실행합니다. 결과는 out/v14/H25/ (git 제외), 로그는 analysis_v14/H25_8b_swap/logs/.
# (analysis_v14/H12_lora_s1b_clean/run_h12.sh를 줄여 옮김: 노트북·smoke·data 단계 없음)
#
#   bash analysis_v14/H25_8b_swap/run_h25.sh selftest   R8 = R4 = V11 사본: 평가 R1·R2·R4·R5·R7 + R6, 시뮬레이션 R3 + R6   끝 "### H25 eval 끝"
#   bash analysis_v14/H25_8b_swap/run_h25.sh            본 평가: h25_eval + sim_h25 (V11·R8·R4, 참고 S43·S44)          끝 "### H25 eval 끝"
# 실패하면 "### H25 eval 실패"를 찍습니다.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=analysis_v14/H25_8b_swap
L=$H/logs
PY=".venv/bin/python -I -W ignore"
MODE=${1:-run}
mkdir -p "$L" out/v14/H25
stamp() { echo "### $(date '+%F %T') $*"; }
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H25 eval 실패 (종료 코드 $rc, $(date "+%F %T"))"; fi' EXIT
stamp "H25 $MODE 시작 (commit $(git rev-parse --short HEAD))"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ $MODE == selftest ]]; then
  EF=--selftest; EL=$L/h25_eval_selftest.log; SL=$L/sim_h25_selftest.log
elif [[ $MODE == run ]]; then
  EF=; EL=$L/h25_eval.log; SL=$L/sim_h25.log
else
  echo "모르는 모드: $MODE"; exit 1
fi
stamp "h25_eval.py $EF -> $EL"
$PY $H/h25_eval.py $EF > $EL 2>&1 || { tail -n 30 $EL; exit 1; }
grep -q '^### H25 평가 끝' $EL
stamp "sim_h25.py $EF -> $SL"
$PY $H/sim_h25.py $EF > $SL 2>&1 || { tail -n 30 $SL; exit 1; }
grep -q '^### H25 시뮬레이션 끝' $SL
echo "--- 재현 점검"
grep -E "^  R[1-7]|재현 점검|R6 selftest" $EL $SL || true
if grep -q 'Traceback (most recent call last)' $EL $SL; then echo "Traceback 있음"; exit 1; fi
echo "--- P0 판정 입력 (sim_h25.log 합본)"
sed -n '/^== P0 판정 입력/,/^### H25 시뮬레이션 끝/p' $SL
echo "### H25 eval 끝 ($MODE, $(date '+%F %T'))"
