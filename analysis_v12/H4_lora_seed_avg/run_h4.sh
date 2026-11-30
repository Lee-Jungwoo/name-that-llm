#!/usr/bin/env bash
# 실험 12-H4 평가 (expq cpu 작업). 저장소 루트에서 실행합니다.
# 사용: bash analysis_v12/H4_lora_seed_avg/run_h4.sh            본 평가 -> logs/h4_eval.log, logs/sim_h4.log (expq 로그: logs/run_h4.log)
#       bash analysis_v12/H4_lora_seed_avg/run_h4.sh selftest   s43 = s44 = v9 가짜 입력 (R1·R2·R3) -> logs/h4_eval_selftest.log,
#                                                               logs/sim_h4_selftest.log (expq 로그: logs/h4_selftest.log)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v12/H4_lora_seed_avg
MODE=${1:-run}
if [ "$MODE" = selftest ]; then FLAG=--selftest; EL=$D/logs/h4_eval_selftest.log; SL=$D/logs/sim_h4_selftest.log
else FLAG=; EL=$D/logs/h4_eval.log; SL=$D/logs/sim_h4.log; fi
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in $EL $SL; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H4 run 실패"; fi' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$D/logs" out/v12/H4
echo "### $(date '+%F %T') H4 run 시작 ($MODE, $(git rev-parse --short HEAD))"

echo "### $(date '+%F %T') h4_eval.py $FLAG 시작 -> $EL"
.venv/bin/python -I -W ignore "$D/h4_eval.py" $FLAG > "$EL" 2>&1
grep -q '^### H4 평가 끝' "$EL"
echo "### $(date '+%F %T') h4_eval.py 끝: $(grep '^### H4 평가 끝' "$EL")"

echo "### $(date '+%F %T') sim_h4.py $FLAG 시작 -> $SL"
.venv/bin/python -I -W ignore "$D/sim_h4.py" $FLAG > "$SL" 2>&1
grep -q '^### H4 시뮬레이션 끝' "$SL"
echo "### $(date '+%F %T') sim_h4.py 끝: $(grep '^### H4 시뮬레이션 끝' "$SL")"

echo "--- 재현 점검 ($EL)"
grep -E '^  R[12]' "$EL"
echo "--- 재현 점검 ($SL)"
grep -E '^  \(scen, seed\)|^  selftest' "$SL"
echo "--- 판정 입력 ($EL)"
sed -n '/^== 판정 입력/,/^### H4 평가 끝/p' "$EL"
echo "--- 판정 입력 ($SL)"
sed -n '/^== 판정 입력/,/^### H4 시뮬레이션 끝/p' "$SL"
if grep -q 'Traceback (most recent call last)' "$EL" "$SL"; then
  echo "Traceback 있음"; exit 1
fi
echo "### H4 run 끝 ($MODE)"
