#!/usr/bin/env bash
# 실험 12-H7 (expq cpu 작업). 저장소 루트에서 실행합니다.
# expq 판정용 로그: analysis_v12/H7_trio_stylo/logs/run_h7.log (expq가 표준 출력·오류를 여기에 덧붙입니다)
# 스크립트 로그: logs/h7_eval.log, logs/sim_h7.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v12/H7_trio_stylo
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in $D/logs/h7_eval.log $D/logs/sim_h7.log; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H7 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v12/H7
echo "### $(date '+%F %T') H7 run 시작 ($(git rev-parse --short HEAD))"

echo "### $(date '+%F %T') h7_eval.py 시작 -> $D/logs/h7_eval.log"
.venv/bin/python -I -W ignore "$D/h7_eval.py" > "$D/logs/h7_eval.log" 2>&1
grep -q '^### H7 평가 끝' "$D/logs/h7_eval.log"
echo "### $(date '+%F %T') h7_eval.py 끝: $(grep '^### H7 평가 끝' "$D/logs/h7_eval.log")"

echo "### $(date '+%F %T') sim_h7.py 시작 -> $D/logs/sim_h7.log"
.venv/bin/python -I -W ignore "$D/sim_h7.py" > "$D/logs/sim_h7.log" 2>&1
grep -q '^### H7 시뮬레이션 끝' "$D/logs/sim_h7.log"
echo "### $(date '+%F %T') sim_h7.py 끝: $(grep '^### H7 시뮬레이션 끝' "$D/logs/sim_h7.log")"

echo "--- 판정 입력 (h7_eval.log)"
sed -n '/^== 판정 입력/,/^### H7 평가 끝/p' "$D/logs/h7_eval.log"
echo "--- 판정 입력 (sim_h7.log)"
sed -n '/^== 판정 입력/,/^### H7 시뮬레이션 끝/p' "$D/logs/sim_h7.log"
if grep -q 'Traceback (most recent call last)' "$D/logs/h7_eval.log" "$D/logs/sim_h7.log"; then
  echo "Traceback 있음"; exit 1
fi
echo "### H7 run 끝"
