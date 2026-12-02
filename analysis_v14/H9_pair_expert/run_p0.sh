#!/usr/bin/env bash
# 실험 14-H9 P0 평가 (expq cpu 작업, 설계 4.4절). 저장소 루트에서 실행합니다.
# 사용: bash analysis_v14/H9_pair_expert/run_p0.sh   -> logs/p0_eval.log (out/v14/H9/p0/ntl_pairexp_v14h9_gem_oof.npz, times.json 필요)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H9_pair_expert
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; [ -f $D/logs/p0_eval.log ] && tail -n 30 $D/logs/p0_eval.log; echo "### H9 P0 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs"
echo "### $(date '+%F %T') H9 P0 run 시작 ($(git rev-parse --short HEAD))"
.venv/bin/python -I -W ignore "$D/p0_eval.py" > "$D/logs/p0_eval.log" 2>&1
grep -q '^### H9 P0 평가 끝' "$D/logs/p0_eval.log"
sed -n '/^== 판정 입력/,$p' "$D/logs/p0_eval.log"
if grep -q 'Traceback (most recent call last)' "$D/logs/p0_eval.log"; then echo "Traceback 있음"; exit 1; fi
echo "### H9 P0 run 끝"
