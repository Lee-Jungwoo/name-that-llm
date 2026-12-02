#!/usr/bin/env bash
# 실험 14-H8 P0 CPU 단계 (expq cpu 작업): knn.py -> p0_eval.py. 저장소 루트에서 실행합니다.
# 로그: logs/knn.log, logs/p0_eval.log. expq 판정용 로그: logs/run_p0.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H8_deb_knn
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in $D/logs/knn.log $D/logs/p0_eval.log; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H8 P0 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs"
echo "### $(date '+%F %T') H8 P0 run 시작 ($(git rev-parse --short HEAD))"
.venv/bin/python -I -W ignore "$D/knn.py" > "$D/logs/knn.log" 2>&1
grep -q '^### H8 kNN 끝' "$D/logs/knn.log"
echo "### $(date '+%F %T') knn.py 끝"
.venv/bin/python -I -W ignore "$D/p0_eval.py" > "$D/logs/p0_eval.log" 2>&1
grep -q '^### H8 P0 평가 끝' "$D/logs/p0_eval.log"
echo "### $(date '+%F %T') p0_eval.py 끝"
sed -n '/^== 판정 입력/,/^### H8 P0 평가 끝/p' "$D/logs/p0_eval.log"
if grep -q 'Traceback (most recent call last)' "$D/logs/knn.log" "$D/logs/p0_eval.log"; then echo "Traceback 있음"; exit 1; fi
echo "### H8 P0 run 끝"
