#!/usr/bin/env bash
# 실험 12-H9 평가 (expq cpu 작업). 저장소 루트에서 실행합니다.
# 사용: bash analysis_v12/H9_clean_pool_s1b/run_eval.sh selftest   -> logs/h9_eval_selftest.log, logs/sim_h9_selftest.log
#       bash analysis_v12/H9_clean_pool_s1b/run_eval.sh            -> logs/h9_eval.log, logs/sim_h9.log (학습 산출물 out/v12/H9/ 필요, C0h5는 out/v12/H5/ 읽기만)
# expq 판정용 로그: logs/run_eval[_selftest].log (expq가 표준 출력·오류를 여기에 덧붙입니다)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v12/H9_clean_pool_s1b
MODE=${1:-real}
if [ "$MODE" = selftest ]; then SFX=_selftest; OPT=--selftest; else SFX=; OPT=; fi
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in $D/logs/h9_eval$SFX.log $D/logs/sim_h9$SFX.log; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H9 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v12/H9
echo "### $(date '+%F %T') H9 run 시작 ($MODE, $(git rev-parse --short HEAD))"

echo "### $(date '+%F %T') h9_eval.py 시작 -> $D/logs/h9_eval$SFX.log"
.venv/bin/python -I -W ignore "$D/h9_eval.py" $OPT > "$D/logs/h9_eval$SFX.log" 2>&1
grep -q '^### H9 평가 끝' "$D/logs/h9_eval$SFX.log"
echo "### $(date '+%F %T') h9_eval.py 끝"

echo "### $(date '+%F %T') sim_h9.py 시작 -> $D/logs/sim_h9$SFX.log"
.venv/bin/python -I -W ignore "$D/sim_h9.py" $OPT > "$D/logs/sim_h9$SFX.log" 2>&1
grep -q '^### H9 시뮬레이션 끝' "$D/logs/sim_h9$SFX.log"
echo "### $(date '+%F %T') sim_h9.py 끝"

echo "--- 판정 입력 (h9_eval$SFX.log)"
sed -n '/^== 판정 입력/,/^### H9 평가 끝/p' "$D/logs/h9_eval$SFX.log"
echo "--- 판정 입력 (sim_h9$SFX.log)"
sed -n '/^== 판정 입력/,/^### H9 시뮬레이션 끝/p' "$D/logs/sim_h9$SFX.log"
if grep -q 'Traceback (most recent call last)' "$D/logs/h9_eval$SFX.log" "$D/logs/sim_h9$SFX.log"; then
  echo "Traceback 있음"; exit 1
fi
echo "### H9 run 끝"
