#!/usr/bin/env bash
# 실험 12-H10 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v12/H8_lm_stats/run_h8.sh 틀)
# 사용: bash analysis_v12/H10_tok_eff/run_h10.sh            본 평가 (입력 out/v12/H10/tok_feats.npz)
#       bash analysis_v12/H10_tok_eff/run_h10.sh selftest   가짜 피처·w = 0, 출력 out/v12/H10/selftest/
# expq 판정용 로그: analysis_v12/H10_tok_eff/logs/run_h10.log (selftest는 run_h10_selftest.log; expq가 표준 출력·오류를 덧붙임)
# 스크립트 로그: logs/h10_eval.log, logs/sim_h10.log (selftest는 *_selftest.log)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v12/H10_tok_eff
MODE=${1:-}
if [ "$MODE" = selftest ]; then FLAG=--selftest; SUF=_selftest; else FLAG=; SUF=; fi
E=$D/logs/h10_eval$SUF.log; SM=$D/logs/sim_h10$SUF.log
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in '"$E $SM"'; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H10 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v12/H10
echo "### $(date '+%F %T') H10 run 시작 ${MODE:-본 평가} ($(git rev-parse --short HEAD))"

echo "### $(date '+%F %T') h10_eval.py $FLAG 시작 -> $E"
.venv/bin/python -I -W ignore "$D/h10_eval.py" $FLAG > "$E" 2>&1
grep -q '^### H10 평가 끝' "$E"
echo "### $(date '+%F %T') h10_eval.py 끝: $(grep '^### H10 평가 끝' "$E")"

echo "### $(date '+%F %T') sim_h10.py $FLAG 시작 -> $SM"
.venv/bin/python -I -W ignore "$D/sim_h10.py" $FLAG > "$SM" 2>&1
grep -q '^### H10 시뮬레이션 끝' "$SM"
echo "### $(date '+%F %T') sim_h10.py 끝: $(grep '^### H10 시뮬레이션 끝' "$SM")"

echo "--- 판정 입력 ($E)"
sed -n '/^== 판정 입력/,/^### H10 평가 끝/p' "$E"
echo "--- 판정 입력 ($SM)"
sed -n '/^== 판정 입력/,/^### H10 시뮬레이션 끝/p' "$SM"
if grep -q 'Traceback (most recent call last)' "$E" "$SM"; then
  echo "Traceback 있음"; exit 1
fi
echo "### H10 run 끝"
