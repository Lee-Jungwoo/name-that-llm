#!/usr/bin/env bash
# 실험 12-H12 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v12/H10_tok_eff/run_h10.sh 틀)
# 사용: bash analysis_v12/H12_rep_tail/run_h12.sh            본 평가 (feat_train.py -> h12_eval.py -> sim_h12.py)
#       bash analysis_v12/H12_rep_tail/run_h12.sh selftest   가짜 피처·w = 0 (feat_train 없이), 출력 out/v12/H12/selftest/
# expq 판정용 로그: analysis_v12/H12_rep_tail/logs/run_h12.log (selftest는 run_h12_selftest.log; expq가 표준 출력·오류를 덧붙임)
# 스크립트 로그: logs/feat_train.log, logs/h12_eval.log, logs/sim_h12.log (selftest는 *_selftest.log)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v12/H12_rep_tail
MODE=${1:-}
if [ "$MODE" = selftest ]; then FLAG=--selftest; SUF=_selftest; else FLAG=; SUF=; fi
F=$D/logs/feat_train.log; E=$D/logs/h12_eval$SUF.log; SM=$D/logs/sim_h12$SUF.log
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in '"$F $E $SM"'; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H12 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v12/H12
echo "### $(date '+%F %T') H12 run 시작 ${MODE:-본 평가} ($(git rev-parse --short HEAD))"

if [ "$MODE" != selftest ]; then
  echo "### $(date '+%F %T') feat_train.py 시작 -> $F"
  .venv/bin/python -I -W ignore "$D/feat_train.py" > "$F" 2>&1
  grep -q '^### H12 피처 끝' "$F"
  echo "### $(date '+%F %T') feat_train.py 끝: $(grep '^### H12 피처 끝' "$F") | $(grep 'T0 결과:' "$F")"
fi

echo "### $(date '+%F %T') h12_eval.py $FLAG 시작 -> $E"
.venv/bin/python -I -W ignore "$D/h12_eval.py" $FLAG > "$E" 2>&1
grep -q '^### H12 평가 끝' "$E"
echo "### $(date '+%F %T') h12_eval.py 끝: $(grep '^### H12 평가 끝' "$E")"

echo "### $(date '+%F %T') sim_h12.py $FLAG 시작 -> $SM"
.venv/bin/python -I -W ignore "$D/sim_h12.py" $FLAG > "$SM" 2>&1
grep -q '^### H12 시뮬레이션 끝' "$SM"
echo "### $(date '+%F %T') sim_h12.py 끝: $(grep '^### H12 시뮬레이션 끝' "$SM")"

echo "--- 판정 입력 ($E)"
sed -n '/^== 판정 입력/,/^### H12 평가 끝/p' "$E"
echo "--- 판정 입력 ($SM)"
sed -n '/^== 판정 입력/,/^### H12 시뮬레이션 끝/p' "$SM"
CHK="$E $SM"; [ "$MODE" != selftest ] && CHK="$F $CHK"
if grep -q 'Traceback (most recent call last)' $CHK; then
  echo "Traceback 있음"; exit 1
fi
echo "### H12 run 끝"
