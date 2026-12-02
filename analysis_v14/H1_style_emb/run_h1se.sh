#!/usr/bin/env bash
# 실험 14-H1 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v12/H12_rep_tail/run_h12.sh 틀)
# 사용: bash analysis_v14/H1_style_emb/run_h1se.sh            본 평가 (h1se_eval.py -> sim_h1se.py)
#       bash analysis_v14/H1_style_emb/run_h1se.sh selftest   가짜 임베딩·w = 0, 출력 out/v14/H1/selftest/
# 임베딩(embed.py)은 이 스크립트에 넣지 않습니다(따로 expq 작업). 본 평가는 out/v14/H1/se_emb.npz가 있어야 합니다.
# expq 판정용 로그: analysis_v14/H1_style_emb/logs/run_h1se.log (selftest는 run_h1se_selftest.log; expq가 표준 출력·오류를 덧붙임)
# 스크립트 로그: logs/h1se_eval.log, logs/sim_h1se.log (selftest는 *_selftest.log)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H1_style_emb
MODE=${1:-}
if [ "$MODE" = selftest ]; then FLAG=--selftest; SUF=_selftest; else FLAG=; SUF=; fi
E=$D/logs/h1se_eval$SUF.log; SM=$D/logs/sim_h1se$SUF.log
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in '"$E $SM"'; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H1 run 실패"; fi' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$D/logs" out/v14/H1
echo "### $(date '+%F %T') H1 run 시작 ${MODE:-본 평가} ($(git rev-parse --short HEAD))"

echo "### $(date '+%F %T') h1se_eval.py $FLAG 시작 -> $E"
.venv/bin/python -I -W ignore "$D/h1se_eval.py" $FLAG > "$E" 2>&1
grep -q '^### H1 평가 끝' "$E"
echo "### $(date '+%F %T') h1se_eval.py 끝: $(grep '^### H1 평가 끝' "$E")"

echo "### $(date '+%F %T') sim_h1se.py $FLAG 시작 -> $SM"
.venv/bin/python -I -W ignore "$D/sim_h1se.py" $FLAG > "$SM" 2>&1
grep -q '^### H1 시뮬레이션 끝' "$SM"
echo "### $(date '+%F %T') sim_h1se.py 끝: $(grep '^### H1 시뮬레이션 끝' "$SM")"

echo "--- 판정 입력 ($E)"
sed -n '/^== 판정 입력/,/^### H1 평가 끝/p' "$E"
echo "--- 판정 입력 ($SM)"
sed -n '/^== 판정 입력/,/^### H1 시뮬레이션 끝/p' "$SM"
if grep -q 'Traceback (most recent call last)' $E $SM; then
  echo "Traceback 있음"; exit 1
fi
echo "### H1 run 끝"
