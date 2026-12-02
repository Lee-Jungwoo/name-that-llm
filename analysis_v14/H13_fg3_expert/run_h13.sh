#!/usr/bin/env bash
# 실험 14-H13 평가 (CPU). 저장소 루트에서 실행합니다. (analysis_v14/H9_pair_expert/run_h9.sh를 복사해 이름·파이썬 경로·로그 이름만 바꿈)
# 사용: bash analysis_v14/H13_fg3_expert/run_h13.sh selftest   -> p0_eval·h13_eval·sim_h13 selftest (H13·H13s 전문가 자리 = v9 4B 세 칸 로짓)
#       bash analysis_v14/H13_fg3_expert/run_h13.sh            -> h13_eval·sim_h13 (out/v14/H13/ 의 OOF 두 파일 필요)
# 파이썬: PY 환경 변수 (기본 이 PC /home/linux/jw/venv-ntl/bin/python, 서버는 PY=.venv/bin/python)
# 로그: analysis_v14/H13_fg3_expert/logs/{h13_eval,sim_h13}[_selftest][_wsl].log (이 PC는 _wsl을 붙임. 이 PC 값은 참고값, 판정은 서버 값)
# 판정 숫자: out/v14/H13/h13_eval[_selftest].json (h13_eval.py가 쓰고 sim_h13.py가 C2·C3·종합을 덧붙임)
# 이 PC: nohup bash ... > analysis_v14/H13_fg3_expert/logs/h13_selftest.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H13_fg3_expert
MODE=${1:-real}
if [ -d /home/linux/jw/venv-ntl ]; then PY=${PY:-/home/linux/jw/venv-ntl/bin/python}; SITE=_wsl; else PY=${PY:-.venv/bin/python}; SITE=; fi
if [ "$MODE" = selftest ]; then SFX=_selftest$SITE; OPT=--selftest; else SFX=$SITE; OPT=; fi
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in $D/logs/p0_eval$SFX.log $D/logs/h13_eval$SFX.log $D/logs/sim_h13$SFX.log; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H13 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v14/H13
echo "### $(date '+%F %T') H13 run 시작 ($MODE, $(git rev-parse --short HEAD), PY $PY, 로그 접미사 '$SFX')"

if [ "$MODE" = selftest ]; then
  echo "### $(date '+%F %T') p0_eval.py --selftest 시작 -> $D/logs/p0_eval$SFX.log"
  "$PY" -I -W ignore "$D/p0_eval.py" --selftest > "$D/logs/p0_eval$SFX.log" 2>&1
  grep -q '^### H13 P0 평가 끝' "$D/logs/p0_eval$SFX.log"
  echo "### $(date '+%F %T') p0_eval.py --selftest 끝"
fi

echo "### $(date '+%F %T') h13_eval.py 시작 -> $D/logs/h13_eval$SFX.log"
"$PY" -I -W ignore "$D/h13_eval.py" $OPT > "$D/logs/h13_eval$SFX.log" 2>&1
grep -q '^### H13 평가 끝' "$D/logs/h13_eval$SFX.log"
echo "### $(date '+%F %T') h13_eval.py 끝"

echo "### $(date '+%F %T') sim_h13.py 시작 -> $D/logs/sim_h13$SFX.log"
"$PY" -I -W ignore "$D/sim_h13.py" $OPT > "$D/logs/sim_h13$SFX.log" 2>&1
grep -q '^### H13 시뮬레이션 끝' "$D/logs/sim_h13$SFX.log"
echo "### $(date '+%F %T') sim_h13.py 끝"

if [ "$MODE" = selftest ]; then
  echo "--- 판정 입력 (p0_eval$SFX.log)"
  sed -n '/^== 판정 입력/,/^### H13 P0 평가 끝/p' "$D/logs/p0_eval$SFX.log"
fi
echo "--- 판정 입력 (h13_eval$SFX.log)"
sed -n '/^== 판정 입력/,/^### H13 평가 끝/p' "$D/logs/h13_eval$SFX.log"
echo "--- 판정 입력 (sim_h13$SFX.log)"
sed -n '/^== 판정 입력/,/^### H13 시뮬레이션 끝/p' "$D/logs/sim_h13$SFX.log"
if grep -q 'Traceback (most recent call last)' "$D/logs/h13_eval$SFX.log" "$D/logs/sim_h13$SFX.log"; then
  echo "Traceback 있음"; exit 1
fi
echo "### H13 run 끝"
