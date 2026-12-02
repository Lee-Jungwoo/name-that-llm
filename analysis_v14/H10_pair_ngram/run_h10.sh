#!/usr/bin/env bash
# 실험 14-H10 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H9_pair_expert/run_h9.sh를 복사해 이름을 바꾸고 단계 p0·main을 더함)
# 사용: bash analysis_v14/H10_pair_ngram/run_h10.sh selftest -> h10_expert selftest(R7 데이터, 줄인 경로, 결정성, gem 실측),
#                                                           p0_eval·h10_eval·sim_h10 selftest(전문가 자리 = v4·v9 4B 로짓 a − b)
#       bash analysis_v14/H10_pair_ngram/run_h10.sh p0       -> gem data -> fit U,S,EM -> p0_eval (마지막 줄 "P0 통과" 또는 "P0 거짓")
#       bash analysis_v14/H10_pair_ngram/run_h10.sh main     -> glm·fg53·fgfl data -> fit U,S (쌍마다 저장, 이어 하기) -> h10_eval -> sim_h10
# expq 판정용 로그: logs/run_h10_<단계>.log (expq가 표준 출력·오류를 여기에 덧붙입니다). 단계별 로그는 logs/ 아래.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H10_pair_ngram
MODE=${1:?selftest|p0|main}
PY=".venv/bin/python -I -W ignore"
CUR=""
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### H10 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v14/H10
echo "### $(date '+%F %T') H10 run 시작 ($MODE, $(git rev-parse --short HEAD), pid $$)"

step() {  # step <로그> <끝 표시> <명령...>: 로그에 덧붙이고, 이번 실행분 끝에 끝 표시가 있어야 통과
  local log=$1 mark=$2; shift 2
  CUR=$log
  echo "### $(date '+%F %T') 시작: $* -> $log"
  local n0=0; [ -f "$log" ] && n0=$(wc -l < "$log")
  /usr/bin/time -v "$@" >> "$log" 2>&1
  tail -n +"$((n0 + 1))" "$log" | grep -q "^$mark" || { echo "끝 표시 '$mark' 없음"; return 1; }
  if tail -n +"$((n0 + 1))" "$log" | grep -q 'Traceback (most recent call last)'; then echo "Traceback 있음: $log"; return 1; fi
  echo "### $(date '+%F %T') 끝: $log ($(tail -n +"$((n0 + 1))" "$log" | grep -m1 'Maximum resident' | sed 's/^[[:space:]]*//'))"
}

if [ "$MODE" = selftest ]; then
  step "$D/logs/h10_expert_selftest.log" "### H10 selftest 끝" $PY "$D/h10_expert.py" selftest
  step "$D/logs/p0_eval_selftest.log" "### H10 P0 평가 끝" $PY "$D/p0_eval.py" --selftest
  # 줄인 경로 산출(selftest/)을 진짜 입력 경로로 읽어 보기 (숫자는 의미 없음, 읽기·times.json 경로 점검)
  step "$D/logs/p0_eval_selftest_path.log" "### H10 P0 평가 끝" $PY "$D/p0_eval.py" --z out/v14/H10/selftest/ntl_pairng_v14h10_gem_oof.npz \
       --times out/v14/H10/selftest/times.json --json out/v14/H10/selftest/p0_path.json
  step "$D/logs/h10_eval_selftest.log" "### H10 평가 끝" $PY "$D/h10_eval.py" --selftest
  step "$D/logs/sim_h10_selftest.log" "### H10 시뮬레이션 끝" $PY "$D/sim_h10.py" --selftest
  echo "--- 판정 (h10_expert_selftest.log)"; sed -n '/^== 판정 (selftest)/,$p' "$D/logs/h10_expert_selftest.log" | tail -n 20
  echo "--- 판정 입력 (h10_eval_selftest.log)"; sed -n '/^== 판정 입력/,/^### H10 평가 끝/p' "$D/logs/h10_eval_selftest.log"
  echo "--- 판정 입력 (sim_h10_selftest.log)"; sed -n '/^== 판정 입력/,/^### H10 시뮬레이션 끝/p' "$D/logs/sim_h10_selftest.log"
elif [ "$MODE" = p0 ]; then
  step "$D/logs/data_gem.log" "### H10 data gem 끝" $PY "$D/h10_expert.py" data gem
  step "$D/logs/fit_gem.log" "### H10 fit gem 끝" $PY "$D/h10_expert.py" fit gem --variants U,S,EM
  CUR="$D/logs/p0_eval.log"
  echo "### $(date '+%F %T') 시작: p0_eval -> $CUR"
  $PY "$D/p0_eval.py" > "$CUR" 2>&1
  grep -q '^### H10 P0 평가 끝' "$CUR"
  if grep -q 'Traceback (most recent call last)' "$CUR"; then echo "Traceback 있음"; exit 1; fi
  sed -n '/^== 판정 입력/,$p' "$CUR"
elif [ "$MODE" = main ]; then
  test -f out/v14/H10/ntl_pairng_v14h10_gem_oof.npz || { echo "gem OOF(P0 산출) 없음"; exit 1; }
  for P in glm fg53 fgfl; do
    step "$D/logs/data_$P.log" "### H10 data $P 끝" $PY "$D/h10_expert.py" data "$P"
    step "$D/logs/fit_$P.log" "### H10 fit $P 끝" $PY "$D/h10_expert.py" fit "$P" --variants U,S
  done
  CUR="$D/logs/h10_eval.log"
  echo "### $(date '+%F %T') 시작: h10_eval -> $CUR"
  $PY "$D/h10_eval.py" > "$CUR" 2>&1
  grep -q '^### H10 평가 끝' "$CUR"
  CUR="$D/logs/sim_h10.log"
  echo "### $(date '+%F %T') 시작: sim_h10 -> $CUR"
  $PY "$D/sim_h10.py" > "$CUR" 2>&1
  grep -q '^### H10 시뮬레이션 끝' "$CUR"
  if grep -q 'Traceback (most recent call last)' "$D/logs/h10_eval.log" "$D/logs/sim_h10.log"; then echo "Traceback 있음"; exit 1; fi
  echo "--- 판정 입력 (h10_eval.log)"; sed -n '/^== 판정 입력/,/^### H10 평가 끝/p' "$D/logs/h10_eval.log"
  echo "--- 판정 입력 (sim_h10.log)"; sed -n '/^== 판정 입력/,/^### H10 시뮬레이션 끝/p' "$D/logs/sim_h10.log"
else
  echo "모르는 단계: $MODE"; exit 2
fi
CUR=""
echo "### H10 run $MODE 끝 $(date '+%F %T')"
