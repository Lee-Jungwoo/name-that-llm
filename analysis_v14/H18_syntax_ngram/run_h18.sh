#!/usr/bin/env bash
# 실험 14-H18 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H15_charlm/run_h15.sh를 복사해 단계와 이름을 바꿈)
# 사용: bash analysis_v14/H18_syntax_ngram/run_h18.sh selftest -> h18_fit sample(R8) -> tag selftest(R7 i~iii) -> train·작은 풀 태깅 -> h18_fit selftest(R6, 결정성)
#                                                                  -> p0_eval(R4·R5·R7 iv)·h18_eval·sim_h18·h18p_eval·sim_h18p selftest(구문 분기 자리 = v9 4B)
#                                                                  -> 가짜 npz(v9 4B 사본)를 진짜 입력 경로처럼 읽어 보기
#       bash analysis_v14/H18_syntax_ngram/run_h18.sh p0a      -> train·부분 표본 18,000행 태깅 -> h18_fit p0a (P0-1a, NG1k) -> out/v14/H18/p0a.json
#       bash analysis_v14/H18_syntax_ngram/run_h18.sh p0b      -> 나머지 70,107행 태깅 -> h18_fit p0b (fold 5개, TP, 뷰 뺀 fold 0 4개) -> p0_eval
#                                                                  (마지막 줄 "P0 주 통과|거짓, 부 통과|거짓", out/v14/H18/p0.json)
#       bash analysis_v14/H18_syntax_ngram/run_h18.sh main     -> p0.json을 읽어 통과한 셀만: h18_fit main_s (H18s) -> 주 셀 h18_eval·sim_h18, 부 셀 h18p_eval·sim_h18p
# expq 판정용 로그: logs/run_h18_<단계>.log (expq가 표준 출력·오류를 여기에 덧붙입니다). 단계별 로그는 logs/ 아래(덧붙여 씀, 이번 실행분만 판정).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H18_syntax_ngram
O=out/v14/H18
T=$O/tags
MODE=${1:?selftest|p0a|p0b|main}
PY=".venv/bin/python -I -W ignore"
TPY="env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $O/venv_spacy/bin/python -I -W ignore"
CUR=""
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### H18 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" "$O"
echo "### $(date '+%F %T') H18 run 시작 ($MODE, $(git rev-parse --short HEAD), pid $$)"

step() {  # step <로그> <끝 표시> <명령...>: 로그에 덧붙이고, 이번 실행분에 끝 표시가 있고 Traceback이 없어야 통과
  local log=$1 mark=$2; shift 2
  CUR=$log
  echo "### $(date '+%F %T') 시작: $* -> $log"
  local n0=0; [ -f "$log" ] && n0=$(wc -l < "$log")
  /usr/bin/time -v "$@" >> "$log" 2>&1
  tail -n +"$((n0 + 1))" "$log" | grep -q "^$mark" || { echo "끝 표시 '$mark' 없음"; return 1; }
  if tail -n +"$((n0 + 1))" "$log" | grep -q 'Traceback (most recent call last)'; then echo "Traceback 있음: $log"; return 1; fi
  echo "### $(date '+%F %T') 끝: $log ($(tail -n +"$((n0 + 1))" "$log" | grep -m1 'Maximum resident' | sed 's/^[[:space:]]*//'), $(tail -n +"$((n0 + 1))" "$log" | grep -m1 'Elapsed (wall' | sed 's/^[[:space:]]*//'))"
}
judge() {  # judge <로그> <시작 줄 패턴> <끝 줄 패턴>: 이번 실행분의 판정 입력 부분만 보임
  echo "--- 판정 입력 ($1)"; tail -n +"$(( $(grep -n "$2" "$1" | tail -n1 | cut -d: -f1) ))" "$1" | sed -n "/$2/,/$3/p"
}
tag_run() {  # tag_run <이름>: tags/in_<입력>.jsonl.gz -> tags/<이름>.jsonl.gz (이미 있으면 건너뜀)
  local name=$1 inp=$2
  if [ -f "$T/$name.jsonl.gz" ]; then echo "### 태그 $T/$name.jsonl.gz 이미 있음 -> 건너뜀"; return 0; fi
  step "$D/logs/tag_$name.log" "### H18 tag $name 끝" $TPY "$D/tag.py" run --inp "$T/$inp.jsonl.gz" --out "$T/$name.jsonl.gz" --stage "$name" --n_process 2
}

if [ "$MODE" = selftest ]; then
  step "$D/logs/h18_fit_sample.log" "### H18 sample 끝" $PY "$D/h18_fit.py" sample
  step "$D/logs/tag_selftest.log" "### H18 tag selftest 끝" $TPY "$D/tag.py" selftest --inp "$T/in_pool_p0a.jsonl.gz" --n 200
  tag_run train in_train
  tag_run pool_selftest in_pool_selftest
  step "$D/logs/h18_fit_selftest.log" "### H18 selftest 끝" $PY "$D/h18_fit.py" selftest
  step "$D/logs/p0_eval_selftest.log" "### H18 P0 평가 끝" $PY "$D/p0_eval.py" --selftest
  step "$D/logs/h18_eval_selftest.log" "### H18 평가 끝" $PY "$D/h18_eval.py" --selftest
  step "$D/logs/sim_h18_selftest.log" "### H18 시뮬레이션 끝" $PY "$D/sim_h18.py" --selftest
  step "$D/logs/h18p_eval_selftest.log" "### H18P 평가 끝" $PY "$D/h18p_eval.py" --selftest
  step "$D/logs/sim_h18p_selftest.log" "### H18P 시뮬레이션 끝" $PY "$D/sim_h18p.py" --selftest
  # 진짜 입력 경로 읽기 (가짜 npz: 구문 분기 자리 = v9 4B 사본)
  mkdir -p $O/selftest
  $PY -c "
import numpy as np; v=np.load('analysis_v10/oof_v10.npz', allow_pickle=True); f=np.load('analysis_v4/oof_v4.npz', allow_pickle=True)
z=v['lora_logits'].astype(np.float64); np.savez('$O/selftest/fake_oof.npz', oof=z, oof_s=z, oof_tp_f0=z, ids=v['ids'], y=v['y'], fold=f['fold'])
print('가짜 npz $O/selftest/fake_oof.npz (v9 4B 사본)')"
  step "$D/logs/p0_eval_selftest_path.log" "### H18 P0 평가 끝" $PY "$D/p0_eval.py" --oof $O/selftest/fake_oof.npz --p0a $O/selftest/none.json \
       --json $O/selftest/p0_path.json
  step "$D/logs/h18_eval_selftest_path.log" "### H18 평가 끝" $PY "$D/h18_eval.py" --oof $O/selftest/fake_oof.npz --json $O/selftest/h18_eval_path.json
  step "$D/logs/sim_h18_selftest_path.log" "### H18 시뮬레이션 끝" $PY "$D/sim_h18.py" --oof $O/selftest/fake_oof.npz --csv $O/selftest/sim_path.csv --scen m6
  step "$D/logs/h18p_eval_selftest_path.log" "### H18P 평가 끝" $PY "$D/h18p_eval.py" --oof $O/selftest/fake_oof.npz --json $O/selftest/h18p_eval_path.json
  step "$D/logs/sim_h18p_selftest_path.log" "### H18P 시뮬레이션 끝" $PY "$D/sim_h18p.py" --oof $O/selftest/fake_oof.npz --csv $O/selftest/sim_p_path.csv --scen m6
  echo "--- selftest 판정"; grep -h '^R8\|^FUNCTION_WORDS\|^train ' "$D/logs/h18_fit_sample.log" | tail -n 6
  grep -h '^R7\|^== tag selftest 판정' "$D/logs/tag_selftest.log" | tail -n 4; grep -h '^== fit selftest 판정' "$D/logs/h18_fit_selftest.log" | tail -n1
  judge "$D/logs/p0_eval_selftest.log" "^== 판정 입력" "^P0 주"
  judge "$D/logs/h18_eval_selftest.log" "^== 판정 입력" "^### H18 평가 끝"
  judge "$D/logs/sim_h18_selftest.log" "^== 판정 입력" "^### H18 시뮬레이션 끝"
  judge "$D/logs/h18p_eval_selftest.log" "^== 판정 입력" "^### H18P 평가 끝"
  judge "$D/logs/sim_h18p_selftest.log" "^== 판정 입력" "^### H18P 시뮬레이션 끝"
elif [ "$MODE" = p0a ]; then
  test -f $O/sample.npz || step "$D/logs/h18_fit_sample.log" "### H18 sample 끝" $PY "$D/h18_fit.py" sample
  tag_run train in_train
  tag_run pool_p0a in_pool_p0a
  step "$D/logs/h18_fit_p0a.log" "### H18 p0a 끝" $PY "$D/h18_fit.py" p0a
  judge "$D/logs/h18_fit_p0a.log" "^== 판정 입력 P0a" "P0-1a"
elif [ "$MODE" = p0b ]; then
  test -f $O/p0a.json || { echo "p0a.json(P0a 산출) 없음"; exit 1; }
  read -r P0A_OK < <($PY -c "import json; print(int(json.load(open('$O/p0a.json'))['ok']))")
  [ "$P0A_OK" = 1 ] || { echo "P0-1a 거짓: P0b 안 함"; exit 1; }
  tag_run pool_rest in_pool_rest
  step "$D/logs/h18_fit_p0b.log" "### H18 p0b 끝" $PY "$D/h18_fit.py" p0b
  step "$D/logs/p0_eval.log" "### H18 P0 평가 끝" $PY "$D/p0_eval.py"
  judge "$D/logs/p0_eval.log" "^== 판정 입력" "^P0 주"
elif [ "$MODE" = main ]; then
  test -f $O/p0.json || { echo "p0.json(P0 산출) 없음"; exit 1; }
  read -r MAIN_OK SUB_OK < <($PY -c "import json; j=json.load(open('$O/p0.json')); assert not j['selftest']; print(int(j['ok']['main']), int(j['ok']['sub']))")
  echo "### p0.json: 주 셀 P0 $MAIN_OK, 부 셀 P0 $SUB_OK (1 = 통과)"
  [ "$MAIN_OK" = 1 ] || [ "$SUB_OK" = 1 ] || { echo "P0 둘 다 거짓: main 안 함"; exit 1; }
  step "$D/logs/h18_fit_main_s.log" "### H18 main_s 끝" $PY "$D/h18_fit.py" main_s
  if [ "$MAIN_OK" = 1 ]; then
    step "$D/logs/h18_eval.log" "### H18 평가 끝" $PY "$D/h18_eval.py"
    step "$D/logs/sim_h18.log" "### H18 시뮬레이션 끝" $PY "$D/sim_h18.py"
    judge "$D/logs/h18_eval.log" "^== 판정 입력" "^### H18 평가 끝"
    judge "$D/logs/sim_h18.log" "^== 판정 입력" "^### H18 시뮬레이션 끝"
  fi
  if [ "$SUB_OK" = 1 ]; then
    step "$D/logs/h18p_eval.log" "### H18P 평가 끝" $PY "$D/h18p_eval.py"
    step "$D/logs/sim_h18p.log" "### H18P 시뮬레이션 끝" $PY "$D/sim_h18p.py"
    judge "$D/logs/h18p_eval.log" "^== 판정 입력" "^### H18P 평가 끝"
    judge "$D/logs/sim_h18p.log" "^== 판정 입력" "^### H18P 시뮬레이션 끝"
  fi
else
  echo "모르는 단계: $MODE"; exit 2
fi
CUR=""
echo "### H18 run $MODE 끝 $(date '+%F %T')"
