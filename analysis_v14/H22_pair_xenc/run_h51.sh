#!/usr/bin/env bash
# 실험 14-H51 (v14-H22s, 두 시드 평균) 평가 (expq cpu 작업). 저장소 루트에서 실행합니다. design_H51.md 5장.
# run_h22.sh와 같은 단계 함수. 원래 H22 산출(out/v14/H22/h22_eval.json, sim_runs.csv, logs/h22_eval.log, logs/sim_h22.log)은 건드리지 않습니다.
#   0. h51_avg.py: s_avg 표 out/v14/H22/s_avg/xenc_scores_avg.parquet (+ val_scores_avg.parquet)
#   1. avg 실행:        h22_eval·sim_h22 --scores s_avg --scores_s s142 -> "H22" 칸 = H22avg(판정군), "H22s" 칸 = H22s
#   2. s42 + s142 실행: h22_eval·sim_h22 --scores s42   --scores_s s142 -> H22 − H22s 보고, R7(원래 H22 결과와 같음)
#   3. 참고: p0_eval s142 표, s_avg 표, s42 표 (X ∩ S z 단독 정확도, 진짜 짝 598개 정확도, --show_f로 바뀌는 예측 비율 f)
# 새 산출: out/v14/H22/h51/, 로그: analysis_v14/H22_pair_xenc/logs/*_h51_*.log. expq 판정용 로그: logs/run_h51_main.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H22_pair_xenc
L=$D/logs
O=out/v14/H22
H=$O/h51
PY=".venv/bin/python -I -W ignore"
CUR=""
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### H51 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$L" "$H"
echo "### $(date '+%F %T') H51 run 시작 ($(git rev-parse --short HEAD), pid $$)"

step() {  # step <로그> <끝 표시> <명령...>: 로그에 덧붙이고, 이번 실행분 끝에 끝 표시가 있어야 통과 (run_h22.sh와 같음)
  local log=$1 mark=$2; shift 2
  CUR=$log
  echo "### $(date '+%F %T') 시작: $* -> $log"
  local n0=0; [ -f "$log" ] && n0=$(wc -l < "$log")
  /usr/bin/time -v "$@" >> "$log" 2>&1
  tail -n +"$((n0 + 1))" "$log" | grep -q "^$mark" || { echo "끝 표시 '$mark' 없음"; return 1; }
  if tail -n +"$((n0 + 1))" "$log" | grep -q 'Traceback (most recent call last)'; then echo "Traceback 있음: $log"; return 1; fi
  echo "### $(date '+%F %T') 끝: $log ($(tail -n +"$((n0 + 1))" "$log" | grep -m1 'Maximum resident' | sed 's/^[[:space:]]*//'))"
}

S42=$O/s42/xenc_scores_s42.parquet
S142=$O/s142/xenc_scores_s142.parquet
SAVG=$O/s_avg/xenc_scores_avg.parquet
for f in "$S42" "$S142" $O/s142/val_scores_s142.parquet $O/s142/times_s142.json; do test -s "$f" || { echo "입력 없음: $f"; exit 1; }; done

# 0. 평균 표
step "$L/avg_h51_prep.log" "### H51 평균 표 끝" $PY "$D/h51_avg.py"
# 1. avg 실행 (판정군 H22avg)
step "$L/h22_eval_h51_avg.log" "### H22 평가 끝" $PY "$D/h22_eval.py" --scores "$SAVG" --scores_s "$S142" --json_out "$H/h22_eval_avg.json"
step "$L/sim_h22_h51_avg.log" "### H22 시뮬레이션 끝" $PY "$D/sim_h22.py" --scores "$SAVG" --scores_s "$S142" --csv "$H/sim_runs_avg.csv" --json_in "$H/h22_eval_avg.json"
# 2. s42 + s142 실행 (H22 − H22s, R7)
step "$L/h22_eval_h51_s42s142.log" "### H22 평가 끝" $PY "$D/h22_eval.py" --scores "$S42" --scores_s "$S142" --json_out "$H/h22_eval_s42s142.json"
step "$L/sim_h22_h51_s42s142.log" "### H22 시뮬레이션 끝" $PY "$D/sim_h22.py" --scores "$S42" --scores_s "$S142" --csv "$H/sim_runs_s42s142.csv" --json_in "$H/h22_eval_s42s142.json"
step "$L/r7_h51_check.log" "### H51 R7 끝" $PY "$D/h51_avg.py" --r7
# 3. 참고 (판정 무관): P0 값을 s142 표와 s_avg 표로
step "$L/p0_eval_h51_s142.log" "### H22 P0 평가 끝" $PY "$D/p0_eval.py" --scores "$S142" --val $O/s142/val_scores_s142.parquet --times $O/s142/times_s142.json --json_out "$H/p0_eval_s142.json" --show_f
step "$L/p0_eval_h51_avg.log" "### H22 P0 평가 끝" $PY "$D/p0_eval.py" --scores "$SAVG" --val $O/s_avg/val_scores_avg.parquet --times "$H/no_times_for_avg.json" --json_out "$H/p0_eval_avg.json" --show_f
step "$L/p0_eval_h51_s42.log" "### H22 P0 평가 끝" $PY "$D/p0_eval.py" --scores "$S42" --json_out "$H/p0_eval_s42.json" --show_f

for x in avg s42s142; do
  echo "--- 판정 입력 (h22_eval_h51_$x.log)"; sed -n '/^== 판정 입력/,/^### H22 평가 끝/p' "$L/h22_eval_h51_$x.log" | tail -n 20
  echo "--- 판정 입력 (sim_h22_h51_$x.log)"; sed -n '/^== 판정 입력/,/^### H22 시뮬레이션 끝/p' "$L/sim_h22_h51_$x.log" | tail -n 20
done
echo "--- R7"; grep -E '^  ' "$L/r7_h51_check.log" | tail -n 8
CUR=""
echo "### H51 run 끝 $(date '+%F %T')"
