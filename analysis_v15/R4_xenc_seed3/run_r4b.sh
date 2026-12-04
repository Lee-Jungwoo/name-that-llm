#!/usr/bin/env bash
# 재는 일 v15-R4 넷째 시드(seed 342) 평가 (design.md 8장). 저장소 루트에서 실행합니다. run_r4.sh(세 시드)를 먼저 돌린 뒤에 씁니다.
# CPU 1코어, 약 0.2GB, 약 1분 -> expq 없이 직접. 평가 식은 모두 tools/eval/ntl_eval.py --xslot.
#   0. avg3.py --tables 4장: s_avg4 = (s42 + s142 + s242 + s342) / 4 -> out/v15/R4/s_avg4/
#   5. h22avg4 (판정 값)   6. h22s342 (seed 342 단독)   7. 참고: B1 위 = H12 교체 + h22avg4 (대 V11)
# 로그: analysis_v15/R4_xenc_seed3/logs/ntl_eval_{5,6,7}_*.log, 요약 logs/run_r4b.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R4_xenc_seed3
L=${R4_LOGS:-$D/logs}   # R4_LOGS·R4_OUT은 도구 점검(dry)용 덮어쓰기
H=out/v14/H22
O=${R4_OUT:-out/v15/R4}
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$L" "$O/eval"
CUR=""
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### R4b 실패"; fi' EXIT

step() {  # run_r4.sh와 같음
  local log=$1 mark=$2; shift 2
  CUR=$log
  echo "### $(date '+%F %T') 시작: $* -> $log"
  /usr/bin/time -v "$@" > "$log" 2>&1
  grep -q "^$mark" "$log" || { echo "끝 표시 '$mark' 없음"; return 1; }
  if grep -q 'Traceback (most recent call last)' "$log"; then echo "Traceback 있음: $log"; return 1; fi
  echo "### $(date '+%F %T') 끝: $log ($(grep -m1 'Maximum resident' "$log" | sed 's/^[[:space:]]*//'))"
}

{
echo "### $(date '+%F %T') R4b 평가 시작 ($(git rev-parse --short HEAD), pid $$)"
S42=$H/s42/xenc_scores_s42.parquet
S142=$H/s142/xenc_scores_s142.parquet
S242=$O/s242/xenc_scores_s242.parquet
S342=$O/s342/xenc_scores_s342.parquet
AVG4=$O/s_avg4/xenc_scores_avg4.parquet
H12=out/v14/H12/H12/ntl_lora_v14h12_oof.npz
for f in "$S42" "$S142" "$S242" "$S342" "$H12" $O/s342/val_scores_s342.parquet $O/s342/times_s342.json \
         "$L/ntl_eval_1_h22avg3.log" "$L/ntl_eval_2_h22s242.log" "$L/ntl_eval_3a_h22s42.log" "$L/ntl_eval_3b_h22s142.log" "$L/ntl_eval_3c_h22avg2.log"; do
  test -s "$f" || { echo "입력 없음: $f (run_r4.sh를 먼저)"; exit 1; }
done
md5sum tools/eval/ntl_eval.py analysis_v14/H22_pair_xenc/h22lib.py "$S42" "$S142" "$S242" "$S342"

step "$L/avg4.log" "### R4 평균 표 끝" $PY "$D/avg3.py" --tables "$S42" "$S142" "$S242" "$S342" --out "$AVG4" \
  --val_tables $H/s42/val_scores_s42.parquet $H/s142/val_scores_s142.parquet $O/s242/val_scores_s242.parquet $O/s342/val_scores_s342.parquet --val_out $O/s_avg4/val_scores_avg4.parquet
md5sum "$AVG4"
ev() { local name=$1; shift; step "$L/ntl_eval_$name.log" "### NTL_EVAL 끝" $PY tools/eval/ntl_eval.py "$@" --save "$O/eval/sk_$name.npz"; }
ev 5_h22avg4 --xslot h22avg4="$AVG4"
ev 6_h22s342 --xslot h22s342="$S342"
ev 7_h12_h22avg4 --cand H12="$H12":oof --mode replace --slot lora --xslot h22avg4="$AVG4"

for x in 5_h22avg4 6_h22s342 7_h12_h22avg4; do
  echo "--- $x"; grep -E "재분배한 슬롯 [0-9]+ / X [0-9]+ \(|T_\(p,k\)|게이트 \+ Sinkhorn\(SK\) 0|※" "$L/ntl_eval_$x.log" | head -6
  sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' "$L/ntl_eval_$x.log"
done

echo "--- 네 시드 SK Δ (판정 입력 줄의 출력값)와 표본 표준편차(n − 1)"
$PY - "$L" <<'PYEOF'
import re, statistics, sys
L = sys.argv[1]
def sk(name):
    t = open(f"{L}/ntl_eval_{name}.log", encoding="utf-8").read().split("== 판정 입력")[1]
    return float(re.search(r"SK Δ ([+-]\d\.\d{4})", t).group(1))
v = {s: sk(n) for s, n in (("s42", "3a_h22s42"), ("s142", "3b_h22s142"), ("s242", "2_h22s242"), ("s342", "6_h22s342"))}
a2, a3, a4 = sk("3c_h22avg2"), sk("1_h22avg3"), sk("5_h22avg4")
print("  단독 SK Δ: " + ", ".join(f"{k} {x:+.4f}" for k, x in v.items()))
print(f"  네 시드 SK Δ 평균 {statistics.mean(v.values()):+.4f}, 표본 표준편차 {statistics.stdev(v.values()):.4f} (n − 1), 평균의 표준오차 {statistics.stdev(v.values()) / 4 ** 0.5:.4f}")
print(f"  점수 평균 표의 SK Δ: 두 시드 {a2:+.4f} -> 세 시드 {a3:+.4f} -> 네 시드 {a4:+.4f} (세 → 네 차이 {a4 - a3:+.4f})")
PYEOF
CUR=""
echo "### R4b 평가 끝 $(date '+%F %T')"
} 2>&1 | tee "$L/run_r4b.log"
