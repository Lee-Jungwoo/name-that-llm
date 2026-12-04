#!/usr/bin/env bash
# 재는 일 v15-R4 평가 (design.md 6장). 저장소 루트에서 실행합니다. CPU 1코어, 약 0.2GB, 약 2분 -> expq 없이 직접.
# (analysis_v14/H22_pair_xenc/run_h51.sh의 단계 함수를 복사. 평가 식은 모두 tools/eval/ntl_eval.py --xslot)
#   0. avg3.py: s_avg3 = (s42 + s142 + s242) / 3 -> out/v15/R4/s_avg3/
#   1. h22avg3 (판정 값)   2. h22s242 (seed 242 단독)   3. h22s42, h22s142, h22avg(두 시드 평균) 같은 도구 판으로 다시
#   4. 참고: B1 위 = H12 교체 + h22avg3 (대 V11), H12 교체만
# 로그: analysis_v15/R4_xenc_seed3/logs/ntl_eval_*.log, 요약 logs/run_r4.log. SK 예측: out/v15/R4/eval/*.npz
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
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### R4 실패"; fi' EXIT

step() {  # step <로그> <끝 표시> <명령...>: 로그를 새로 쓰고, 끝 표시가 있고 Traceback이 없어야 통과
  local log=$1 mark=$2; shift 2
  CUR=$log
  echo "### $(date '+%F %T') 시작: $* -> $log"
  /usr/bin/time -v "$@" > "$log" 2>&1
  grep -q "^$mark" "$log" || { echo "끝 표시 '$mark' 없음"; return 1; }
  if grep -q 'Traceback (most recent call last)' "$log"; then echo "Traceback 있음: $log"; return 1; fi
  echo "### $(date '+%F %T') 끝: $log ($(grep -m1 'Maximum resident' "$log" | sed 's/^[[:space:]]*//'))"
}

{
echo "### $(date '+%F %T') R4 평가 시작 ($(git rev-parse --short HEAD), pid $$)"
S42=$H/s42/xenc_scores_s42.parquet
S142=$H/s142/xenc_scores_s142.parquet
S242=$O/s242/xenc_scores_s242.parquet
AVG2=$H/s_avg/xenc_scores_avg.parquet
AVG3=$O/s_avg3/xenc_scores_avg3.parquet
H12=out/v14/H12/H12/ntl_lora_v14h12_oof.npz
for f in "$S42" "$S142" "$S242" "$AVG2" "$H12" $O/s242/val_scores_s242.parquet $O/s242/times_s242.json; do test -s "$f" || { echo "입력 없음: $f"; exit 1; }; done
md5sum tools/eval/ntl_eval.py analysis_v14/H22_pair_xenc/h22lib.py "$S42" "$S142" "$S242" "$AVG2"

step "$L/avg3.log" "### R4 평균 표 끝" $PY "$D/avg3.py" --tables "$S42" "$S142" "$S242" --out "$AVG3" \
  --val_tables $H/s42/val_scores_s42.parquet $H/s142/val_scores_s142.parquet $O/s242/val_scores_s242.parquet --val_out $O/s_avg3/val_scores_avg3.parquet
md5sum "$AVG3"
ev() { local name=$1; shift; step "$L/ntl_eval_$name.log" "### NTL_EVAL 끝" $PY tools/eval/ntl_eval.py "$@" --save "$O/eval/sk_$name.npz"; }
ev 1_h22avg3 --xslot h22avg3="$AVG3"
ev 2_h22s242 --xslot h22s242="$S242"
ev 3a_h22s42 --xslot h22s42="$S42"
ev 3b_h22s142 --xslot h22s142="$S142"
ev 3c_h22avg2 --xslot h22avg="$AVG2"
ev 4a_h12 --cand H12="$H12":oof --mode replace --slot lora
ev 4b_h12_h22avg3 --cand H12="$H12":oof --mode replace --slot lora --xslot h22avg3="$AVG3"

for x in 1_h22avg3 2_h22s242 3a_h22s42 3b_h22s142 3c_h22avg2 4a_h12 4b_h12_h22avg3; do
  echo "--- $x"; grep -E "재분배한 슬롯 [0-9]+ / X [0-9]+ \(|T_\(p,k\)|게이트 \+ Sinkhorn\(SK\) 0|※" "$L/ntl_eval_$x.log" | head -6
  sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' "$L/ntl_eval_$x.log"
done

echo "--- 세 시드 SK Δ (판정 입력 줄의 출력값)와 표본 표준편차(n − 1)"
$PY - "$L" <<'EOF'
import re, statistics, sys
L = sys.argv[1]
def sk(name):
    t = open(f"{L}/ntl_eval_{name}.log", encoding="utf-8").read().split("== 판정 입력")[1]
    return float(re.search(r"SK Δ ([+-]\d\.\d{4})", t).group(1))
v = {s: sk(n) for s, n in (("s42", "3a_h22s42"), ("s142", "3b_h22s142"), ("s242", "2_h22s242"))}
a2, a3 = sk("3c_h22avg2"), sk("1_h22avg3")
print("  단독 SK Δ: " + ", ".join(f"{k} {x:+.4f}" for k, x in v.items()))
print(f"  세 시드 SK Δ 평균 {statistics.mean(v.values()):+.4f}, 표본 표준편차 {statistics.stdev(v.values()):.4f} (n − 1), 평균의 표준오차 {statistics.stdev(v.values()) / 3 ** 0.5:.4f}")
print(f"  점수 평균 표: 두 시드 평균 SK Δ {a2:+.4f} -> 세 시드 평균 SK Δ {a3:+.4f} (차이 {a3 - a2:+.4f})")
EOF
CUR=""
echo "### R4 평가 끝 $(date '+%F %T')"
} 2>&1 | tee "$L/run_r4.log"
