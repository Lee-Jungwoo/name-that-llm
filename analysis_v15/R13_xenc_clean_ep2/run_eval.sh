#!/usr/bin/env bash
# v15-R11 평가 (design.md 5장). 저장소 루트에서 실행합니다. 1코어, 0.5GB. 평가 식은 tools/eval/ntl_eval.py와 proxy_boot.py, 커널 셀 원문(r8lib)만 씁니다.
# 사용: run_eval.sh oof    # ①② 평균 표(avg2) + ntl_eval --xslot 5회 + 짝 단위 정확도(p0_eval). 약 1.5분
#       run_eval.sh h3m    # ② H3m 교체 + X 슬롯(clean avg2 / 원 avg2), 보고만. 약 3.5분
#       run_eval.sh proxy  # ③ 대리 표본 B에서 점수가 더한 몫(clean avg2, clean s142 단독), 보고만. 약 2분
# 로그: analysis_v15/R11_xenc_clean_s142/logs/{avg2,ntl_eval_*,p0_eval_clean_s142,proxy_eval_*}.log, 요약 logs/run_eval_<단계>.log. 산출: out/v15/R11/eval/, out/v15/R11/s_avg2/
# R11_LOGS·R11_OUT·R11_S142_DIR은 도구 점검(dry)용 덮어쓰기입니다.
set -uo pipefail
cd "$(dirname "$0")/../.."
STAGE=${1:?단계: oof | h3m | proxy}
D=analysis_v15/R11_xenc_clean_s142; L=${R11_LOGS:-$D/logs}; O=${R11_OUT:-out/v15/R11}; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $L $O/eval $O/s_avg2
N=${R11_S142_DIR:-out/v15/R11/clean}                    # R11 clean seed 142 (이 실행)
C142=$N/xenc_scores_clean_s142.parquet
C42=out/v15/R8/clean/xenc_scores_clean.parquet          # R8 clean seed 42 (읽기만)
S142=out/v14/H22/s142/xenc_scores_s142.parquet          # 원 seed 142
OAVG=out/v14/H22/s_avg/xenc_scores_avg.parquet          # 원 두 시드 평균 (s42 + s142)
AVG2=$O/s_avg2/xenc_scores_clean_avg2.parquet
H3M=out/v15/H3/oof.npz
rc=0
{
echo "### $(date '+%F %T') R11 평가 $STAGE 시작 ($(git rev-parse --short HEAD))"
for f in $C142 $C42 $S142 $OAVG; do [ -s $f ] || { echo "없음: $f"; echo "### R11 EVAL $STAGE 실패"; exit 1; }; done
md5sum tools/eval/ntl_eval.py tools/eval/proxy_boot.py analysis_v14/H22_pair_xenc/h22lib.py analysis_v15/R4_xenc_seed3/avg3.py $D/r8lib.py analysis_v15/R8_xenc_clean/r8lib.py $C142 $C42 $S142 $OAVG
ev() { local n=$1; shift; /usr/bin/time -v $PY tools/eval/ntl_eval.py "$@" --save $O/eval/sk_$n.npz > $L/ntl_eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/ntl_eval_$n.log || rc=1
       echo "--- $n"; grep -E "재분배한 슬롯 [0-9]+ / X [0-9]+ \(|T_\(p,k\)|게이트 \+ Sinkhorn\(SK\) 0|SK 예측이|※" $L/ntl_eval_$n.log | head -8
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/ntl_eval_$n.log; }
case $STAGE in
oof)
  # ② 평균 표: (R8 clean s42 + R11 clean s142) / 2. R4의 도구를 그대로 부름(키·id·needed·true_pair 같음 확인, 점수 열만 평균)
  $PY analysis_v15/R4_xenc_seed3/avg3.py --tables $C42 $C142 --out $AVG2 \
    --val_tables out/v15/R8/clean/val_scores_clean.parquet $N/val_scores_clean_s142.parquet --val_out $O/s_avg2/val_scores_clean_avg2.parquet > $L/avg2.log 2>&1 || rc=1
  grep -E "s  .*표 1 − 표 2|s_s1h|점검:|저장:|검증 짝 대칭화|^###" $L/avg2.log; md5sum $AVG2
  ev clean_s142 --xslot clean_s142=$C142      # ① 판정 값
  ev h22s142 --xslot h22s142=$S142            # ① 원 seed 142, 같은 도구 판으로 다시
  ev clean_avg2 --xslot clean_avg2=$AVG2      # ② clean 두 시드 평균
  ev h22avg2 --xslot h22avg2=$OAVG            # ② 견줄 값: 원 두 시드 평균
  ev clean_s42 --xslot clean=$C42             # R8 clean seed 42 (R8 로그 +0.0082와 같은지)
  /usr/bin/time -v timeout 280 $PY analysis_v14/H22_pair_xenc/p0_eval.py --scores $C142 --val $N/val_scores_clean_s142.parquet --times $N/times_clean_s142.json \
    --json_out $O/eval/p0_clean_s142.json > $L/p0_eval_clean_s142.log 2>&1 || echo "(p0_eval 종료 코드 $? : 보고용 진단, 평가 성공 여부에 넣지 않음)"
  grep -E "^  4쌍 합|^  진짜 짝 합|검증 짝\(풀" $L/p0_eval_clean_s142.log
  echo "--- ① 차이 (판정 입력 줄의 출력값끼리)"
  $PY - "$L" <<'PYEOF'
import re, sys
L = sys.argv[1]
def sk(name):
    t = open(f"{L}/ntl_eval_{name}.log", encoding="utf-8").read().split("== 판정 입력")[1]
    return float(re.search(r"SK Δ ([+-]\d\.\d{4})", t).group(1))
c142, o142, c42, a2, oa2 = sk("clean_s142"), sk("h22s142"), sk("clean_s42"), sk("clean_avg2"), sk("h22avg2")
O42, R8D = 0.0052, 0.0030  # 원 seed 42 SK Δ와 R8의 차이 (analysis_v15/R8_xenc_clean/logs/ntl_eval_h22s42.log, design.md 1장)
d = round(c142 - o142, 4)
print(f"  clean seed 142 SK Δ {c142:+.4f} | 원 seed 142 SK Δ {o142:+.4f} | 차이₁₄₂ {d:+.4f} (R8의 차이 {R8D:+.4f}: clean seed 42 {c42:+.4f} − 원 seed 42 {O42:+.4f})")
print(f"  clean 두 시드 단독 평균 {(c42 + c142) / 2:+.4f} | 원 두 시드 단독 평균 {(O42 + o142) / 2:+.4f} | 점수 평균 표: clean avg2 {a2:+.4f}, 원 avg2 {oa2:+.4f}")
reading = "짝 빼기가 OOF X 이득을 올림(두 시드)" if d >= 0.0020 else "R8의 +0.0030은 학습 잡음 몫"
print(f"판정 입력 ①: 차이₁₄₂ = {c142:+.4f} − ({o142:+.4f}) = {d:+.4f} (문턱 ≥ +0.0020) → 미리 적은 해석 \"{reading}\"")
PYEOF
  [ $? = 0 ] || rc=1
  ;;
h3m)
  [ -s $AVG2 ] || { echo "없음: $AVG2 (oof 단계를 먼저)"; echo "### R11 EVAL $STAGE 실패"; exit 1; }
  md5sum $H3M $AVG2
  ev h3m_clean_avg2 --cand H3m=$H3M --mode replace --slot lora --xslot clean_avg2=$AVG2   # ② 보고만
  ev h3m_h22avg2 --cand H3m=$H3M --mode replace --slot lora --xslot h22avg2=$OAVG         # 견줄 값 (12-05 기록 +0.0104)
  ;;
proxy)
  [ -s $AVG2 ] || { echo "없음: $AVG2 (oof 단계를 먼저)"; echo "### R11 EVAL $STAGE 실패"; exit 1; }
  P42=out/v15/R8/clean/r8_pxs_h41.parquet,out/v15/R8/px/r8_pxs_r7.parquet,out/v15/R8/clean/r8_pxs_r7.parquet   # R8 clean seed 42 (r7 표는 R8 추론만 실행이 냄. 없는 것은 건너뜀)
  P142=$N/r8_pxs_h41.parquet,$N/r8_pxs_r7.parquet,out/v15/R11/px/r8_pxs_r7.parquet
  md5sum out/v15/R8/clean/r8_pxs_*.parquet out/v15/R8/px/r8_pxs_*.parquet $N/r8_pxs_*.parquet out/v15/R11/px/r8_pxs_*.parquet 2>/dev/null
  # ③ clean 두 시드 평균 (보고만)
  /usr/bin/time -v $PY $D/r11_proxy_eval.py --label "clean avg2" --scores s42=$P42 --scores s142=$P142 --oof $AVG2 --orig mean --tag avg2 --out $O/eval > $L/proxy_eval_avg2.log 2>&1 || rc=1
  grep -E "^(PASS|FAIL)|보고 입력\[|통과하지 못한|### R11" $L/proxy_eval_avg2.log
  # 함께 보고: clean seed 142 단독
  /usr/bin/time -v $PY $D/r11_proxy_eval.py --label "clean s142" --scores s142=$P142 --oof $C142 --orig 1 --tag s142 --out $O/eval > $L/proxy_eval_s142.log 2>&1 || rc=1
  grep -E "^FAIL|보고 입력\[|통과하지 못한|### R11" $L/proxy_eval_s142.log
  ;;
*) echo "모르는 단계 $STAGE"; rc=1;;
esac
[ $rc = 0 ] && echo "### R11 EVAL $STAGE 끝 $(date '+%F %T')" || echo "### R11 EVAL $STAGE 실패"
} 2>&1 | tee $L/run_eval_$STAGE.log
grep -q "^### R11 EVAL $STAGE 끝" $L/run_eval_$STAGE.log
