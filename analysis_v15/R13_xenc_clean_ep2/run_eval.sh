#!/usr/bin/env bash
# v15-R13 평가 (design.md 5장). 저장소 루트에서 실행합니다. 1코어, 0.5GB. 평가 식은 tools/eval/ntl_eval.py와 proxy_boot.py, 커널 셀 원문(r8lib)만 씁니다.
# (analysis_v15/R11_xenc_clean_s142/run_eval.sh 사본에서 표 이름·① 식·② 짝 차이를 R13 것으로 바꿈)
# 사용: run_eval.sh oof    # ① ntl_eval --xslot (ep2, R8 clean s42) + 보고만(1 epoch 끝, 평균 표 둘) + p0_eval. 약 2분
#       run_eval.sh e1     # 보고만(판정 아님): 1 epoch 끝 표로 ①② 같은 식 (2 epoch을 VM 둘로 나눌 때 먼저 냄). 약 4분
#       run_eval.sh proxy  # ② 대리 표본 B 짝 차이 (v15 + X[ep2]) − (v15 + X[R8 clean s42]) + 보고만(1 epoch 끝 같은 차이). 약 4분
# 로그: analysis_v15/R13_xenc_clean_ep2/logs/{avg_*,ntl_eval_*,p0_eval_*,proxy_eval_*}.log, 요약 logs/run_eval_<단계>.log. 산출: out/v15/R13/eval/, out/v15/R13/s_avg/
# R13_LOGS·R13_OUT·R13_DIR은 도구 점검(dry)용 덮어쓰기입니다(R13_E2·R13_E1·R13_PX·R13_PXE1로 표 이름도 덮어씀).
set -uo pipefail
cd "$(dirname "$0")/../.."
STAGE=${1:?단계: oof | e1 | proxy}
D=analysis_v15/R13_xenc_clean_ep2; L=${R13_LOGS:-$D/logs}; O=${R13_OUT:-out/v15/R13}; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $L $O/eval $O/s_avg
N=${R13_DIR:-out/v15/R13/clean}                          # R13 clean 2 epoch seed 42 (이 실행)
E2=${R13_E2:-$N/xenc_scores_clean_ep2.parquet}; E1=${R13_E1:-$N/xenc_scores_clean_ep2_e1.parquet}
V2=${R13_V2:-$N/val_scores_clean_ep2.parquet}; V1=${R13_V1:-$N/val_scores_clean_ep2_e1.parquet}; TJ=$N/times_clean_ep2.json
PX2=${R13_PX:-$N/r8_pxs_h41.parquet,$N/r8_pxs_r7.parquet}; PX1=${R13_PXE1:-$N/r8_pxs_e1_h41.parquet,$N/r8_pxs_e1_r7.parquet}
C42=out/v15/R8/clean/xenc_scores_clean.parquet           # R8 clean seed 42 (읽기만, 견줄 값)
C142=out/v15/R11/clean/xenc_scores_clean_s142.parquet    # R11 clean seed 142 (읽기만, 평균 표 보고용)
P42=out/v15/R8/clean/r8_pxs_h41.parquet,out/v15/R8/px/r8_pxs_r7.parquet   # R8 clean seed 42 대리 순서쌍 (h41은 학습 실행, r7은 R8 추론만 실행)
A42=$O/s_avg/xenc_scores_clean_s42_ep2.parquet; A142=$O/s_avg/xenc_scores_clean_s142_ep2.parquet
rc=0
{
echo "### $(date '+%F %T') R13 평가 $STAGE 시작 ($(git rev-parse --short HEAD))"
NEED="$E2 $E1 $C42 $C142"; [ $STAGE = e1 ] && NEED="$E1 $C42"
for f in $NEED; do [ -s $f ] || { echo "없음: $f"; echo "### R13 EVAL $STAGE 실패"; exit 1; }; done
md5sum tools/eval/ntl_eval.py tools/eval/proxy_boot.py analysis_v14/H22_pair_xenc/h22lib.py analysis_v15/R4_xenc_seed3/avg3.py $D/r8lib.py analysis_v15/R8_xenc_clean/r8lib.py $NEED
ev() { local n=$1; shift; /usr/bin/time -v $PY tools/eval/ntl_eval.py "$@" --save $O/eval/sk_$n.npz > $L/ntl_eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/ntl_eval_$n.log || rc=1
       echo "--- $n"; grep -E "재분배한 슬롯 [0-9]+ / X [0-9]+ \(|T_\(p,k\)|게이트 \+ Sinkhorn\(SK\) 0|SK 예측이|※" $L/ntl_eval_$n.log | head -8
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/ntl_eval_$n.log; }
case $STAGE in
oof)
  ev clean_ep2 --xslot clean_ep2=$E2          # ① 판정 값
  ev clean_s42 --xslot clean=$C42             # ① 견줄 값: R8 clean s42 (R8 로그 +0.0082와 같은지)
  ev clean_ep2_e1 --xslot clean_ep2_e1=$E1    # 보고만: 같은 실행 1 epoch 끝 (LR 일정이 R8과 다름)
  # 보고만: 평균 표 둘 (R4의 도구 그대로: 키·id·needed·true_pair 같음 확인, 점수 열만 평균)
  $PY analysis_v15/R4_xenc_seed3/avg3.py --tables $C42 $E2 --out $A42 --no_val > $L/avg_s42_ep2.log 2>&1 || rc=1
  $PY analysis_v15/R4_xenc_seed3/avg3.py --tables $C142 $E2 --out $A142 --no_val > $L/avg_s142_ep2.log 2>&1 || rc=1
  grep -hE "점검:|저장:|^###" $L/avg_s42_ep2.log $L/avg_s142_ep2.log; md5sum $A42 $A142
  ev avg_s42_ep2 --xslot avg_s42_ep2=$A42
  ev avg_s142_ep2 --xslot avg_s142_ep2=$A142
  for t in ep2:$E2:$V2 ep2_e1:$E1:$V1; do IFS=: read n s v <<< "$t"
    /usr/bin/time -v timeout 280 $PY analysis_v14/H22_pair_xenc/p0_eval.py --scores $s --val $v --times $TJ \
      --json_out $O/eval/p0_clean_$n.json > $L/p0_eval_clean_$n.log 2>&1 || echo "(p0_eval $n 종료 코드 $? : 보고용 진단, 평가 성공 여부에 넣지 않음)"
    echo "--- p0 $n"; grep -E "^  4쌍 합|^  진짜 짝 합|검증 짝\(풀" $L/p0_eval_clean_$n.log; done
  echo "--- ① 차이 (판정 입력 줄의 출력값끼리)"
  $PY - "$L" <<'PYEOF'
import re, sys
L = sys.argv[1]
def sk(name):
    t = open(f"{L}/ntl_eval_{name}.log", encoding="utf-8").read().split("== 판정 입력")[1]
    return float(re.search(r"SK Δ ([+-]\d\.\d{4})", t).group(1))
e2, c42, e1, a42, a142 = sk("clean_ep2"), sk("clean_s42"), sk("clean_ep2_e1"), sk("avg_s42_ep2"), sk("avg_s142_ep2")
d = round(e2 - c42, 4)
print(f"  2 epoch SK Δ {e2:+.4f} | R8 clean s42 SK Δ {c42:+.4f} (기록 +0.0082) | 보고만: 1 epoch 끝 {e1:+.4f} (2 epoch − 1 epoch 끝 {e2 - e1:+.4f}, LR 일정이 R8과 다름), "
      f"평균 표 s42 + ep2 {a42:+.4f}, s142 + ep2 {a142:+.4f}")
reading = "2 epoch가 OOF X 이득을 올림" if d >= 0.0030 else ("2 epoch가 OOF X 이득을 낮춤" if d <= -0.0030 else "못 가림")
print(f"판정 입력 ①: 차이_ep = {e2:+.4f} − ({c42:+.4f}) = {d:+.4f} (문턱 ±0.0030) → 미리 적은 해석 \"{reading}\"")
PYEOF
  [ $? = 0 ] || rc=1
  ;;
e1)
  ev clean_ep2_e1 --xslot clean_ep2_e1=$E1    # 보고만: 1 epoch 끝 (LR 일정이 R8과 다름: cosine이 2,656스텝에 맞춰져 1 epoch 끝 LR이 최고값의 약 0.59배)
  ev clean_s42 --xslot clean=$C42             # 견줄 값: R8 clean s42
  /usr/bin/time -v timeout 280 $PY analysis_v14/H22_pair_xenc/p0_eval.py --scores $E1 --val $V1 --times $TJ \
    --json_out $O/eval/p0_clean_ep2_e1.json > $L/p0_eval_clean_ep2_e1.log 2>&1 || echo "(p0_eval e1 종료 코드 $? : 보고용 진단)"
  echo "--- p0 ep2_e1"; grep -E "^  4쌍 합|^  진짜 짝 합|검증 짝\(풀" $L/p0_eval_clean_ep2_e1.log
  $PY - "$L" <<'PYEOF'
import re, sys
L = sys.argv[1]
def sk(name):
    t = open(f"{L}/ntl_eval_{name}.log", encoding="utf-8").read().split("== 판정 입력")[1]
    return float(re.search(r"SK Δ ([+-]\d\.\d{4})", t).group(1))
e1, c42 = sk("clean_ep2_e1"), sk("clean_s42")
print(f"보고 ① (1 epoch 끝, 판정 아님): {e1:+.4f} − ({c42:+.4f}) = {round(e1 - c42, 4):+.4f} (R8 clean s42 기록 +0.0082)")
PYEOF
  [ $? = 0 ] || rc=1
  md5sum ${P42//,/ } ${PX1//,/ } 2>/dev/null
  /usr/bin/time -v $PY $D/r13_proxy_eval.py --label "clean ep2 1 epoch 끝" --scores e1=$PX1 --oof $E1 --orig 0 \
    --ref s42=$P42 --ref-oof $C42 --ref-label "R8 clean s42" --tag ep2_e1 --out $O/eval > $L/proxy_eval_ep2_e1.log 2>&1 || rc=1
  grep -E "^FAIL|보고 입력\[|판정 입력|통과하지 못한|### R13" $L/proxy_eval_ep2_e1.log
  ;;
proxy)
  md5sum ${P42//,/ } ${PX2//,/ } ${PX1//,/ } 2>/dev/null
  # ② 판정 입력: ep2 대 R8 clean s42
  /usr/bin/time -v $PY $D/r13_proxy_eval.py --label "clean ep2" --scores ep2=$PX2 --oof $E2 --orig 0 \
    --ref s42=$P42 --ref-oof $C42 --ref-label "R8 clean s42" --judge --tag ep2 --out $O/eval > $L/proxy_eval_ep2.log 2>&1 || rc=1
  grep -E "^FAIL|보고 입력\[|판정 입력|통과하지 못한|### R13" $L/proxy_eval_ep2.log
  # 보고만: 1 epoch 끝 대 R8 clean s42
  /usr/bin/time -v $PY $D/r13_proxy_eval.py --label "clean ep2 1 epoch 끝" --scores e1=$PX1 --oof $E1 --orig 0 \
    --ref s42=$P42 --ref-oof $C42 --ref-label "R8 clean s42" --tag ep2_e1 --out $O/eval > $L/proxy_eval_ep2_e1.log 2>&1 || rc=1
  grep -E "^FAIL|보고 입력\[|판정 입력|통과하지 못한|### R13" $L/proxy_eval_ep2_e1.log
  ;;
*) echo "모르는 단계 $STAGE"; rc=1;;
esac
[ $rc = 0 ] && echo "### R13 EVAL $STAGE 끝 $(date '+%F %T')" || echo "### R13 EVAL $STAGE 실패"
} 2>&1 | tee $L/run_eval_$STAGE.log
grep -q "^### R13 EVAL $STAGE 끝" $L/run_eval_$STAGE.log
