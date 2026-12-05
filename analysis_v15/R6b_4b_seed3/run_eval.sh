#!/usr/bin/env bash
# v15-R6b 평가 (design 6절). 저장소 루트에서 실행합니다. 1코어, 약 0.5GB, 약 6분(ntl_eval.py 더하기 4번 + X 슬롯 1~3번) -> expq cpu 작업.
# 로그: analysis_v15/R6b_4b_seed3/logs/ (eval_s45, eval_s43, eval_s44, eval_cavg3, b3_c4avg3x4, pair, avg3, avg3_chk, pair_chk, seed_stats, run_eval)
# 평균은 analysis_v15/R6_8b_seed3/avg3.py, 짝 차이는 analysis_v15/R6_8b_seed3/pair2.py를 그대로 부릅니다(고치지 않음).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R6b_4b_seed3
R6=analysis_v15/R6_8b_seed3
O=out/v15/R6b
PY=".venv/bin/python -I -W ignore"
S43=out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz
S44=out/v12/H4/s44/ntl_lora_v12h4_s44_oof.npz
S45=$O/ntl_lora_v15r6b_s45_oof.npz
C3=$O/ctl_4b_savg3_oof.npz
C2=out/v15/B3/ctl_4b_savg_oof.npz
B8=out/v15/R6/ntl_lora_v15r6_savg3_oof.npz
X4=out/v15/R4/s_avg4/xenc_scores_avg4.parquet
P8=out/v15/R6/p_avg3x4.npz     # R6가 남긴 B3(8B s_avg3 + X4)의 SK 예측
PC2=out/v15/R6/p_c4x4.npz      # R6가 남긴 대조(4B 두 시드 평균 + X4)의 SK 예측
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $D/logs
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### R6b 평가 실패 (종료 코드 $rc)"; fi' EXIT
TOOL_MD5=$(md5sum tools/eval/ntl_eval.py | cut -c1-32)
echo "### $(date '+%F %T') R6b 평가 시작 ($(git rev-parse --short HEAD)) | ntl_eval.py md5 $TOOL_MD5 (R6 때 3606383a20e9e607f51993439bd883c0)"
md5sum $S43 $S44 $S45 $C2 $B8 $X4 $P8 $PC2
# 0. 도구 점검: avg3.py로 s43·s44를 평균하면 S1의 두 시드 대조(ctl_4b_savg_oof.npz)와 같아야 함
$PY $R6/avg3.py $O/.avg2_chk.npz s43=$S43 s44=$S44 > $D/logs/avg3_chk.log 2>&1
$PY -c "import numpy as np; a=np.load('$O/.avg2_chk.npz'); b=np.load('$C2'); assert all(np.array_equal(a[k], b[k]) for k in ('oof','y','fold','ids')); print('avg3.py 점검: s43·s44 평균이 out/v15/B3/ctl_4b_savg_oof.npz와 같음')"
rm -f $O/.avg2_chk.npz
# 1. 대조 세 시드 평균 로짓 ctl_s_avg3
$PY $R6/avg3.py $C3 s43=$S43 s44=$S44 s45=$S45 > $D/logs/avg3.log 2>&1
grep -q '^### R6 AVG 끝' $D/logs/avg3.log; cat $D/logs/avg3.log
show() { grep -E "단독 BA|^  \[nested|SK Δ|작은 묶음 경로 Δ|규칙 적용|표에 없는" $1; }
# 2. ② 시드별 단독 더하기(s43·s44는 같은 도구 판으로 다시 계산), 세 시드 평균(보고만)
for c in s45=$S45 s43=$S43 s44=$S44 cavg3=$C3; do
  n=${c%%=*}
  $PY tools/eval/ntl_eval.py --cand $c --mode add --take lora --w 0.1,0.2,0.3 --save $O/p_$n.npz > $D/logs/eval_$n.log 2>&1
  grep -q '^### NTL_EVAL 끝' $D/logs/eval_$n.log
  echo "--- $c"; show $D/logs/eval_$n.log
done
# 3. ① 대조(4B 세 시드 평균 + X4)
$PY tools/eval/ntl_eval.py --cand C4avg3=$C3 --mode add --take lora --w 0.1,0.2,0.3,0.4 --xslot H22avg4=$X4 --save $O/p_c4avg3x4.npz > $D/logs/b3_c4avg3x4.log 2>&1
grep -q '^### NTL_EVAL 끝' $D/logs/b3_c4avg3x4.log
echo "--- 대조 C4avg3 + X4"; show $D/logs/b3_c4avg3x4.log
# 4. 짝 도구·저장분 점검: R6 저장분 둘로 R6 값이 그대로 나오는지
$PY $R6/pair2.py avg3x4=$P8:c4x4=$PC2 > $D/logs/pair_chk.log 2>&1
if grep -q '^avg3x4 - c4x4: +0.0067 \[-0.0015, +0.0159\] P 0.955 fold 4/5 fix 76/brk 58' $D/logs/pair_chk.log; then
  echo "pair2.py 점검: R6 pair.log의 avg3x4 - c4x4 줄과 같음"
else
  echo "pair2.py 점검: R6 값과 다름"; cat $D/logs/pair_chk.log; exit 1
fi
# 공용 도구가 R6 때와 다른 판이면 B3 쪽(8B s_avg3 + X4)과 두 시드 대조도 지금 판으로 다시 계산해 짝을 맞춥니다.
if [ "$TOOL_MD5" != 3606383a20e9e607f51993439bd883c0 ]; then
  echo "ntl_eval.py가 R6 때와 다른 판입니다. B3(8Bavg3 + X4)와 두 시드 대조를 지금 판으로 다시 계산합니다."
  for c in avg3x4:8Bavg3=$B8 c4x4:C4avg=$C2; do
    n=${c%%:*}; cand=${c#*:}
    $PY tools/eval/ntl_eval.py --cand $cand --mode add --take lora --w 0.1,0.2,0.3,0.4 --xslot H22avg4=$X4 --save $O/p_$n.npz > $D/logs/b3_$n.log 2>&1
    grep -q '^### NTL_EVAL 끝' $D/logs/b3_$n.log
    echo "--- (다시 계산) $cand + X4"; show $D/logs/b3_$n.log
  done
  P8=$O/p_avg3x4.npz; PC2=$O/p_c4x4.npz
fi
# 5. ① 짝 차이: B3(8B 세 시드 + X4) − 대조(4B 세 시드 + X4). 뒤 줄들은 보고만.
PC3=$O/p_c4avg3x4.npz
$PY $R6/pair2.py avg3x4=$P8:c4avg3x4=$PC3 avg3x4=$P8:c4x4=$PC2 c4avg3x4=$PC3:c4x4=$PC2 c4avg3x4=$PC3:V11=$PC3@base avg3x4=$P8:V11=$P8@base \
  cavg3=$O/p_cavg3.npz:s45=$O/p_s45.npz > $D/logs/pair.log 2>&1
grep -q '^### R6 PAIR 끝' $D/logs/pair.log; cat $D/logs/pair.log
# 6. ② 세 시드 단독 더하기의 평균과 표본 SD
$PY $D/seed_stats.py s43=$D/logs/eval_s43.log s44=$D/logs/eval_s44.log s45=$D/logs/eval_s45.log > $D/logs/seed_stats.log 2>&1
grep -q '^### R6b STATS 끝' $D/logs/seed_stats.log; cat $D/logs/seed_stats.log
echo "### R6b 평가 끝"
