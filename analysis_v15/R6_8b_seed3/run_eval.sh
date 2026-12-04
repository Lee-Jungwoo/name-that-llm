#!/usr/bin/env bash
# v15-R6 평가 (design 6절). 저장소 루트에서 실행합니다. 1코어, 약 0.3GB, 약 7분(ntl_eval.py 더하기 3번 + X 슬롯 3번) -> expq cpu 작업.
# 로그: analysis_v15/R6_8b_seed3/logs/ (eval_s2042, eval_savg3, eval_s42, eval_s1042, b3_avg3x4, b3_c4x4, b3_avg2x4, pair, avg3, seed_stats, run_eval)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R6_8b_seed3
O=out/v15/R6
PY=".venv/bin/python -I -W ignore"
S42=out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz
S1042=out/v15/R3/ntl_lora_v15r3_s1042_oof.npz
S2042=$O/ntl_lora_v15r6_s2042_oof.npz
AVG3=$O/ntl_lora_v15r6_savg3_oof.npz
AVG2=out/v15/R3/ntl_lora_v15r3_savg_oof.npz
C4=out/v15/B3/ctl_4b_savg_oof.npz
X4=out/v15/R4/s_avg4/xenc_scores_avg4.parquet
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $D/logs
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### R6 평가 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') R6 평가 시작 ($(git rev-parse --short HEAD)) | ntl_eval.py md5 $(md5sum tools/eval/ntl_eval.py | cut -c1-32)"
md5sum $S42 $S1042 $S2042 $AVG2 $C4 $X4
# 평균: 먼저 두 시드로 R3 s_avg가 그대로 나오는지 보고(도구 점검), 세 시드 평균을 만듭니다.
$PY $D/avg3.py $O/.avg2_chk.npz s42=$S42 s1042=$S1042 > $D/logs/avg3_chk.log 2>&1
$PY -c "import numpy as np; a=np.load('$O/.avg2_chk.npz'); b=np.load('$AVG2'); assert all(np.array_equal(a[k], b[k]) for k in ('oof','y','fold','ids')); print('avg3.py 점검: 두 시드 평균이 R3 s_avg와 같음')"
rm -f $O/.avg2_chk.npz
$PY $D/avg3.py $AVG3 s42=$S42 s1042=$S1042 s2042=$S2042 > $D/logs/avg3.log 2>&1
grep -q '^### R6 AVG 끝' $D/logs/avg3.log; cat $D/logs/avg3.log
show() { grep -E "단독 BA|^  \[nested|SK Δ|작은 묶음 경로 Δ|규칙 적용|표에 없는" $1; }
# ①·③: 시드별 단독 더하기(s42·s1042는 같은 도구 판으로 다시 계산), 세 시드 평균
for c in s2042=$S2042 s_avg3=$AVG3 s42=$S42 s1042=$S1042; do
  n=${c%%=*}; n=${n/_/}
  $PY tools/eval/ntl_eval.py --cand $c --mode add --take lora --w 0.1,0.2,0.3 --save $O/p_$n.npz > $D/logs/eval_$n.log 2>&1
  grep -q '^### NTL_EVAL 끝' $D/logs/eval_$n.log
  echo "--- $c"; show $D/logs/eval_$n.log
done
# ②: B3 다시(X 슬롯 = R4 네 시드 평균). 8Bavg3, 대조 C4avg, 그리고 보고용 8Bavg2(S1 12-05 값 +0.0093 재현)
for c in avg3x4:8Bavg3=$AVG3 c4x4:C4avg=$C4 avg2x4:8Bavg=$AVG2; do
  n=${c%%:*}; cand=${c#*:}
  $PY tools/eval/ntl_eval.py --cand $cand --mode add --take lora --w 0.1,0.2,0.3,0.4 --xslot H22avg4=$X4 --save $O/p_$n.npz > $D/logs/b3_$n.log 2>&1
  grep -q '^### NTL_EVAL 끝' $D/logs/b3_$n.log
  echo "--- B3 $cand + X4"; show $D/logs/b3_$n.log
done
# 짝 차이: 먼저 B3 폴더의 저장분으로 pair.log 값이 그대로 나오는지(도구 점검), 그다음 이번 구성
$PY $D/pair2.py 8bx=out/v15/B3/p_8bx.npz:c4x=out/v15/B3/p_c4x.npz > $D/logs/pair_chk.log 2>&1
grep -q '^8bx - c4x: +0.0056 \[-0.0030, +0.0141\] P 0.914 fold 4/5 fix 73/brk 58' $D/logs/pair_chk.log && echo "pair2.py 점검: B3 pair.log의 8bx - c4x 줄과 같음"
$PY $D/pair2.py avg3x4=$O/p_avg3x4.npz:c4x4=$O/p_c4x4.npz avg2x4=$O/p_avg2x4.npz:c4x4=$O/p_c4x4.npz avg3x4=$O/p_avg3x4.npz:avg2x4=$O/p_avg2x4.npz \
  avg3x4=$O/p_avg3x4.npz:V11=$O/p_avg3x4.npz@base c4x4=$O/p_c4x4.npz:V11=$O/p_c4x4.npz@base savg3=$O/p_savg3.npz:s42=$O/p_s42.npz > $D/logs/pair.log 2>&1
grep -q '^### R6 PAIR 끝' $D/logs/pair.log; cat $D/logs/pair.log
$PY $D/seed_stats.py s42=$D/logs/eval_s42.log s1042=$D/logs/eval_s1042.log s2042=$D/logs/eval_s2042.log > $D/logs/seed_stats.log 2>&1
grep -q '^### R6 STATS 끝' $D/logs/seed_stats.log; cat $D/logs/seed_stats.log
echo "### R6 평가 끝"
