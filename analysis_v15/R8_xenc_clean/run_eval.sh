#!/usr/bin/env bash
# v15-R8 평가 (design.md 6장). 저장소 루트에서 실행합니다. 1코어, 0.5GB, 1분 안. 평가 식은 tools/eval/ntl_eval.py와 proxy_boot.py, 커널 셀 원문(r8lib)만 씁니다.
# 로그: analysis_v15/R8_xenc_clean/logs/ntl_eval_{clean,h22s42,zero}.log, proxy_eval.log. 산출: out/v15/R8/eval/
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R8_xenc_clean; L=$D/logs; O=out/v15/R8/eval; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $L $O
CLEAN=out/v15/R8/clean/xenc_scores_clean.parquet; S42=out/v14/H22/s42/xenc_scores_s42.parquet
[ -s $CLEAN ] || { echo "없음: $CLEAN"; exit 1; }
[ -s $O/xenc_scores_zero.parquet ] || $PY -c "
import pandas as pd
d = pd.read_parquet('$S42')
for c in ('s', 's_gem', 's_glm', 's_fg53', 's_fgfl'): d[c] = 0.0
d['s'] = d['s'].astype('float32'); d.to_parquet('$O/xenc_scores_zero.parquet', index=False)"
md5sum tools/eval/ntl_eval.py tools/eval/proxy_boot.py analysis_v14/H22_pair_xenc/h22lib.py $CLEAN $S42 out/v15/R8/clean/r8_pxs_*.parquet out/v15/R8/px/r8_pxs_*.parquet 2>/dev/null
rc=0
for x in clean=$CLEAN h22s42=$S42 zero=$O/xenc_scores_zero.parquet; do
  n=${x%%=*}
  /usr/bin/time -v $PY tools/eval/ntl_eval.py --xslot $x --save $O/sk_$n.npz > $L/ntl_eval_$n.log 2>&1 || rc=1
  echo "--- $n"; grep -E "재분배한 슬롯 [0-9]+ / X [0-9]+ \(|T_\(p,k\)|게이트 \+ Sinkhorn\(SK\) 0|SK 예측이|작은 묶음 경로 Δ \(|규칙 적용|※" $L/ntl_eval_$n.log | head -8
done
/usr/bin/time -v $PY $D/r8_proxy_eval.py --oof $CLEAN --out $O > $L/proxy_eval.log 2>&1 || rc=1
grep -E "^(PASS|FAIL)|판정 입력:|### R8" $L/proxy_eval.log
[ $rc = 0 ] && echo "### R8 EVAL 끝" || { echo "### R8 EVAL 실패"; exit 1; }
