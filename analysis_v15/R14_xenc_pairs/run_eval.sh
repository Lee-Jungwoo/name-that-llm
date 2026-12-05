#!/usr/bin/env bash
# v15-R14 평가 (design.md 6장). 저장소 루트에서. 1코어. DRY=1이면 가짜 표(make_dry.py)로 도구만 점검(out/v15/R14/dry/).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R14_xenc_pairs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "${DRY:-0}" = 1 ]; then
  .venv/bin/python -I -W ignore $D/make_dry.py
  S=out/v15/R14/dry; E=out/v15/R14/dry/eval; MARK="R14 EVAL DRY"
else
  # 받은 뒤 점검: 틀림이 "네 쌍 학습 전 점수 s_s1h" 한 줄뿐이면 계속(추론 행 15,368 대 R8 14,344라 길이 정렬 묶음이 달라 fp16 자릿수 차이, result.md 3장). 그 밖의 틀림은 멈춤.
  .venv/bin/python -I $D/check_recv.py > $D/logs/check_recv_eval.log 2>&1 || true
  cat $D/logs/check_recv_eval.log
  grep -q "### R14 받은 뒤 점검 끝" $D/logs/check_recv_eval.log || { [ "$(grep -c '점검\] 틀림' $D/logs/check_recv_eval.log)" = 1 ] && grep -q '점검\] 틀림: 네 쌍 학습 전 점수 s_s1h' $D/logs/check_recv_eval.log; } || { echo "### R14 EVAL 실패: 받은 뒤 점검"; exit 1; }
  S=out/v15/R14/clean; E=out/v15/R14/eval; MARK="R14 EVAL"
fi
mkdir -p $E
echo "### ① R14 일곱 쌍 X 슬롯 (ntl_eval, r14lib)"
.venv/bin/python -I -W ignore $D/ntl_eval_r14.py --xslot pairs7=$S/xenc_scores_pairs7.parquet --save $E/sk_pairs7.npz
echo "### ① R8 clean s42 네 쌍 X 슬롯 (ntl_eval 그대로)"
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --xslot clean=out/v15/R8/clean/xenc_scores_clean.parquet --save $E/sk_r8clean.npz
echo "### ① 나눠 보기: R14 표의 네 쌍만 (ntl_eval 그대로)"
.venv/bin/python -I -c "import pandas as pd; d=pd.read_parquet('$S/xenc_scores_pairs7.parquet'); d[d.pair.isin(['gem','glm','fg53','fgfl'])].to_parquet('$E/xenc_scores_pairs7_old4.parquet', index=False)"
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --xslot pairs7old4=$E/xenc_scores_pairs7_old4.parquet
echo "### ② 대리"
.venv/bin/python -I -W ignore $D/r14_proxy_eval.py --r14-oof $S/xenc_scores_pairs7.parquet \
  --r14-px $S/r8_pxs_h41.parquet,$S/r8_pxs_r7.parquet,$S/r8_pxs_r14new.parquet --out $E --tag pairs7
echo "### $MARK 끝"
