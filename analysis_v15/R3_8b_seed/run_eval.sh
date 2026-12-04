#!/usr/bin/env bash
# v15-R3 평가 (design 7절). 저장소 루트에서 실행합니다. 1코어, 약 0.2GB, 약 3분(공용 도구 ntl_eval.py 세 번 + 평균 만들기).
# 로그: analysis_v15/R3_8b_seed/logs/eval_s1042.log, eval_savg.log, eval_s42.log(같은 도구 판으로 다시 계산한 seed 42), avg_seeds.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R3_8b_seed
O=out/v15/R3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $D/logs
echo "### $(date '+%F %T') R3 평가 시작 ($(git rev-parse --short HEAD)) | ntl_eval.py md5 $(md5sum tools/eval/ntl_eval.py | cut -c1-32)" | tee $D/logs/run_eval.log
md5sum out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz $O/ntl_lora_v15r3_s1042_oof.npz | tee -a $D/logs/run_eval.log
.venv/bin/python -I -W ignore $D/avg_seeds.py > $D/logs/avg_seeds.log 2>&1
grep -q '^### R3 AVG 끝' $D/logs/avg_seeds.log
for c in s1042=$O/ntl_lora_v15r3_s1042_oof.npz s_avg=$O/ntl_lora_v15r3_savg_oof.npz s42=out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz; do
  n=${c%%=*}; n=${n/_/}
  .venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand $c --mode add --take lora --w 0.1,0.2,0.3 > $D/logs/eval_$n.log 2>&1
  grep -q '^### NTL_EVAL 끝' $D/logs/eval_$n.log
  echo "--- $c" | tee -a $D/logs/run_eval.log
  grep -E "단독 BA|^  \[nested|SK Δ|작은 묶음 경로 Δ|규칙 적용" $D/logs/eval_$n.log | tee -a $D/logs/run_eval.log
done
cat $D/logs/avg_seeds.log | tee -a $D/logs/run_eval.log
echo "### R3 평가 끝" | tee -a $D/logs/run_eval.log
