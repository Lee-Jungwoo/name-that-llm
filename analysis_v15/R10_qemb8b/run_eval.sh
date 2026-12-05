#!/usr/bin/env bash
# v15-R10 평가 (design 7절). 저장소 루트에서 실행합니다. 1코어, 약 0.3GB, 약 2분(r10_verdict.py + 공용 도구 ntl_eval.py 네 번).
# 판정에 쓰는 것은 r10_verdict.py의 "R10 판정 입력" 줄입니다. ntl_eval.py 값은 참고 보고입니다(fold 0 행만, 예산이 다른 v9 자리와의 비교).
# 사용: run_eval.sh [산출물 폴더(기본 out/v15/R10)] [로그 접미사]   (CPU smoke가 작은 모델 산출물로 같은 경로를 돌려 봄: SMOKE=1)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R10_qemb8b
O=${1:-out/v15/R10}
SFX=${2:-}
T=v15r10_qemb8b
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $D/logs $O/eval
LOG=$D/logs/run_eval$SFX.log
echo "### $(date '+%F %T') R10 평가 시작 ($(git rev-parse --short HEAD)) | ntl_eval.py md5 $(md5sum tools/eval/ntl_eval.py | cut -c1-32) | 산출물 $O" | tee $LOG
md5sum $O/ntl_lora_${T}_oof_fold0.npz $O/ntl_lora_${T}_stage1_val.jsonl out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz | tee -a $LOG
.venv/bin/python -I -W ignore $D/r10_verdict.py --val $O/ntl_lora_${T}_stage1_val.jsonl --piece $O/ntl_lora_${T}_oof_fold0.npz \
  --base-out $O/eval/base8b_fold0.npz ${SMOKE:+--smoke} > $D/logs/verdict$SFX.log 2>&1 || { tail -5 $D/logs/verdict$SFX.log; echo "### R10 평가 실패"; exit 1; }
grep -q '^### R10 VERDICT 끝' $D/logs/verdict$SFX.log
cat $D/logs/verdict$SFX.log | tee -a $LOG
for c in qemb8b=$O/ntl_lora_${T}_oof_fold0.npz:oof base8b=$O/eval/base8b_fold0.npz:oof; do
  n=${c%%=*}
  for m in replace add; do
    if [ $m = replace ]; then args="--mode replace --slot lora"; else args="--mode add --take lora --w 0.1,0.2,0.3"; fi
    .venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand $c $args > $D/logs/eval_${n}_$m$SFX.log 2>&1 || { tail -5 $D/logs/eval_${n}_$m$SFX.log; echo "### R10 평가 실패"; exit 1; }
    grep -q '^### NTL_EVAL 끝' $D/logs/eval_${n}_$m$SFX.log
    echo "--- $n $m (fold 0 행만, 참고)" | tee -a $LOG
    grep -E "단독 BA|SK Δ|작은 묶음 경로 Δ|판정 입력|규칙 적용|nested" $D/logs/eval_${n}_$m$SFX.log | tee -a $LOG || true
  done
done
grep '^R10 판정 입력' $D/logs/verdict$SFX.log | tee -a $LOG
echo "### R10 평가 끝" | tee -a $LOG
