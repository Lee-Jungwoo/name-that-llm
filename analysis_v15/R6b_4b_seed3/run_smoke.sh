#!/usr/bin/env bash
# v15-R6b CPU smoke (design 5.1, expq cpu 작업: 1코어, 약 1GB, 약 8분). 저장소 루트에서 실행합니다. 작은 가짜 Qwen3.
# 로그는 expq가 analysis_v15/R6b_4b_seed3/logs/smoke_cpu.log에 씁니다(직접 돌릴 때는 > 로 넘김).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R6b_4b_seed3
W=out/v15/R6b/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p $D/logs
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### R6b SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
{
echo "### $(date '+%F %T') R6b CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W/run" "$W/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run"
for g in S45 REF43; do
  .venv/bin/python $D/make_r6b_run.py name_that_llm_v12_H4.ipynb $W/run/v15r6b_$g.ipynb $g
done
md5sum name_that_llm_v12_H4.ipynb $D/make_r6b_run.py $W/run/*.ipynb
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py "$W/run" "$W/work"
} 2>&1
