#!/usr/bin/env bash
# v12-H6 CPU 점검 (expq cpu 작업). 저장소 루트에서 실행합니다. 로그: analysis_v12/H6_qwen8b_lora/logs/cpu_check.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v12/H6_qwen8b_lora
W=out/v12/H6/cpu_check
R=out/v12/H6/run
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') H6 CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W" "$R"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$R"
.venv/bin/python $D/make_v12_H6.py | tail -3
for m in stage1 stage1b stage2; do
  .venv/bin/python $D/make_h6_run.py name_that_llm_v12_H6.ipynb $R/$m.ipynb $m
done
# 커널 폴더의 노트북이 지금 생성한 실행 사본과 같은지 (점검한 것을 그대로 push)
cmp $R/stage1.ipynb $D/kernel_stage1/ntl-v12h6-8b-stage1.ipynb && echo "커널 폴더 K1 노트북 = 점검 사본"
cmp $R/stage2.ipynb $D/kernel_stage2/ntl-v12h6-8b-stage2.ipynb && echo "커널 폴더 K2 노트북 = 점검 사본"
md5sum name_that_llm_v12_H6.ipynb $R/*.ipynb
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/cpu_check.py "$R" "$W"
echo "### H6 CPU 점검 끝"
