#!/usr/bin/env bash
# 실험 v18-H8 CPU smoke (design.md 6장). 저장소 루트에서 실행. 작은 64층 Qwen3.5 VLM, 1코어, 약 30~40분·최대 약 2GB(추정) -> expq.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v18/H8_27b
W=out/v18/H8/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H8x SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H8x CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "${W:?}"   # 이 smoke가 만드는 폴더만 지움
mkdir -p out/v18/H8
.venv/bin/python $D/make_h8x_run.py analysis_v15/H11_14b_lr1e4_50/train_h11_run.py $W.run.py
cmp $W.run.py $D/train_h8x_run.py && echo "저장소의 train_h8x_run.py = 지금 만든 사본"
rm -f $W.run.py
/usr/bin/time -v out/venv_torch/venv/bin/python -I -W ignore $D/smoke_cpu.py $D/train_h8x_run.py $W out/v18/H8/tok $D/hf_meta/meta.json $D/prep_text_ckpt.py
