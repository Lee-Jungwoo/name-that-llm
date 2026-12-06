#!/usr/bin/env bash
# v16-H1 CPU smoke (design.md 4장). 저장소 루트에서 실행. 작은 30층 Qwen3, gloo 2프로세스, 2코어, 약 30분·최대 약 6GB(추정) -> expq.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v16/H1_8b_l27_kaggle
W=out/v16/H1/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H1 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H1 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "${W:?}"   # 이 smoke가 만드는 폴더만 지움
mkdir -p out/v16/H1
.venv/bin/python $D/make_h1_train.py analysis_v15/H3_qwen8b_l24/train_h3.py out/v16/H1/train_h1_smoke_copy.py
cmp out/v16/H1/train_h1_smoke_copy.py $D/train_h1.py && echo "저장소의 train_h1.py = 지금 만든 사본"
md5sum analysis_v15/H3_qwen8b_l24/train_h3.py $D/make_h1_train.py $D/train_h1.py
H1_SMOKE_FROM=${H1_SMOKE_FROM:-} /usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $D/train_h1.py $W out/v15/H9/smoke/tok8b
