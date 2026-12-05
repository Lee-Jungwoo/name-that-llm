#!/usr/bin/env bash
# v15-R14 CPU smoke (design.md 6장). 저장소 루트에서 실행합니다. 1코어, 작은 무작위 DeBERTa. 로그: analysis_v15/R14_xenc_pairs/logs/smoke_cpu.log
# (analysis_v15/R11_xenc_clean_s142/run_smoke.sh 사본: 실행 사본·입력 목록만 R14 것으로)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R14_xenc_pairs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p $D/logs out/v15/R14/run
{
echo "### $(date '+%F %T') R14 CPU smoke 시작 ($(git rev-parse --short HEAD))"
.venv/bin/python $D/colab/make_deb_run.py all | grep -E "^== |cells"
md5sum name_that_llm_v14_H22.ipynb out/v15/R8/run/clean.ipynb out/v15/R14/run/pairs7.ipynb out/v14/H22/s2/needed_pairs.parquet out/v15/R14/inputs/*.parquet \
  out/v14/H22/inputs/glm53_low_texts_pool.parquet data/aug_pairs/matched_v14/*.parquet \
  out/v15/R8/inputs/r8_cand_sha1.parquet out/v15/R8/inputs/r8_px_texts.parquet out/v15/R8/inputs/r8_px_h41.parquet out/v15/R8/inputs/r8_px_r7.parquet $D/r14_expect.json $D/colab/vm_px.py
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py && echo "### R14 CPU 점검 끝" || { echo "### R14 CPU 점검 실패"; exit 1; }
} 2>&1 | tee $D/logs/smoke_cpu.log
