#!/usr/bin/env bash
# v15-R11 CPU smoke (design.md 6장). 저장소 루트에서 실행합니다. 1코어, 작은 무작위 DeBERTa. 로그: analysis_v15/R11_xenc_clean_s142/logs/smoke_cpu.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R11_xenc_clean_s142
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p $D/logs out/v15/R11/run
{
echo "### $(date '+%F %T') R11 CPU smoke 시작 ($(git rev-parse --short HEAD))"
.venv/bin/python $D/colab/make_deb_run.py all | grep -E "^== |cells"
md5sum name_that_llm_v14_H22.ipynb out/v14/H22/run/s142.ipynb out/v15/R8/run/clean.ipynb out/v15/R11/run/clean_s142.ipynb out/v14/H22/s2/needed_pairs.parquet \
  out/v14/H22/inputs/glm53_low_texts_pool.parquet data/aug_pairs/matched_v14/pair_gemini37_38_matched_clean.parquet \
  data/aug_pairs/matched_v14/pair_glm53_flash_matched_clean.parquet data/aug_pairs/matched_v14/pair_fable_glm53_matched_clean.parquet \
  data/aug_pairs/matched_v14/pair_fable_glm53flash_matched_clean.parquet data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet \
  out/v15/R8/inputs/r8_cand_sha1.parquet out/v15/R8/inputs/r8_px_texts.parquet out/v15/R8/inputs/r8_px_h41.parquet out/v15/R8/inputs/r8_px_r7.parquet $D/r8_expect.json analysis_v15/R8_xenc_clean/r8_expect.json $D/colab/vm_px.py
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py && echo "### R11 CPU 점검 끝" || { echo "### R11 CPU 점검 실패"; exit 1; }
} 2>&1 | tee $D/logs/smoke_cpu.log
