#!/usr/bin/env bash
set -euo pipefail
mkdir -p analysis_v12/AUG_pairs/logs out/aug_pairs
trap 'echo "== S5_V12_GEN_EVAL_FAIL (line $LINENO, rc $?) ==" >&2' ERR
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -I -W ignore analysis_v12/AUG_pairs/eval_generated.py \
  --inputs \
    data/aug_pairs/gen_glm-5_3-flash/pilot_nim_glm53flash_t10_p095_n150.parquet \
    data/aug_pairs/gen_glm-5_3-flash/cmp_nim_glm53flash_t10_p095_n30.parquet \
    data/aug_pairs/gen_glm-5_3-flash/cmp_nim_glm53flash_default_n30.parquet \
    data/aug_pairs/gen_gemini-3_6-flash/pilot_ais_g36_default_n20.parquet \
  --out-json out/aug_pairs/v12_nim_pilot_eval.json
