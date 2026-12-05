#!/usr/bin/env bash
# 실험 v15-H8 판정 입력 E1~E4 (design.md 7장). 저장소 루트에서. 서버 .venv, 1코어, 각 약 1.5분.
# 사용: bash analysis_v15/H8_14b_bf16/run_eval.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
L=analysis_v15/H8_14b_bf16/logs; E=out/v15/H8/eval; mkdir -p $L $E
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=".venv/bin/python -I -W ignore"
md5sum out/v15/H8/oof.npz out/v15/H3/oof.npz tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py
$PY tools/eval/ntl_eval.py --cand H8=out/v15/H8/oof.npz:oof --mode replace --slot lora --save $E/p_h8_replace.npz > $L/h8_eval_replace.log 2>&1   # E1 판정
$PY tools/eval/ntl_eval.py --cand H3m=out/v15/H3/oof.npz:oof --mode replace --slot lora --save $E/p_h3m_replace.npz > $L/h3m_eval_replace_save.log 2>&1   # E2
.venv/bin/python -W ignore analysis_v15/R6_8b_seed3/pair2.py H8=$E/p_h8_replace.npz:H3m=$E/p_h3m_replace.npz > $L/h8_pair.log 2>&1   # E3 (읽기만)
$PY tools/eval/ntl_eval.py --cand H8=out/v15/H8/oof.npz:oof --mode add --take lora --w 0.1,0.2,0.3 > $L/h8_eval_add.log 2>&1   # E4
for f in h8_eval_replace h3m_eval_replace_save h8_pair h8_eval_add; do echo "== $f"; tail -8 $L/$f.log; done
echo "### H8 EVAL 끝"
