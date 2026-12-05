#!/usr/bin/env bash
# 실험 v15-H6c P0 판정 입력(design.md 5장)과 참고 SK(fold 0 행만). 저장소 루트에서. 서버 .venv, 1코어, 약 2분.
# 사용: bash analysis_v15/H6c_colab/run_eval_p0.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
L=analysis_v15/H6c_colab/logs; mkdir -p $L out/v15/H6c/eval
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
md5sum out/v15/H6c/h6_p0_fold0_logits.npz out/v15/H6c/h6_p0_L42.npz out/v15/H6c/run_p0/ntl_lora_v15h6_stage1_val.jsonl tools/eval/ntl_eval.py
.venv/bin/python -I analysis_v15/H6c_colab/p0_decision_h6c.py > $L/h6c_p0_decision.log 2>&1; cat $L/h6c_p0_decision.log
# 참고(판정에 안 씀): fold 0 540행만 넣은 교체 SK Δ (같은 예산 8B fold 0 교체 −0.0241과 나란히)
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand H6c_p0=out/v15/H6c/h6_p0_L42.npz:oof --mode replace --slot lora > $L/h6c_p0_eval_replace.log 2>&1
tail -12 $L/h6c_p0_eval_replace.log
echo "### H6c P0 EVAL 끝"
