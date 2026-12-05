#!/usr/bin/env bash
# 재는 일 v15-R15 CPU 점검 C1 (design.md 5장). 저장소 루트에서 실행합니다. 로그: analysis_v15/R15_h3m_proxy/logs/smoke_cpu.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R15_h3m_proxy
W=out/v15/R15/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') R15 CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
md5sum analysis_v15/H3_qwen8b_l24/train_h3.py $D/r15_infer.py out/v15/R15/inputs/r15_inputs.parquet out/v15/R15/inputs/r15_pc_ref.npz
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py "$W" 2> >(grep -E "Maximum resident|Elapsed|Exit status" >&2)
