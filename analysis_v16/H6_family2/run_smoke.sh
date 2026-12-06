#!/usr/bin/env bash
# v16-H6 CPU smoke (design.md 7장). 저장소 루트에서 실행합니다. 작은 무작위 Mistral(32층), 1코어.
# 사용: bash analysis_v16/H6_family2/run_smoke.sh > analysis_v16/H6_family2/logs/smoke_cpu.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v16/H6_family2
W=out/v16/H6/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### V16H6 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') V16H6 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W/run" "$W/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run"
# 공식 Mistral-7B-v0.3 토크나이저(revision caa1feb0, 가중치 없음). 없을 때만 받고, md5는 smoke_cpu.py가 design.md 2.1 기록과 비교합니다.
T=out/v16/H6/tok_mistral; mkdir -p $T
for f in tokenizer.json tokenizer_config.json special_tokens_map.json tokenizer.model; do
  [ -s $T/$f ] || curl -sL --max-time 120 -o $T/$f "https://huggingface.co/mistralai/Mistral-7B-v0.3/resolve/caa1feb0e54d415e2df31207e5f4e273e33509b1/$f"
done
.venv/bin/python $D/make_v16h6_run.py analysis_v15/H3_qwen8b_l24/train_h3.py $W/run/train_v16h6_run.py
md5sum analysis_v15/H3_qwen8b_l24/train_h3.py analysis_v16/H3_8b_l24_pub/make_v16h3_run.py $D/make_v16h6_run.py $W/run/train_v16h6_run.py
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $W/run/train_v16h6_run.py $W/work $T
