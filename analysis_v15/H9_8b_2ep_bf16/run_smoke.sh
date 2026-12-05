#!/usr/bin/env bash
# v15-H9 CPU smoke (design.md 5장). 저장소 루트에서 실행합니다. 작은 무작위 Qwen3, 1코어.
# 사용: bash analysis_v15/H9_8b_2ep_bf16/run_smoke.sh > analysis_v15/H9_8b_2ep_bf16/logs/smoke_cpu.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H9_8b_2ep_bf16
W=out/v15/H9/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H9 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H9 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W/run" "$W/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run"
# 실제 8B 토크나이저(공식 revision 49e3418f, 가중치 없음). 없을 때만 받고, md5는 smoke_cpu.py가 v15-H3 기록과 비교합니다.
T=$W/tok8b; mkdir -p $T
for f in tokenizer.json tokenizer_config.json; do
  [ -s $T/$f ] || curl -sL --max-time 120 -o $T/$f "https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/$f"
done
.venv/bin/python $D/make_h9_run.py analysis_v15/H3_qwen8b_l24/train_h3.py $W/run/train_h9_run.py
md5sum analysis_v15/H3_qwen8b_l24/train_h3.py $D/make_h9_run.py $W/run/train_h9_run.py
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $W/run/train_h9_run.py $W/work $T
