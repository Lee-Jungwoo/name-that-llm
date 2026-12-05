#!/usr/bin/env bash
# 실험 v15-H6c CPU smoke (design.md 3장). 저장소 루트에서 실행합니다. 작은 가짜 Qwen3, 1코어.
# 사용: bash analysis_v15/H6c_colab/run_smoke.sh > analysis_v15/H6c_colab/logs/smoke_cpu.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H6c_colab
W=out/v15/H6c/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H6c SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H6c CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W/run" "$W/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run"
# 실제 Qwen3-14B-Base 토크나이저(공식 revision 0b0bd373, 가중치 없음). 없을 때만 받고, md5는 smoke_cpu.py가 PC 설계 2.1절과 비교합니다.
T=$W/tok14b; mkdir -p $T
for f in tokenizer.json tokenizer_config.json; do
  [ -s $T/$f ] || curl -sL --max-time 120 -o $T/$f "https://huggingface.co/Qwen/Qwen3-14B-Base/resolve/0b0bd3732e2c374d483664439ea334928b65f304/$f"
done
.venv/bin/python $D/make_h6c_run.py $D/pc_h6/train_h6.py $W/run/train_h6c_run.py
md5sum $D/pc_h6/train_h6.py $D/make_h6c_run.py $W/run/train_h6c_run.py $D/train_h6c_run.py
cmp $W/run/train_h6c_run.py $D/train_h6c_run.py && echo "저장소의 train_h6c_run.py = 지금 만든 사본"
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $W/run/train_h6c_run.py $W/work $T
