#!/usr/bin/env bash
# 재는 일 v15-R9b CPU smoke (design.md 4.1절). 저장소 루트에서 실행합니다. 작은 가짜 Qwen3, 1코어.
# 사용: bash analysis_v15/R9b_h3m_seed3/run_smoke.sh > analysis_v15/R9b_h3m_seed3/logs/smoke_cpu.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R9b_h3m_seed3
W=out/v15/R9b/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### R9b SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') R9b CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W/run" "$W/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run"
# 실제 8B 토크나이저(공식 revision 49e3418f, 가중치 없음). 없을 때만 받고, md5는 smoke_cpu.py가 v15-H3 기록과 비교합니다.
T=$W/tok8b; mkdir -p $T
for f in tokenizer.json tokenizer_config.json; do
  [ -s $T/$f ] || curl -sL --max-time 120 -o $T/$f "https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/$f"
done
.venv/bin/python $D/make_r9b_run.py analysis_v15/H3_qwen8b_l24/train_h3.py $W/run/train_r9b_run.py
md5sum analysis_v15/H3_qwen8b_l24/train_h3.py $D/make_r9b_run.py $W/run/train_r9b_run.py
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $W/run/train_r9b_run.py $W/work $T
