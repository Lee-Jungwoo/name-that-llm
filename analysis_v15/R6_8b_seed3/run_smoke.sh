#!/usr/bin/env bash
# v15-R6 CPU smoke (design 5.1, expq cpu 작업: 1코어, 약 1GB, 약 9분). 저장소 루트에서 실행합니다. 작은 가짜 Qwen3.
# 로그는 expq가 analysis_v15/R6_8b_seed3/logs/smoke_cpu.log에 씁니다(직접 돌릴 때는 > 로 넘김).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R6_8b_seed3
W=out/v15/R6/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p $D/logs
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### R6 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
{
echo "### $(date '+%F %T') R6 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W/run" "$W/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run"
# 실제 8B 토크나이저(공식 revision 49e3418f, 가중치 없음). 없을 때만 받고, md5는 smoke_cpu.py가 v15-H3 기록과 비교합니다.
T=out/v15/R6/tok8b; mkdir -p $T
for f in tokenizer.json tokenizer_config.json; do
  [ -s $T/$f ] || curl -sL --max-time 120 -o $T/$f "https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/$f"
done
for g in S2042 REF42; do
  .venv/bin/python $D/make_r6_run.py name_that_llm_v12_H6.ipynb $W/run/v15r6_$g.ipynb $g
done
md5sum name_that_llm_v12_H6.ipynb $D/make_r6_run.py $W/run/*.ipynb
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py "$W/run" "$W/work"
} 2>&1
