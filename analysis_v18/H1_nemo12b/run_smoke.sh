#!/usr/bin/env bash
# v18-H1 CPU smoke (design.md 7장). 저장소 루트에서 실행합니다. 작은 무작위 Nemo 꼴(40층, 5개 조각), 1코어. 끝에 풀 토큰 길이(tok_stats.py, 기록).
# 사용: bash analysis_v18/H1_nemo12b/run_smoke.sh > analysis_v18/H1_nemo12b/logs/smoke_cpu.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v18/H1_nemo12b
W=out/v18/H1/smoke
PYT=out/v11/H4/smoke/venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### V18H1 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') V18H1 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W/run" "$W/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run"
# 공식 Mistral-Nemo-Base-2407 토크나이저·config·index(revision a4477a2f, 가중치 없음). 없을 때만 받고, md5는 smoke_cpu.py가 design.md 2장 기록과 비교합니다.
T=out/v18/H1/tok_nemo; mkdir -p $T
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json model.safetensors.index.json; do
  [ -s $T/$f ] || curl -sL --max-time 120 -o $T/$f "https://huggingface.co/mistralai/Mistral-Nemo-Base-2407/resolve/a4477a2f977929a969745b69bbd62e03043551a5/$f"
done
.venv/bin/python $D/make_v18h1_run.py analysis_v15/H3_qwen8b_l24/train_h3.py $W/run/train_v18h1_run.py
md5sum analysis_v15/H3_qwen8b_l24/train_h3.py analysis_v16/H3_8b_l24_pub/make_v16h3_run.py analysis_v16/H6_family2/make_v16h6_run.py $D/make_v18h1_run.py $W/run/train_v18h1_run.py
/usr/bin/time -v $PYT -I -W ignore $D/smoke_cpu.py $W/run/train_v18h1_run.py $W/work $T $D/trim_index.py
echo "### $(date '+%F %T') 풀 토큰 길이 (기록)"
$PYT -I -W ignore $D/tok_stats.py $T
