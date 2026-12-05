#!/usr/bin/env bash
# v15-R10 CPU smoke (design 5.1, expq cpu 작업: 1코어, 약 2GB, 약 12분). 저장소 루트에서 실행합니다. 작은 가짜 Qwen3 + 실제 토크나이저.
# 로그는 expq가 analysis_v15/R10_qemb8b/logs/smoke_cpu.log에 씁니다(직접 돌릴 때는 > 로 넘김).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R10_qemb8b
W=out/v15/R10/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p $D/logs
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### R10 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
{
echo "### $(date '+%F %T') R10 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W/run" "$W/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run"
# 토크나이저·config(가중치 없음): Qwen3-Embedding-8B 공식 revision 1d8ad4ca, 비교용 Qwen3-8B-Base revision 49e3418f. 없을 때만 받습니다(md5는 prep·smoke가 확인).
T=out/v15/R10/tok; mkdir -p $T/base $T/emb
for f in tokenizer.json tokenizer_config.json; do
  [ -s $T/base/$f ] || curl -sL --max-time 120 -o $T/base/$f "https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/$f"
  [ -s $T/emb/$f ] || curl -sL --max-time 120 -o $T/emb/$f "https://huggingface.co/Qwen/Qwen3-Embedding-8B/resolve/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af/$f"
done
grep -q '^### R10 PREP 끝' $D/logs/prep_r10.log   # prep_r10.py(기대값 r10_expect.json)가 먼저 돌았어야 함
for g in S1 S2; do
  .venv/bin/python $D/make_r10_run.py name_that_llm_v12_H6.ipynb $W/run/v15r10_$g.ipynb $g
done
md5sum name_that_llm_v12_H6.ipynb $D/make_r10_run.py $D/r10lib.py $D/r10_expect.json $W/run/*.ipynb
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py "$W/run" "$W/work"
} 2>&1
