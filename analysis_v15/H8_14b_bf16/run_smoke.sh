#!/usr/bin/env bash
# 실험 v15-H8 CPU smoke (design.md 8장). 저장소 루트에서 실행합니다. 작은 가짜 Qwen3, 1코어, 약 25분·최대 약 1.7GB(추정, H6c smoke 실측 기준) -> expq.
# 사용: bash analysis_v15/H8_14b_bf16/run_smoke.sh   (로그는 expq 요청의 log 경로)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H8_14b_bf16
W=out/v15/H8/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H8 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H8 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "${W:?}/run" "${W:?}/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run" "$W/tok14b"
# 실제 Qwen3-14B-Base 토크나이저(공식 revision 0b0bd373, 가중치 없음): H6c smoke가 받아 둔 것을 복사(md5는 smoke_cpu.py가 확인)
for f in tokenizer.json tokenizer_config.json; do [ -s $W/tok14b/$f ] || cp out/v15/H6c/smoke/tok14b/$f $W/tok14b/$f; done
.venv/bin/python analysis_v15/H6c_colab/make_h6c_run.py analysis_v15/H6c_colab/pc_h6/train_h6.py $W/run/train_h6c_run.py
.venv/bin/python $D/make_h8_run.py $W/run/train_h6c_run.py $W/run/train_h8_run.py
md5sum $W/run/train_h6c_run.py $D/make_h8_run.py $W/run/train_h8_run.py $D/train_h8_run.py
cmp $W/run/train_h8_run.py $D/train_h8_run.py && echo "저장소의 train_h8_run.py = 지금 만든 사본"
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $W/run/train_h8_run.py $W/work $W/tok14b
