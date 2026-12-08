#!/usr/bin/env bash
# 실험 v18-H9 CPU smoke (v17-H1 run_smoke.sh 복사; design.md 7장). 저장소 루트에서 실행.
# 작은 40층 Qwen3, 1코어, 약 60분·최대 약 1.7GB(추정) -> expq.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v18/H9_14b_ep3
H8D=analysis_v15/H8_14b_bf16
W=out/v18/H9/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### v18-H9 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') v18-H9 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "${W:?}/run" "${W:?}/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run" "$W/tok"
# Qwen3 공식 토크나이저(H6 PC 설계 2.1절 md5와 같은 파일, 가중치 없음). md5는 smoke_cpu.py가 확인
for f in tokenizer.json tokenizer_config.json; do [ -s $W/tok/$f ] || cp out/v15/H9/smoke/tok8b/$f $W/tok/$f; done
.venv/bin/python $H8D/make_h6c_run.py $H8D/pc_h6/train_h6.py $W/run/train_h6c_run.py
.venv/bin/python $H8D/make_h8_run.py $W/run/train_h6c_run.py $W/run/train_h8_run.py
.venv/bin/python $H8D/make_h8b_run.py $W/run/train_h8_run.py $W/run/train_h8b_run.py
.venv/bin/python analysis_v15/H11_14b_lr1e4_50/make_h11_run.py $W/run/train_h8b_run.py $W/run/train_h11_run.py
.venv/bin/python analysis_v17/H1_14b_ep2/make_v17h1_run.py $W/run/train_h11_run.py $W/run/train_v17h1_run.py
.venv/bin/python $D/make_v18h9_run.py $W/run/train_v17h1_run.py $W/run/train_v18h9_run.py
cmp $W/run/train_v18h9_run.py $D/train_v18h9_run.py && echo "저장소의 train_v18h9_run.py = 지금 만든 사본"
/usr/bin/time -v out/venv_torch/venv/bin/python -I -W ignore $D/smoke_cpu.py $W/run/train_v18h9_run.py $W/work $W/tok
