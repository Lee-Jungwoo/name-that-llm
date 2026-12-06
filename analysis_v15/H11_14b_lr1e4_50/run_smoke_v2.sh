#!/usr/bin/env bash
# 실험 v15-H11 2판 CPU smoke (design.md 12장: 학습 EMA 조건). 사용: run_smoke_v2.sh <G|B> (작업 폴더가 따로라 둘을 함께 돌릴 수 있음). 저장소 루트에서 실행. 작은 40층 Qwen3, 1코어, 약 30분·최대 약 1.7GB(추정) -> expq.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H11_14b_lr1e4_50
H8D=analysis_v15/H8_14b_bf16
W=out/v15/H11/smoke2_$1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H11 2판 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H11 2판 CPU smoke 시작 $1 ($(git rev-parse --short HEAD))"
rm -rf "${W:?}/run" "${W:?}/work"   # 이 smoke가 만드는 폴더만 지움
mkdir -p "$W/run" "$W/tok"
# Qwen3 공식 토크나이저(H6 PC 설계 2.1절 md5와 같은 파일, 가중치 없음). md5는 smoke_cpu.py가 확인
for f in tokenizer.json tokenizer_config.json; do [ -s $W/tok/$f ] || cp out/v15/H9/smoke/tok8b/$f $W/tok/$f; done
.venv/bin/python $H8D/make_h6c_run.py $H8D/pc_h6/train_h6.py $W/run/train_h6c_run.py
.venv/bin/python $H8D/make_h8_run.py $W/run/train_h6c_run.py $W/run/train_h8_run.py
.venv/bin/python $H8D/make_h8b_run.py $W/run/train_h8_run.py $W/run/train_h8b_run.py
.venv/bin/python $D/make_h11_run.py $W/run/train_h8b_run.py $W/run/train_h11_run.py
cmp $W/run/train_h11_run.py $D/train_h11_run.py && echo "저장소의 train_h11_run.py = 지금 만든 사본"
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu_v2.py $W/run/train_h11_run.py $W/work $W/tok $1
