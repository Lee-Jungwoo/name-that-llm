#!/usr/bin/env bash
# 재는 일 v15-R1 (가) 이어 하기 커널의 CPU 점검 (expq cpu 작업). 저장소 루트에서 실행합니다. 로그: analysis_v15/R1_ladder90k/logs/smoke_resume.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R1_ladder90k
W=out/v15/R1/smoke_resume
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') R1 이어 하기 CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v15/R1/run
.venv/bin/python $D/make_r1_kernel.py out/v15/R1/run/r1.ipynb | tail -1
.venv/bin/python $D/make_r1_kernel.py out/v15/R1/run/r1b.ipynb --resume | tail -1
cmp out/v15/R1/run/r1.ipynb $D/kernel/ntl-v15r1-ladder90k.ipynb && echo "커널 v1 폴더 노트북 = 점검 사본"
cmp out/v15/R1/run/r1b.ipynb $D/kernel_b/ntl-v15r1-ladder90k-b.ipynb && echo "이어 하기 커널 폴더 노트북 = 점검 사본"
md5sum out/v15/R1/run/r1.ipynb out/v15/R1/run/r1b.ipynb
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_resume.py out/v15/R1/run/r1.ipynb out/v15/R1/run/r1b.ipynb "$W"
echo "### R1 이어 하기 CPU 점검 끝"
