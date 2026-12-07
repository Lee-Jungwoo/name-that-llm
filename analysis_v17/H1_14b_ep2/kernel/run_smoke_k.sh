#!/usr/bin/env bash
# v17-H1 커널 틀 CPU 점검 (expq cpu 작업, 저장소 루트에서). 인자: standin(기본, kernel_k_standin) 또는 real(kernel_k). 로그: analysis_v17/H1_14b_ep2/kernel/logs/smoke_k_<판>.log
# 경우 F는 일부러 스레드를 실패시키고 커널이 그 추적을 찍습니다. expq가 로그의 Traceback 낱말을 실패로 보므로 그 낱말만 TRACE-BACK으로 바꿔 적습니다(종료 코드는 그대로).
set -euo pipefail
cd "$(dirname "$0")/../../.."
V=${1:-standin}
D=analysis_v17/H1_14b_ep2/kernel
W=out/v17/H1/kernel_smoke_$V
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
[ "$V" = real ] && export NTL_K_KERNEL=real
echo "### $(date '+%F %T') v17-H1 커널($V) CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v17/H1
KD=$D/kernel_k_standin; [ "$V" = real ] && KD=$D/kernel_k
md5sum analysis_v16/H7_ens14b/kernel_h7/ntl-v16-h7.ipynb $KD/ntl-v17-h1-k.ipynb $D/k_cell_h17.py analysis_v16/H7_ens14b/h7_cell_h14.py
out/venv_torch/venv/bin/python -I -W ignore $D/smoke_k.py "$W" 2>&1 | sed -u "s/Traceback/TRACE-BACK/g"
echo "### v17-H1 커널($V) CPU 점검 끝"
