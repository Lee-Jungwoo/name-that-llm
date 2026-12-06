#!/usr/bin/env bash
# v16-H7 CPU 점검 (expq cpu 작업, 저장소 루트에서). 인자: standin(기본, kernel_h7_standin) 또는 real(kernel_h7). 로그: analysis_v16/H7_ens14b/logs/smoke_h7_<판>.log
# 점검 F는 일부러 스레드를 실패시키고 커널이 그 추적을 찍습니다. expq가 로그의 Traceback 낱말을 실패로 보므로 그 낱말만 TRACE-BACK으로 바꿔 적습니다(종료 코드는 그대로).
set -euo pipefail
cd "$(dirname "$0")/../.."
V=${1:-standin}
D=analysis_v16/H7_ens14b
W=out/v16/H7/smoke_$V
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
[ "$V" = real ] && export NTL_H7_KERNEL=real
echo "### $(date '+%F %T') H7($V) CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v16/H7
KD=$D/kernel_h7_standin; [ "$V" = real ] && KD=$D/kernel_h7
md5sum analysis_v15/H3s_kernel/kernel_b3/ntl-v15-h3s-b3.ipynb $KD/ntl-v16-h7.ipynb $D/h7_cell_h14.py
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_h7.py "$W" 2>&1 | sed -u "s/Traceback/TRACE-BACK/g"
echo "### H7($V) CPU 점검 끝"
