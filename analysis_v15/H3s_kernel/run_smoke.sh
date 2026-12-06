#!/usr/bin/env bash
# v15-H3s CPU 점검 (expq cpu 작업, 저장소 루트에서). 인자: a, b, b2, b3 (b3 틀은 H3S_B3_STANDIN=1). 로그: analysis_v15/H3s_kernel/logs/smoke_cpu_<판>.log
set -euo pipefail
cd "$(dirname "$0")/../.."
V=$1
D=analysis_v15/H3s_kernel
W=out/v15/H3s/smoke_$V
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') H3s($V) CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v15/H3s
KD=$D/kernel_$V
[ "$V" = b3 ] && [ "${H3S_B3_STANDIN:-0}" = 1 ] && KD=$D/kernel_b3_standin   # (b″) 틀(가짜 H9 상수) 점검
md5sum analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb analysis_v15/H3_qwen8b_l24/train_h3.py $KD/ntl-v15-h3s-$V.ipynb $D/h3s_config.json
# (b″) 점검은 스레드 실패를 일부러 내고 그 추적을 찍습니다. expq가 로그의 Traceback 낱말을 실패로 보므로 그 낱말만 TRACE-BACK으로 바꿔 적습니다(종료 코드는 그대로)
if [ "$V" = b3 ]; then
  out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $V "$W" 2>&1 | sed -u "s/Traceback/TRACE-BACK/g"
else
  out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $V "$W"
fi
echo "### H3s($V) CPU 점검 끝"
