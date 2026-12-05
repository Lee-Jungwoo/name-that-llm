#!/usr/bin/env bash
# v15-H9 CPU smoke 2부: 1부(run_smoke.sh)가 expq 시간 제한에 걸려 C 끝(T9 fold 4·끝 표시)과 V·D·E·F를 못 돌았을 때, 1부 A 뒤 복사본(wP → wV·wD·wE·wF)과 wA로 C2·V·D·E·F만 돌립니다.
# 실행 사본은 지금 make_h9_run.py로 다시 만듭니다(커밋판). 1부 폴더는 지우지 않습니다.
# 사용: bash analysis_v15/H9_8b_2ep_bf16/run_smoke2.sh > analysis_v15/H9_8b_2ep_bf16/logs/smoke_cpu_part2.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H9_8b_2ep_bf16
W=out/v15/H9/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H9 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H9 CPU smoke 2부 시작 ($(git rev-parse --short HEAD))"
pgrep -f "[s]moke_cpu.py $W/run/train_h9_run.py $W/work $W/tok8b$" && { echo "1부가 아직 돕니다"; exit 1; }
.venv/bin/python $D/make_h9_run.py analysis_v15/H3_qwen8b_l24/train_h3.py $W/run/train_h9_run.py
md5sum analysis_v15/H3_qwen8b_l24/train_h3.py $D/make_h9_run.py $W/run/train_h9_run.py
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $W/run/train_h9_run.py $W/work $W/tok8b part2
