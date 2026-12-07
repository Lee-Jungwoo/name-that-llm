#!/bin/bash
# v18-H1: GPU 세션을 잡을 때까지 순서대로 요청합니다(사용자 결정 12-06: A100 > L4 > T4. v18-H1은 A100 기본, R15·R21 가뭄이면 GPUS="L4"로 L4 VM 하나 — design.md 4·9장; T4는 bf16 학습이라 안 씀).
# 시도마다 colab 출력 원문을 $S/logs/gpu_tries.log에 남깁니다(거절 문구 기록). 성공하면 종류를 출력하고 끝납니다.
# 사용: S=<작업 폴더> GPUS="A100 A100" get_gpu.sh   (v15-R3 get_gpu.sh 복사, 세션 이름 ntl-v18h1)
C=~/.local/bin/colab; SES=${SES:-ntl-v18h1}; mkdir -p $S/logs; L=$S/logs/gpu_tries.log
i=0
for gpu in ${GPUS:-A100 A100}; do
  i=$((i+1))
  echo "[$(date '+%F %T')] try $i: $gpu" | tee -a $L
  COLAB_CLI_REQUEST_TIMEOUT=330 COLAB_CLI_ASSIGN_RETRIES=0 $C new -s $SES --gpu $gpu 2>&1 | grep -v "version\|update\|silence" | tail -8 | tee -a $L
  if $C sessions 2>&1 | grep -q "$SES"; then
    echo "[$(date '+%F %T')] OK $gpu" | tee -a $L; $C sessions 2>&1 | grep -v "version\|update\|silence" | tee -a $L; exit 0
  fi
  $C sessions 2>&1 | grep "\[?\]"   # 고아 세션 확인
  sleep 20
done
echo "[$(date '+%F %T')] FAILED all tries" | tee -a $L; exit 1
