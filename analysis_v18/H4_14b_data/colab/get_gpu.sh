#!/bin/bash
# 실험 v15-H8 (H6c colab/get_gpu.sh 복사, 세션 이름·GPU 기본값만 바꿈): GPU 세션을 잡을 때까지 순서대로 요청합니다. 성공하면 종류를 출력하고 끝납니다.
# 사용: GPUS="L4 L4" get_gpu.sh 2>&1 | tee -a out/v18/H4/vmlogs/get_gpu_main_vm<N>.log   (거절 문구를 그대로 남김. v18-H4 Colab은 L4(또는 A100)만: bf16 sm>=8, T4 불가 (design.md 덧붙임 12-09))
C=~/.local/bin/colab; SES=${SES:-ntl-v18h4}
i=0
for gpu in ${GPUS:-L4 L4}; do
  i=$((i+1))
  echo "[$(date '+%F %T')] try $i: $gpu"
  COLAB_CLI_REQUEST_TIMEOUT=330 COLAB_CLI_ASSIGN_RETRIES=0 $C new -s $SES --gpu $gpu 2>&1 | grep -v "^$" | tail -5
  if $C sessions 2>&1 | grep -q "$SES"; then
    echo "[$(date '+%F %T')] OK $gpu"; $C sessions 2>&1 | grep -v "version\|update\|silence"; exit 0
  fi
  $C sessions 2>&1 | grep "\[?\]"   # 고아 세션 확인
  sleep 20
done
echo "[$(date '+%F %T')] FAILED all tries"; exit 1
