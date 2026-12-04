#!/usr/bin/env bash
# 실험 15-H3m2: H3m(L18A, 풀 전체) Stage 1 가중치에서 Stage 2만 시드 1042로 fold 0~4 (이 PC RTX 3060, nohup). 설계 11장.
# run_h3_gpu.sh를 복사해 바꾼 것: 학습 코드(train_h3.py)는 그대로 쓰고, 시드·작업 폴더·산출 폴더·로그만 바꿈.
#   - NTL_CFG {"lora_stage2_seeds": [1042]}  (H3m은 [42])
#   - 작업 폴더·산출 폴더 out/v15/H3/s1042/ (fold 가중치·조각·oof.npz·h3_gpu_main.json이 여기 생김. H3m 파일은 건드리지 않음)
#   - Stage 1 가중치·탐침·곡선은 out/v15/H3/run_main/의 파일을 심볼릭 링크로 읽기만 함(Stage 1을 다시 돌리지 않음)
# 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v15/H3_qwen8b_l24/run_h3m2_gpu.sh > /dev/null 2>&1 &
# 같은 명령을 다시 돌리면 저장된 fold 가중치·조각에서 이어 합니다. 로그 out/v15/H3/s1042/h3m2_gpu.log.
# 끝 표시: "== H3 MAIN GPU DONE ==", 실패: Traceback 또는 "== H3 FAIL ==".
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
SRC=out/v15/H3/run_main
DST=out/v15/H3/s1042
mkdir -p "$DST"
LOG=$DST/h3m2_gpu.log
for f in ntl_lora_v15h3_stage1.pt probe.json ntl_lora_v15h3_stage1_val.jsonl; do
  [[ -f $SRC/$f ]] || { echo "== H3 FAIL == $SRC/$f 없음 (H3m Stage 1이 끝나야 함)" >> "$LOG"; exit 1; }
  [[ -e $DST/$f ]] || ln -s "$(realpath "$SRC/$f")" "$DST/$f"
done
export NTL_WORK=$DST
export NTL_OUT=$DST
export NTL_CFG='{"lora_stage2_seeds": [1042]}'
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Qwen3-8B-Base}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
{
  echo "[$(date '+%F %T')] run_h3m2_gpu.sh 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL | NTL_CFG $NTL_CFG | Stage 1 $(md5sum "$SRC/ntl_lora_v15h3_stage1.pt" | cut -c1-32)"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
  $PY -u analysis_v15/H3_qwen8b_l24/train_h3.py --stage main --struct L18A
  rc=$?
  [[ $rc -ne 0 ]] && echo "== H3 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  echo "[$(date '+%F %T')] run_h3m2_gpu.sh 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
