#!/usr/bin/env bash
# v21-H24 ATLAS 8B fp16 PC판(S1 07:5x): atlas_pc.py(층 두 묶음 번갈아, fp16 그대로) — 관문 16행 → Claude 1,121행 → GPT 962행 거꾸로(높은 확신 끝부터;
# Colab 세션 h는 GPT 낮은 확신부터 → Claude, 둘을 합침). 관문 · 판정 문턱은 design ATLAS 카드 그대로.
# S1 띄우기:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H24_colab/run_pc_atlas8.sh > /dev/null 2>&1 &'
# 끝 표시: out/v21/H24/atlas/pc/run.log 의 '== ATL8PC DONE' 또는 '== ATL8PC FAIL: <까닭>'. 산출 out/v21/H24/atlas/pc/{ref_gpt,ref_claude,claude_pc,gpt_pc}.npy
# 입력(서버가 scp로 미리 둠, git 밖): out/v21/H24/atlas/{atl8_stage1.safetensors, atl_ref16_t4.npz, rows_ref.npy, rows_claude.npy, rows_gpt_rev.npy}
# 상한: GPU가 빈 뒤 2h(timeout), 디스크 추가 0(산출 < 1MB). 모델 /home/linux/jw/models/Qwen3-8B-Base(있는 것).
set -u
cd /home/linux/jw/name-that-llm || exit 1
A=out/v21/H24/atlas; OUT=$A/pc; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
M=/home/linux/jw/models/Qwen3-8B-Base
fail() { echo "== ATL8PC FAIL: $* ($(date))" >> $L; exit 1; }
echo "== ATL8PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GPU 빌 때까지(최대 6h): 메모리 < 1500 MiB ∧ 다른 venv-ntl python 없음(이 스크립트는 bash라 안 걸림), 2분 잇달아
W0=$(date +%s); FREE=0
while :; do
  USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  OTHER=$(pgrep -u "$(id -u)" -f "venv-ntl/bin/python" | grep -vx "$$" | wc -l)
  if [ "${USED:-99999}" -lt 1500 ] && [ "$OTHER" -eq 0 ]; then FREE=$((FREE + 1)); else FREE=0; fi
  [ $FREE -ge 2 ] && break
  [ $(( $(date +%s) - W0 )) -gt $((6 * 3600)) ] && fail "GPU 6h 동안 안 빔 (${USED} MiB)"
  [ $(( ($(date +%s) - W0) % 300 )) -lt 60 ] && echo "wait GPU ${USED} MiB, other py ${OTHER} $(date +%H:%M)" >> $L
  sleep 60
done
echo "gpu free ${USED} MiB $(date)" >> $L
T0=$(date +%s)
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L; [ "$U" -lt 75 ] || fail "disk ${U}%"
chk() { [ "$(sha256sum $1 2>/dev/null | cut -d' ' -f1)" = "$2" ] || fail "sha256 $1"; }
chk data/name-that-llm/train.csv 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
chk $A/atl8_stage1.safetensors bfc1d332c72602c685c81e0325d37f5936d7ed8943cc5bf5ba6be9b69e14c37a
chk $A/atl_ref16_t4.npz 1acf6b396870d8f8c6184c2d12cc518954ad687172b8424eacde330dccc27b7f
[ -f $M/model.safetensors.index.json ] || fail "no $M"
free -g | head -2 >> $L
JOBS="--job $A/rows_ref.npy:11,12,13,14,15:$OUT/ref_gpt.npy --job $A/rows_ref.npy:0,1,2,3,4:$OUT/ref_claude.npy --job $A/rows_claude.npy:0,1,2,3,4:$OUT/claude_pc.npy --job $A/rows_gpt_rev.npy:11,12,13,14,15:$OUT/gpt_pc.npy"
timeout $((120 * 60)) $PY -u analysis_v21/H24_colab/atlas_pc.py data/name-that-llm/train.csv $M $A/atl8_stage1.safetensors $JOBS --budget $((112 * 60)) --bs 8 --chunk 64 --split 18 >> $OUT/main.log 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  G=$($PY -I analysis_v21/H24_colab/atlas_gate.py $A/atl_ref16_t4.npz $OUT 2>&1 | tail -1)
  case "$G" in "GATE PASS"*) echo "$G $(date)" >> $L; break;; "GATE FAIL"*) echo "$G $(date) → 멈춤" >> $L; kill $PID; break;; esac
  sleep 30
done
wait $PID; RC=$?; echo "atlas exit $RC $(date)" >> $L; grep -E "rows \||budget|DONE|Error|loaded" $OUT/main.log | tail -4 >> $L
grep -q "GATE PASS" $L || fail "gate (위 줄)"
$PY -I -c "
import numpy as np
for f in ('claude_pc','gpt_pc'):
    try: v=np.load('$OUT/'+f+'.npy'); print(f, 'scored', int(np.isfinite(v[:,0]).sum()), '/', len(v))
    except Exception as e: print(f, 'none', e)" >> $L
( cd $OUT && md5sum *.npy ) >> $L
echo "== ATL8PC DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
