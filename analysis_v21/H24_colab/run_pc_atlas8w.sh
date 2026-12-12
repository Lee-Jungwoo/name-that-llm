#!/usr/bin/env bash
# v21-H24 ATLAS 8B 넓힌 판 PC(S1 08:5x (a)): atlas_pc.py 그대로 — 관문 16행 → GPT source로 top-2 밖 1,737행 → Claude source로 top-3 밖 1,578행(각 낮은 확신 먼저).
# 목적: H49 시간 가드 행 수 근거(몫 곡선: 행을 낮은 확신 순으로 몇 %까지 넣으면 Δ가 어떻게 되나). 판정 아님(측정).
# S1 띄우기:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H24_colab/run_pc_atlas8w.sh > /dev/null 2>&1 &'
# 끝 표시: out/v21/H24/atlas/pcw/run.log 의 '== ATL8PCW DONE' 또는 '== ATL8PCW FAIL: <까닭>'. 산출 out/v21/H24/atlas/pcw/{ref_gpt,ref_claude,gpt_rest,claude_rest}.npy
# 입력(서버가 scp로 미리 둠, git 밖): out/v21/H24/atlas/{atl8_stage1.safetensors, atl_ref16_t4.npz, rows_ref.npy, rows_gpt_rest.npy, rows_claude_rest.npy}
# 상한: GPU가 빈 뒤 2h(timeout; 3,315행 × 5 ≈ 16.6k 통과 × 0.2 s ≈ 55분), 디스크 추가 0(산출 < 1MB). 모델 /home/linux/jw/models/Qwen3-8B-Base(있는 것).
set -u
cd /home/linux/jw/name-that-llm || exit 1
A=out/v21/H24/atlas; OUT=$A/pcw; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
M=/home/linux/jw/models/Qwen3-8B-Base
fail() { echo "== ATL8PCW FAIL: $* ($(date))" >> $L; exit 1; }
echo "== ATL8PCW START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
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
JOBS="--job $A/rows_ref.npy:11,12,13,14,15:$OUT/ref_gpt.npy --job $A/rows_ref.npy:0,1,2,3,4:$OUT/ref_claude.npy --job $A/rows_gpt_rest.npy:11,12,13,14,15:$OUT/gpt_rest.npy --job $A/rows_claude_rest.npy:0,1,2,3,4:$OUT/claude_rest.npy"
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
for f in ('gpt_rest','claude_rest'):
    try: v=np.load('$OUT/'+f+'.npy'); print(f, 'scored', int(np.isfinite(v[:,0]).sum()), '/', len(v))
    except Exception as e: print(f, 'none', e)" >> $L
( cd $OUT && md5sum *.npy ) >> $L
echo "== ATL8PCW DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
