#!/bin/bash
# v21-H24 ATLAS 8B GLM · Kimi · Qwen source 17, 9, 10, 16 P0 VM (fp16 판; 관문은 GPT · Claude 16행으로 적재 확인): Qwen3-8B-Base fp16, 임베딩 · lm_head CPU + atl8_stage1 → 관문 16행(GPT 5 · Claude 5 source) → GPT 행(rows_gpt) · Claude 행(rows_claude) 점수, 낮은 확신 먼저.
# 하드 50분. 관문 FAIL이면 멈춤. 못 다 하면 out npy(NaN = 아직)를 받아 다음 세션에서 남은 행만(ROWS_SUFFIX).
cd /content/h24 || exit 1; mkdir -p out/atl; L=out/run_atlas8oth.log; T0=$(date +%s); SFX=${SFX:-a}
echo "== ATL8OTH START $(date) $(nvidia-smi --query-gpu=name --format=csv,noheader) sfx $SFX" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/content/m/Qwen3-8B-Base
timeout 12m python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B-Base', allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json'], local_dir='$M')" >> out/dl_atl.log 2>&1 || { echo "== ATL8OTH FAIL: download $(date)" >> $L; exit 1; }
md5sum atl8_stage1.safetensors train.csv atlas_member2_q.py rows_*.npy >> $L
JOBS="--job rows_oth_$SFX.npy:17,9,10,16:out/atl/oth_$SFX.npy"
[ "$SFX" = a ] && JOBS="--job rows_ref.npy:11,12,13,14,15:out/atl/ref_gpt.npy --job rows_ref.npy:0,1,2,3,4:out/atl/ref_claude.npy $JOBS"
BUD=$((T0 + 47 * 60 - $(date +%s)))
python -u atlas_member2_q.py train.csv $M atl8_stage1.safetensors $JOBS --budget $BUD --bs 8 --lchunk 16 --chunk 64 --dtype fp16 --emb_cpu --head_stream --vchunk 8192 >> out/atl_main_oth.log 2>&1 &
PID=$!
if [ "$SFX" = a ]; then
  while kill -0 $PID 2>/dev/null; do
    G=$(python atlas_gate.py atl_ref16_t4.npz out/atl 2>&1 | tail -1)
    case "$G" in "GATE PASS"*) echo "$G $(date)" >> $L; break;; "GATE FAIL"*) echo "$G $(date) → 멈춤" >> $L; kill $PID; break;; esac
    sleep 20
  done
fi
wait $PID; RC=$?; echo "atlas exit $RC $(date)" >> $L; grep -E "rows \||budget|DONE|peak|Error" out/atl_main_oth.log | tail -4 >> $L
python -c "
import numpy as np
for f in ('oth',):
    try: v=np.load('out/atl/'+f+'_$SFX.npy'); print(f, 'scored', int(np.isfinite(v[:,0]).sum()), '/', len(v))
    except Exception as e: print(f, 'none', e)" >> $L
echo "== ATL8OTH END $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
