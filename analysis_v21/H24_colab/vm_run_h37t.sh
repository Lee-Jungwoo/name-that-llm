#!/bin/bash
# v21-H24 카드 H37t (S1 09:3x): H37 q38r T4 1장 s/행 실측 — run_pc37.sh 꼴을 Colab T4로(코드 analysis_v21/H37_q38r/q38r_split.py · q38r_reader.py 그대로).
# 베이스 greghavens/Qwen3.8-27B-bnb-4bit rev 26157380 (HF, Apache-2.0, 7 샤드 sha256 = greghavens_shards.sha256) → 두 토막(층 0~31 + embed, 32~63) →
# p0 --timing 200 --bs 4 (R · C · P 관문 재확인 + T|off · T|full s/행). 하드 50분(T0 = 이 스크립트 시작).
cd /content/h37 || exit 1; mkdir -p out; L=out/run_h37t.log; T0=$(date +%s); HARD=$((T0 + 50 * 60))
left() { echo $((HARD - $(date +%s))); }
fail() { echo "== H37T FAIL: $* $(date)" >> $L; exit 1; }
echo "== H37T START $(date)" >> $L; nvidia-smi -L >> $L; df -h /content | tail -1 >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import bitsandbytes" 2>/dev/null || pip install -q bitsandbytes >> out/pip.log 2>&1
python -c "import torch, transformers, bitsandbytes as b; print('env', torch.__version__, transformers.__version__, 'bnb', b.__version__)" >> $L 2>&1 || fail "env"
( cd in && sha256sum -c --quiet SHA256SUMS ) >> $L 2>&1 || fail "in sha256"
M=/content/m27; REV=26157380225e427827263c34df23018a1e28dff5; TD=$(date +%s)
timeout $(( $(left) - 900 )) python - "$M" "$REV" >> $L 2>&1 <<'EOF' || fail "HF download"
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
p = snapshot_download('greghavens/Qwen3.8-27B-bnb-4bit', revision=sys.argv[2], local_dir=sys.argv[1], max_workers=8,
                      allow_patterns=['model-*.safetensors', 'model.safetensors.index.json', 'config.json', 'tokenizer.json', 'tokenizer_config.json',
                                      'vocab.json', 'merges.txt', 'LICENSE', 'README.md', 'chat_template.jinja', 'generation_config.json'])
print('downloaded', p, round(time.time() - t), 's')
EOF
( cd $M && sha256sum -c --quiet /content/h37/greghavens_shards.sha256 ) >> $L 2>&1 || fail "base shard sha256"
echo "base ok rev $REV, download+sha $(( $(date +%s) - TD )) s" >> $L
TP=$(date +%s); rm -rf /content/parts
timeout 900 python -I q38r_split.py make --base $M --config in/bundle_config.json --out /content/parts >> $L 2>&1 || fail "make parts"
echo "parts $(( $(date +%s) - TP )) s; $(du -sh /content/parts | cut -f1)" >> $L
TG=$(date +%s)
timeout $(( $(left) - 60 )) python -u q38r_split.py p0 --halves /content/parts --code in --train train.csv --tokenizer $M --out out/p0_t4.json --bs 4 --timing 200 >> out/p0.log 2>&1 || { tail -5 out/p0.log >> $L; fail "p0 (p0.log)"; }
grep -E "^C |== Q38R PC RCP" out/p0.log >> $L
python -c "
import json; d=json.load(open('out/p0_t4.json')); T=d['T']
print('RCP', 'PASS' if d['RCP_PASS'] else 'FAIL', 'R', d['R']['chosen'], d['R']['cands'][d['R']['chosen']]['agree'], 'P', d['P']['acc'], 'C', d['C']['verdict'], d['C']['best_cos'])
print('T s1(full) s/row', T['gpu_s_per_row_full'], 'off', T['gpu_s_per_row_off'], 'ratio', T['lora_ratio'], 'parts load s', T['parts_load_s'], 'peak GiB', T['peak_gib'], 'est 1000 rows s', T['t4_est_1000_s'])" >> $L 2>&1
echo "== H37T DONE $(date) p0 $(( ($(date +%s) - TG) / 60 )) min, total $(( ($(date +%s) - T0) / 60 )) min" >> $L
