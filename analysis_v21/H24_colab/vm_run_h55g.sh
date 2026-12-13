#!/bin/bash
# v21-H24 카드 H55g (S1 11:3x): v21-H55 K2 glm9v3 정직 OOF를 Colab T4로 — run_pc55.sh glm9v3 꼴 그대로(probe_l24.py · pipe.py 그대로, 문턱 H55 design b349c8e · bd12de3).
# 다른 점: 임베딩 GPU(--embed_cpu 0, T4 16GB), 시계 = 스크립트 시작 T0 + 0.80h(받기 포함; 끝난 쿼터 보존), 하드 52분.
# 자리 /content/h55 = { probe_l24.py, pipe.py, data/name-that-llm/train.csv, pc_in/glm9v3_f0..f4, pc_in/SHA256SUMS_glm9v3 }. 끝 표시 out/run_h55g.log '== H55G DONE' / '== H55G FAIL'.
cd /content/h55 || exit 1; mkdir -p out; L=out/run_h55g.log; T0=$(date +%s); HARD=$((T0 + 52 * 60))
fail() { echo "== H55G FAIL: $* $(date)" >> $L; exit 1; }
echo "== H55G START $(date)" >> $L; nvidia-smi -L >> $L; df -h /content | tail -1 >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 NTL_PIPE_WORKERS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import torch, transformers, peft; print('env', torch.__version__, transformers.__version__, 'peft', peft.__version__)" >> $L 2>&1 || { pip install -q peft >> out/pip.log 2>&1; python -c "import peft; print('peft', peft.__version__)" >> $L 2>&1 || fail "env"; }
( cd pc_in && sha256sum -c --quiet SHA256SUMS_glm9v3 ) >> $L 2>&1 || fail "pc_in sha256"
M=/content/glm9s12; REV=645b8482494e31b6b752272bf7f7f273ef0f3caf; TD=$(date +%s)
timeout 1200 python - "$M" "$REV" >> $L 2>&1 <<'EOF' || fail "HF download / index trim"
import sys, time, json, os
from huggingface_hub import snapshot_download
t = time.time(); M, REV = sys.argv[1], sys.argv[2]
snapshot_download('zai-org/GLM-4-9B-0414', revision=REV, local_dir=M, max_workers=8,
                  allow_patterns=['model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors', 'model.safetensors.index.json', 'config.json',
                                  'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'generation_config.json', 'LICENSE'])
ix = json.load(open(f'{M}/model.safetensors.index.json'))
keep = {k: v for k, v in ix['weight_map'].items() if os.path.exists(f'{M}/{v}')}
dropped = len(ix['weight_map']) - len(keep); ix['weight_map'] = keep
json.dump(ix, open(f'{M}/model.safetensors.index.json', 'w'), indent=1)
print('downloaded + trimmed', M, round(time.time() - t), 's, dropped keys', dropped)
EOF
echo "base ok rev $REV, $(( $(date +%s) - TD )) s" >> $L
AD=$(for k in 0 1 2 3 4; do printf '%s,' "pc_in/glm9v3_f$k"; done); AD=${AD%,}
timeout $(( HARD - $(date +%s) )) python -u probe_l24.py --data data/name-that-llm --out out --t0 $T0 --stop_h 0.80 --quarters 4 \
  --model_path $M --adapters "$AD" --name glm9v3 --bs 4 --embed_cpu 0 >> out/probe_glm9v3.log 2>&1 || { tail -5 out/probe_glm9v3.log >> $L; echo "probe rc != 0" >> $L; }
grep -E "quarter|== H55 PROBE" out/probe_glm9v3.log | tail -21 >> $L
V=$(python -c "import numpy as np;d=np.load('out/glm9v3_lp.npz');print(int(d['done'].sum()), 'quarters_full', int(d['done'].all(0).sum()), 'stopped', repr(str(d['stopped'])))" 2>&1)
echo "== H55G DONE glm9v3 ${V} $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
