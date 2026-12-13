#!/usr/bin/env bash
# v21-H77 R80 CPU dry-run (server): runs run_pc77.sh itself (same lines, same sha256 checks, same trainer) on a tiny random Qwen3
# whose folder copies the PC Qwen3-8B-Base layout (config.json, sharded model-0000x-of-0000y.safetensors + index, tokenizer.json,
# vocab.json, merges.txt, tokenizer_config.json; real Qwen3 tokenizer). Overrides only: H77_ROOT (scratch root with symlinked inputs),
# H77_PY (server torch venv), H77_MODEL (tiny), H77_NOGPU=1 (--no_quant --device cpu; no bnb on the server), H77_DFMAX 95 (server disk 85 %; the 75 % guard itself is tested first), H77_EXTRA (keep 2,
# 12 steps, 96 training rows, max_len 64). Then judge_h77.py reads the produced npz (read path + verdict line).
#   bash analysis_v21/H77_gemini38/dryrun_h77.sh <scratch dir>   -> analysis_v21/H77_gemini38/logs/r80_dryrun.log
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd); S=${1:?scratch dir}; PYT=$REPO/out/venv_torch/venv/bin/python
rm -rf $S/root $S/tiny; mkdir -p $S/root/out/v21/H77/data $S/root/data/name-that-llm $S/root/analysis_v21 $S/tiny
ln -s $REPO/analysis_v21/H77_gemini38 $S/root/analysis_v21/H77_gemini38
ln -s $REPO/data/name-that-llm/train.csv $S/root/data/name-that-llm/train.csv
ln -s $REPO/out/v21/H77/data/h77_train.parquet $S/root/out/v21/H77/data/h77_train.parquet
ln -s $REPO/out/v21/H77/data/h77_panel.parquet $S/root/out/v21/H77/data/h77_panel.parquet
( cd $S/root && git init -q && git commit -q --allow-empty -m dry )   # run_pc77.sh prints git rev-parse
$PYT -I - "$S/tiny" "$REPO/out/v12/H4/cpu_check/tiny_qwen3" <<'EOF'
import sys, shutil, torch
from pathlib import Path
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
d, src = Path(sys.argv[1]), Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(src); torch.manual_seed(0)
cfg = Qwen3Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=128,
                  vocab_size=len(tok), max_position_embeddings=512, tie_word_embeddings=False)
Qwen3ForCausalLM(cfg).save_pretrained(d, max_shard_size='20MB')
tok.save_pretrained(d)   # writes tokenizer.json, tokenizer_config.json (+ vocab/merges for the slow files if any)
for f in ('vocab.json', 'merges.txt'):
    if not (d / f).exists(): (d / f).write_text('{}' if f.endswith('json') else '#version: 0.2\n')
print(sorted(p.name for p in d.iterdir()))
EOF
H77_ROOT=$S/root H77_PY=$PYT H77_MODEL=$S/tiny H77_NOGPU=1 H77_TRAIN_MIN=10 H77_DFMAX=95 \
  H77_EXTRA="--keep 2 --max_steps 12 --limit_rows 96 --max_len 64 --score_bs 32" bash $REPO/analysis_v21/H77_gemini38/run_pc77.sh || true
echo "---- run.log"; cat $S/root/out/v21/H77/pc/run.log
echo "---- train.log tail"; tail -5 $S/root/out/v21/H77/pc/train.log
echo "---- judge read path"; $REPO/.venv/bin/python -I -W ignore $REPO/analysis_v21/H77_gemini38/judge_h77.py $S/root/out/v21/H77/pc --dry
