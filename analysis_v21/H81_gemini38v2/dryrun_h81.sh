#!/usr/bin/env bash
# v21-H81 R80 CPU dry-run (server): runs run_pc81.sh itself for arm a and arm b on a tiny random Qwen3 (same folder layout as the PC
# Qwen3-8B-Base, real Qwen3 tokenizer), then judge_h81.py --dry on the produced npz. The tiny init weights are written by the H77 trainer
# itself (h77_train.py, 4 steps) so the H77 -> H81 --init name path is the real one. Real H77 weights: key/shape check (no load into 8B).
# Overrides only: H81_ROOT, H81_PY, H81_MODEL, H81_NOGPU=1, H81_DFMAX 95 (server disk; the 75 % guard is tested first), H81_INIT_SHA (tiny),
#   H81B_SHA (arm b uses the H77 parquet as a stand-in until h81b_train.parquet exists), H81_STEPS 12, H81_EXTRA (keep 2, 96 rows, max_len 64).
#   bash analysis_v21/H81_gemini38v2/dryrun_h81.sh <scratch dir>   -> analysis_v21/H81_gemini38v2/logs/r80_dryrun.log
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd); S=${1:?scratch dir}; PYT=$REPO/out/venv_torch/venv/bin/python
rm -rf $S/root $S/tiny; mkdir -p $S/root/out/v21/H77/data $S/root/out/v21/H77/pc $S/root/out/v21/H81/data $S/root/data/name-that-llm $S/root/analysis_v21 $S/tiny
for h in H77_gemini38 H81_gemini38v2; do ln -s $REPO/analysis_v21/$h $S/root/analysis_v21/$h; done
ln -s $REPO/data/name-that-llm/train.csv $S/root/data/name-that-llm/train.csv
for f in h77_train h77_panel; do ln -s $REPO/out/v21/H77/data/$f.parquet $S/root/out/v21/H77/data/$f.parquet; done
ln -s $REPO/out/v21/H81/data/h81_lm.parquet $S/root/out/v21/H81/data/h81_lm.parquet
B=${H81B_DATA:-$REPO/out/v21/H77/data/h77_train.parquet}; ln -s $B $S/root/out/v21/H81/data/h81b_train.parquet
( cd $S/root && git init -q && git commit -q --allow-empty -m dry )
$PYT -I - "$S/tiny" "$REPO/out/v12/H4/cpu_check/tiny_qwen3" <<'PY'
import sys, torch
from pathlib import Path
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
d, src = Path(sys.argv[1]), Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(src); torch.manual_seed(0)
cfg = Qwen3Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=128,
                  vocab_size=len(tok), max_position_embeddings=512, tie_word_embeddings=False)
Qwen3ForCausalLM(cfg).save_pretrained(d, max_shard_size='20MB'); tok.save_pretrained(d)
for f in ('vocab.json', 'merges.txt'):
    if not (d / f).exists(): (d / f).write_text('{}' if f.endswith('json') else '#version: 0.2\n')
PY
echo "---- real H77 weights: keys / shapes"
$PYT -I - $REPO/out/v21/H77/pc/h77_lora_head.pt <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location='cpu')
exp = {f'body.layers.{i}.self_attn.{p}.{ab}' for i in range(24) for p in ('q_proj', 'k_proj', 'v_proj', 'o_proj') for ab in 'AB'} | {'head.weight', 'head.bias'}
print('keys', len(sd), 'expected', len(exp), 'equal', set(sd) == exp, 'head', tuple(sd['head.weight'].shape), 'q.A', tuple(sd['body.layers.0.self_attn.q_proj.A'].shape))
assert set(sd) == exp
PY
echo "---- tiny init by the H77 trainer (4 steps)"
( cd $S/root && $PYT -u analysis_v21/H77_gemini38/h77_train.py --base $S/tiny --data out/v21/H77/data/h77_train.parquet --panel out/v21/H77/data/h77_panel.parquet \
   --train_csv data/name-that-llm/train.csv --out out/v21/H77/pc --no_quant --device cpu --keep 2 --max_steps 4 --limit_rows 32 --max_len 32 --score_bs 64 | tail -2 )
ISHA=$(sha256sum $S/root/out/v21/H77/pc/h77_lora_head.pt | cut -d' ' -f1)
echo "---- (i) disk guard path (server disk vs default 75 %)"
H81_ARM=a H81_ROOT=$S/root H81_PY=$PYT H81_MODEL=$S/tiny H81_NOGPU=1 bash $REPO/analysis_v21/H81_gemini38v2/run_pc81.sh || true
tail -2 $S/root/out/v21/H81/pc_a/run.log; rm -rf $S/root/out/v21/H81/pc_a
for ARM in a b; do
  echo "---- ($ARM) full arm"
  H81_ARM=$ARM H81_ROOT=$S/root H81_PY=$PYT H81_MODEL=$S/tiny H81_NOGPU=1 H81_DFMAX=95 H81_INIT_SHA=$ISHA H81B_SHA=$(sha256sum $B | cut -d' ' -f1) H81_STEPS=12 \
    H81_EXTRA="--keep 2 --limit_rows 96 --max_len 64 --score_bs 32" bash $REPO/analysis_v21/H81_gemini38v2/run_pc81.sh || true
  cat $S/root/out/v21/H81/pc_$ARM/run.log; tail -3 $S/root/out/v21/H81/pc_$ARM/train.log
  echo "---- ($ARM) judge read path"
  $REPO/.venv/bin/python -I -W ignore $REPO/analysis_v21/H81_gemini38v2/judge_h81.py $S/root/out/v21/H81/pc_$ARM --arm $ARM --dry | tail -1
done
