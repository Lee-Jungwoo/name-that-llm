#!/usr/bin/env bash
# v21-H85 R80 CPU dry-run on the server: tiny random Gemma-2 (CausalLM checkpoint, 'model.' keys, 3 shards, real Gemma-2 tokenizer files from rev 33c19302),
# shard 3 (= model.norm.weight, like the real shard 8) removed + the same filtered-index code as run_pc85.sh, keep 3 of 4 layers;
# then run_pc85.sh itself (sha256 checks, disk guard, trainer) with H85_NODL=1 H85_NOGPU=1. Log: analysis_v21/H85_overnight/logs/r80_dryrun.log
#   bash analysis_v21/H85_overnight/dryrun_h85.sh <scratch dir with tok85/>
set -eu
SP=$1; R=$(cd "$(dirname "$0")/../.." && pwd); PY=$R/out/venv_torch/venv/bin/python; D=$SP/dry85; TM=$D/models/tiny-gemma2
rm -rf $D; mkdir -p $D/repo $TM
cp $SP/tok85/tokenizer.json $SP/tok85/tokenizer.model $SP/tok85/tokenizer_config.json $SP/tok85/special_tokens_map.json $TM/
OMP_NUM_THREADS=2 $PY - "$TM" <<'PYEOF'
import json, sys, torch
from safetensors.torch import save_file
from transformers import Gemma2Config, Gemma2ForCausalLM
m = sys.argv[1]; torch.manual_seed(0)
c = Gemma2Config(vocab_size=256000, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                 query_pre_attn_scalar=16, pad_token_id=0, bos_token_id=2, eos_token_id=1, sliding_window=4096)
net = Gemma2ForCausalLM(c); sd = {k: v.contiguous() for k, v in net.state_dict().items() if k != 'lm_head.weight'}
sh = {'model-00001-of-00003.safetensors': lambda k: 'embed' in k or '.layers.0.' in k or '.layers.1.' in k,
      'model-00002-of-00003.safetensors': lambda k: '.layers.2.' in k or '.layers.3.' in k, 'model-00003-of-00003.safetensors': lambda k: k == 'model.norm.weight'}
wm = {}
for f, sel in sh.items():
    part = {k: v for k, v in sd.items() if sel(k)}; save_file(part, f'{m}/{f}', metadata={'format': 'pt'}); wm.update({k: f for k in part})
assert set(wm) == set(sd), set(sd) - set(wm)
json.dump(dict(metadata={}, weight_map=wm), open(f'{m}/model.safetensors.index.json', 'w')); c.save_pretrained(m)
print('tiny gemma2 keys', len(sd), 'norm shard', [k for k, f in wm.items() if f.endswith('3.safetensors')])
PYEOF
rm $TM/model-00003-of-00003.safetensors          # like the real run: the shard with model.norm.weight is not downloaded
sed -n '/<<'"'"'PYEOF'"'"' || fail "filtered index"/,/^PYEOF$/p' $R/analysis_v21/H85_overnight/run_pc85.sh | sed '1d;$d' > $D/filt.py
$PY $D/filt.py $TM
# repo view: same relative paths as on the PC
mkdir -p $D/repo/data/name-that-llm $D/repo/out/v21/H85/data $D/repo/out/v20/H7/kaushik_ref/judge_q8v5 $D/repo/analysis_v21
cp $R/data/name-that-llm/train.csv $D/repo/data/name-that-llm/; cp $R/out/v21/H85/data/h85_s1.parquet $D/repo/out/v21/H85/data/
cp $R/out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz $D/repo/out/v20/H7/kaushik_ref/judge_q8v5/; cp -r $R/analysis_v21/H85_overnight $D/repo/analysis_v21/
( cd $D/repo && git init -q && git -c user.email=x@x -c user.name=x commit -q --allow-empty -m dry )
echo "--- (i) disk guard FAIL path (DFMAX 1)"; H85_ROOT=$D/repo H85_PY=$PY H85_MODEL=$TM H85_NODL=1 H85_NOGPU=1 H85_DFMAX=1 bash $D/repo/analysis_v21/H85_overnight/run_pc85.sh || true
tail -2 $D/repo/out/v21/H85/pc/run.log
echo "--- (ii) full path"; H85_ROOT=$D/repo H85_PY=$PY H85_MODEL=$TM H85_NODL=1 H85_NOGPU=1 H85_DFMAX=99 H85_EXTRA="--keep 3 --s1_steps 24 --limit_rows 64 --score_bs 8" \
  bash $D/repo/analysis_v21/H85_overnight/run_pc85.sh
cat $D/repo/out/v21/H85/pc/run.log; ls -la $D/repo/out/v21/H85/pc/
echo "--- (iii) resume path: remove fold3/fold4 npz, relaunch -> stage 1 + folds 0-2 skipped"
rm $D/repo/out/v21/H85/pc/fold3.npz $D/repo/out/v21/H85/pc/fold4.npz $D/repo/out/v21/H85/pc/h85_oof.npz
H85_ROOT=$D/repo H85_PY=$PY H85_MODEL=$TM H85_NODL=1 H85_NOGPU=1 H85_DFMAX=99 H85_EXTRA="--keep 3 --s1_steps 24 --limit_rows 64 --score_bs 8" \
  bash $D/repo/analysis_v21/H85_overnight/run_pc85.sh
grep -E "resume|skip|fold . done|OOFDONE|TRAIN DONE" $D/repo/out/v21/H85/pc/train.log | tail -12; tail -1 $D/repo/out/v21/H85/pc/run.log
echo "== H85 DRYRUN END"
