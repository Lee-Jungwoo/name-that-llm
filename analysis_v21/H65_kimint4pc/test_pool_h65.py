"""v21-H65 R80 CPU dry-run of pool_h65 (the PC script's Python step) on a tiny random Qwen3.5 (64 layers, the bundle config's layer
types, hidden 64, fp32), same construction as v21-H37 test_split. Checks:
  1 pool_h65.main end to end: make part 0 -> run -> delete -> make part 1 -> run -> delete, npz + json written, C gate on train head(4)
  2 masked mean per layer == S.run_parts (H37, CPU-tested against the whole model) LoRA off
  3 last-token pooling == whole model output_hidden_states at the last real token
  4 parts deleted after use; df guard trips (df-max 0 -> SystemExit, part removed)
    out/venv_torch/venv/bin/python -I analysis_v21/H65_kimint4pc/test_pool_h65.py   (log: logs/test_pool_h65.log)
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H37_q38r'))
import q38r_reader as Q  # noqa: E402
import q38r_split as S  # noqa: E402
import pool_h65 as P  # noqa: E402
ok = True
def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)

torch.manual_seed(0)
REF = ROOT / 'out/v21/H37/dl/bundle/base'
cfg = json.loads((REF / 'config.json').read_text()); cfg.pop('quantization_config'); cfg['dtype'] = 'float32'
t = cfg['text_config']; t.update(hidden_size=64, intermediate_size=96, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                linear_num_key_heads=2, linear_key_head_dim=8, linear_num_value_heads=4, linear_value_head_dim=8, dtype='float32')
t['rope_parameters'] = dict(t['rope_parameters'], mrope_section=[2, 2, 0])
v = cfg['vision_config']; v.update(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64)
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
tok = AutoTokenizer.from_pretrained(REF, local_files_only=True)
texts = ['The quick brown fox jumps over the lazy dog. ' * k for k in (1, 3, 7, 12)] + ['Short.', 'A medium sentence about models and data, twice. ' * 2,
         '', 'Kimi and GPT write differently; this row is a test.']
with tempfile.TemporaryDirectory() as td:
    td = Path(td); seq = td / 'seq'; seq.mkdir(); (seq / 'config.json').write_text(json.dumps(cfg))
    C = AutoConfig.from_pretrained(seq); parent = AutoModelForSequenceClassification._model_mapping[type(C)]
    class TextOnly(parent):
        def __init__(self, config):
            super().__init__(config); del self.model.visual
    m0 = TextOnly(C).float()
    for p in m0.parameters():
        p.data.normal_(0, 0.05)
    m0.save_pretrained(seq)
    shards = sorted(seq.glob('*.safetensors')); print('tiny shards', [s.name for s in shards])
    tr = pd.DataFrame(dict(id=[f'r{i:03d}' for i in range(len(texts))], text=texts)); tr.to_csv(td / 'train.csv', index=False)
    # reference A: H37 run_parts (LoRA off) on parts made by H37 make_halves
    S.make_halves(shards, seq / 'config.json', td / 'h37parts')
    loaders = [(lambda j=j: S.load_half(td / 'h37parts' / f'part{j}', quantized=False, dtype=torch.float32)) for j in range(2)]
    ref = S.run_parts(loaders, tok, {'off': (texts, P.EOS, None)}, {}, bs=4, log=lambda *x: None)['off']
    # reference B: whole model hidden states at the last real token
    full = Q.load_backbone(seq, quantized=False, device_map=False, dtype=torch.float32); lm = full.model.language_model
    enc = [e + [P.EOS] for e in tok(texts, truncation=True, max_length=Q.MAX_LEN - 1, add_special_tokens=False)['input_ids']]
    last_ref = {l: [] for l in Q.POOL_LAYERS}
    with torch.inference_mode():
        for e in enc:
            hs = lm(input_ids=torch.tensor([e]), use_cache=False, output_hidden_states=True).hidden_states
            for l in Q.POOL_LAYERS:
                last_ref[l].append(hs[l][0, -1].float().numpy())
    # check file = reference masked mean at 63 for train head(4)
    np.save(td / 'check.npy', ref['pooled'][63][:4].numpy())
    out = td / 'o' / 'pool.npz'; out.parent.mkdir()
    rec = P.main(['--base', str(seq), '--glob', '*.safetensors', '--config', str(seq / 'config.json'), '--work', str(td / 'work'),
                  '--train', str(td / 'train.csv'), '--tokenizer', str(REF), '--check', str(td / 'check.npy'), '--out', str(out), '--smoke', '--bs', '4', '--df-max', '99'])  # server disk is ~84 %; PC uses 75
    z = np.load(out, allow_pickle=False)
    check('1 npz ids = train ids, layers = POOL_LAYERS', list(z['ids']) == list(tr.id) and z['layers'].tolist() == Q.POOL_LAYERS, z['layers'].tolist())
    check('1 json written, nan 0, rows 8', rec['nan'] == 0 and rec['rows'] == len(texts) and out.with_suffix('.json').exists())
    check('1 C gate on head(4) PASS', rec['C']['pass_'] is True, rec['C']['best_per_ref'])
    dm = max(float(np.abs(z[f'mean_{l}'].astype(np.float32) - ref['pooled'][l].numpy()).max()) for l in Q.POOL_LAYERS)
    check('2 masked mean == H37 run_parts (fp16 store)', dm < 2e-3, f'max|d| {dm:.2e}')
    dl = max(float(np.abs(z[f'last_{l}'].astype(np.float32) - np.stack(last_ref[l])).max()) for l in Q.POOL_LAYERS)
    check('3 last token == whole-model hidden_states[l][last]', dl < 2e-3, f'max|d| {dl:.2e}')
    check('4 parts deleted after use', not any((td / 'work').glob('part*')), [p.name for p in (td / 'work').glob('*')])
    try:
        P.main(['--base', str(seq), '--glob', '*.safetensors', '--config', str(seq / 'config.json'), '--work', str(td / 'work2'),
                '--train', str(td / 'train.csv'), '--tokenizer', str(REF), '--check', str(td / 'check.npy'), '--out', str(td / 'x.npz'),
                '--smoke', '--df-max', '0'])
        check('4 df guard trips', False)
    except SystemExit as e:
        check('4 df guard trips, part removed', 'H65 POOL FAIL: disk' in str(e) and not any((td / 'work2').glob('part*')), str(e)[:80])
print('== TEST POOL H65', 'PASS' if ok else 'FAIL', '==', flush=True)
sys.exit(0 if ok else 1)
