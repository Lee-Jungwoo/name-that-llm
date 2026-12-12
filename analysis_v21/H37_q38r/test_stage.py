"""v21-H37 덧붙임 4 CPU test: q38r_reader.locate + stage_base + load_backbone on a fake lightningv08 layout
(…/name-that-llm-artifacts/qwen38-27b-nf4/ with 7 shards holding language_model + visual + mtp + lm_head tensors, index, tokenizer),
our ds dir (q38r__full.pt, args, bundle_config.json). Both staging paths (byte copy, symlink) must give the whole-model reader output.

    PYTHONPATH=<scratch>/tfpkg <py with torch> -I analysis_v21/H37_q38r/test_stage.py   (log: logs/test_stage.log)
"""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import q38r_reader as Q  # noqa: E402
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
texts = ['The quick brown fox jumps over the lazy dog. ' * k for k in (1, 3, 7)] + ['Short.']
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
    # fake lightningv08 layout: LM tensors over 7 shards + extras
    lv = td / 'input/lightningv08/name-that-llm-artifacts/qwen38-27b-nf4'; lv.mkdir(parents=True)
    sd = {k: v.contiguous() for k, v in m0.state_dict().items() if k.startswith('model.language_model.')}
    keys = sorted(sd); parts = np.array_split(np.arange(len(keys)), 7); wm = {}
    for i, ix in enumerate(parts, 1):
        name = f'model-{i:05d}-of-00007.safetensors'; d = {keys[j]: sd[keys[j]] for j in ix}
        if i == 1:
            d['lm_head.weight'] = torch.zeros(5, 64)
        if i == 7:
            d['model.visual.blocks.0.attn.qkv.weight'] = torch.zeros(3, 3); d['mtp.layers.0.mlp.up_proj.weight'] = torch.zeros(3, 3)
        save_file(d, str(lv / name)); wm.update(dict.fromkeys(d, name))
    (lv / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': wm}))
    for f in ('tokenizer.json', 'tokenizer_config.json'):
        shutil.copy(REF / f, lv / f)
    ds = td / 'input/ds'; ds.mkdir(parents=True)
    real = torch.load(ROOT / 'out/v21/H37/dl/w/q38r__full.pt', map_location='cpu', weights_only=True)
    lm = m0.model.language_model; g = torch.Generator().manual_seed(1); st = {}
    for k in real:
        if '.lora_' in k:
            name = k[len('bb.base_model.model.'):].rsplit('.lora_', 1)[0]; mod = lm.get_submodule(name)
            st[k] = torch.randn((16, mod.in_features) if '.lora_A.' in k else (mod.out_features, 16), generator=g) * 0.05
        elif k == 'lw':
            st[k] = torch.randn(6, generator=g)
        elif k.startswith('norms.'):
            st[k] = (1.0 if k.endswith('weight') else 0.0) + 0.3 * torch.randn(64, generator=g)
        elif k == 'head.weight':
            st[k] = torch.randn(18, 64, generator=g)
        elif k == 'head.bias':
            st[k] = torch.randn(18, generator=g)
    torch.save(st, ds / 'q38r__full.pt'); torch.save(st, ds / 'q38r__stage1.pt')
    (ds / 'q38r__args.json').write_text(json.dumps({'keep': 64, 'r': 16, 'max_len': 384, 'quant': 'nf4', 'stage': 1}))
    (ds / 'bundle_config.json').write_text(json.dumps(cfg))
    # reference: the whole saved model
    full = Q.load_backbone(seq, quantized=False, device_map=False, dtype=torch.float32)
    rd = Q.Q38R(full, tok, 248046); rd.load_state(ds / 'q38r__full.pt'); ref, _, _ = rd.score(texts, bs=4); del full, rd
    Q.GREG_BYTES = None                                                     # tiny shards: no size pin
    loc = Q.locate(str(td / 'input'))
    check('locate: 7 shards, config = ds bundle_config.json, tokenizer dir = base dir',
          len(loc['shards']) == 7 and loc['config'].name == 'bundle_config.json' and loc['tokdir'] == lv)
    for mode, reserve in (('copy', 0.0), ('symlink', 1e9)):
        folder, staged, rec = Q.stage_base(loc, td / f'temp_{mode}', td / f'local_{mode}', reserve_gb=reserve)
        check(f'{mode}: path taken', rec['path'] == mode, rec)
        model = Q.load_backbone(folder, quantized=False, device_map=False, dtype=torch.float32)
        rd = Q.Q38R(model, tok, 248046); rd.load_state(ds / 'q38r__full.pt'); lp, _, _ = rd.score(texts, bs=4)
        d = float(np.abs(lp - ref).max())
        check(f'{mode}: staged base == whole model (max |dlp| < 1e-5)', d < 1e-5, f'{d:.2e}')
        if mode == 'copy':
            check('copy: only language_model tensors copied', all('language_model' in k for k in json.loads((folder / 'model.safetensors.index.json').read_text())['weight_map']))
        del model, rd
print('== TEST STAGE', 'PASS' if ok else 'FAIL', '==')
