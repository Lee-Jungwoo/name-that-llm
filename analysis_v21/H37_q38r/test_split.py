"""v21-H37 CPU test of q38r_split (two 32-layer halves) against q38r_reader.Q38R on the whole model, tiny random Qwen3.5
(64 layers, the bundle config's layer types, hidden 64, fp32). Same LoRA state (key names of the real q38r__full.pt), same rows.

    PYTHONPATH=<scratch>/tfpkg <py with torch> -I analysis_v21/H37_q38r/test_split.py   (log: logs/test_split.log)
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import q38r_reader as Q  # noqa: E402
import q38r_split as S  # noqa: E402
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
texts = ['The quick brown fox jumps over the lazy dog. ' * k for k in (1, 3, 7, 12)] + ['Short.', 'A medium sentence about models and data, twice. ' * 2]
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
    # a state dict with the real key names, tiny shapes
    real = torch.load(ROOT / 'out/v21/H37/dl/w/q38r__full.pt', map_location='cpu', weights_only=True)
    lm = m0.model.language_model; g = torch.Generator().manual_seed(1); sd = {}
    for k in real:
        if k.endswith('.lora_A.default.weight') or k.endswith('.lora_B.default.weight'):
            name = k[len('bb.base_model.model.'):].rsplit('.lora_', 1)[0]; mod = lm.get_submodule(name)
            shp = (16, mod.in_features) if '.lora_A.' in k else (mod.out_features, 16)
            sd[k] = torch.randn(shp, generator=g) * 0.05
        elif k == 'lw':
            sd[k] = torch.randn(6, generator=g)
        elif k.startswith('norms.'):
            sd[k] = (1.0 if k.endswith('weight') else 0.0) + 0.3 * torch.randn(64, generator=g)
        elif k == 'head.weight':
            sd[k] = torch.randn(18, 64, generator=g)
        elif k == 'head.bias':
            sd[k] = torch.randn(18, generator=g)
    check('tiny state has the 815 real key names', len(sd) == 815 and set(sd) == set(real))
    torch.save(sd, td / 'st.pt')
    # reference: whole model
    full = Q.load_backbone(seq, quantized=False, device_map=False, dtype=torch.float32)
    rd = Q.Q38R(full, tok, tok.eos_token_id); rd.load_state(td / 'st.pt')
    ref_lp, _, _ = rd.score(texts, bs=4)
    l63_ref = []
    for e in rd.tokenize(texts):
        rd.forward([e]); l63_ref.append(rd.pooled[63].cpu().numpy()[0])
    rd.enabled = False; off_lp, _, _ = rd.score(texts, bs=4)
    off_pooled63 = []
    for e in rd.tokenize(texts):
        rd.forward([e]); off_pooled63.append(rd.pooled[63].cpu().numpy()[0])
    del full, rd
    # parts
    for parts in (((0, 21), (21, 42), (42, 64)), S.PARTS):
        out = td / f'parts{len(parts)}'
        S.make_halves(shards, seq / 'config.json', out, parts=parts)
        h1 = S.header(sorted((out / 'part1').glob('*.safetensors'))[0])[0]; src = S.header(shards[0])[0]; lo1 = parts[1][0]
        check(f'{len(parts)} parts: part 1 layer 0 = source layer {lo1}, no embed · score in part 1',
              h1['model.language_model.layers.0.mlp.down_proj.weight']['shape'] == src[f'model.language_model.layers.{lo1}.mlp.down_proj.weight']['shape']
              and not any('embed_tokens' in k or k.startswith('score') for k in h1))
        loaders = [(lambda j=j: S.load_half(out / f'part{j}', quantized=False, dtype=torch.float32)) for j in range(len(parts))]
        jobs = {'on': (texts, tok.eos_token_id, 'st'), 'off': (texts, tok.eos_token_id, None)}
        res = S.run_parts(loaders, tok, jobs, {'st': sd}, bs=4, parts=parts)
        d_on = float(np.abs(res['on']['lp'] - ref_lp).max())
        check(f'{len(parts)} parts == whole model, LoRA on (max |dlp| < 1e-4)', d_on < 1e-4, f'{d_on:.2e}')
        check(f'{len(parts)} parts argmax equal', (res['on']['lp'].argmax(1) == ref_lp.argmax(1)).all())
        d63 = float(np.abs(res['on']['pooled'][63].numpy() - np.array(l63_ref)).max())
        check(f'{len(parts)} parts pooled layer 63 (C input) equal, LoRA on', d63 < 1e-4, f'{d63:.2e}')
        d63o = float(np.abs(res['off']['pooled'][63].numpy() - np.array(off_pooled63)).max())
        check(f'{len(parts)} parts pooled layer 63 equal, LoRA off', d63o < 1e-4, f'{d63o:.2e}')
        check(f'{len(parts)} parts LoRA matters (on != off)', float(np.abs(res['on']['pooled'][63].numpy() - res['off']['pooled'][63].numpy()).max()) > 1e-3)
        if len(parts) == 2:
            res1 = S.run_parts(loaders, tok, {'on1': (texts, tok.eos_token_id, 'st')}, {'st': sd}, bs=1, parts=parts)
            d1 = float(np.abs(res1['on1']['lp'] - res['on']['lp']).max())
            check('batch 1 == batch 4 (padding does not leak)', d1 < 1e-4, f'{d1:.2e}')
    # p0_pc smoke on the tiny 3 parts: real train.csv rows and public stage1 OOF, tiny states saved as stage1/full
    import argparse, shutil
    code = td / 'code'; code.mkdir(); torch.save(sd, code / 'q38r__stage1.pt'); torch.save(sd, code / 'q38r__full.pt')
    np.save(code / 'check_l63_mean.npy', np.random.default_rng(0).normal(size=(4, 64)).astype(np.float32))
    shutil.copy(ROOT / 'out/v21/H34/dl/code/oof__q38r4__stage1_on_train.npz', code)
    a = argparse.Namespace(halves=str(td / 'parts2'), code=str(code), train=str(ROOT / 'data/name-that-llm/train.csv'), tokenizer=str(REF),
                           out=str(td / 'p0_pc.json'), bs=4, smoke=True, timing=8)
    S.p0_pc(a); r = json.loads((td / 'p0_pc.json').read_text())
    check('p0_pc smoke runs and writes R · C · P (verdicts meaningless on random weights)',
          set(r['R']['cands']) == {'im_end_248046', 'endoftext_248044'} and 'verdict' in r['C'] and 'acc' in r['P'] and len(r['C']['table']) == 12 and r['T']['rows'] == 8 and r['T']['lora_ratio'] > 0,
          dict(R=r['R']['chosen'], C=r['C']['verdict'], P=r['P']['acc']))
print('== TEST SPLIT', 'PASS' if ok else 'FAIL', '==')
