"""v21-H69 CPU smoke of prof_h69.py (design 6장, R80 정신): tiny random Qwen3.5 (64 layers, the bundle config's layer types,
hidden 64, fp32; H37 test_split form) -> S.make_halves -> prof_h69.main(--smoke) on 8 rows. Checks the json keys and that every
scope fired (LIN4 · LORA · SDPA · one of DELTA / DELTA_T).

    out/venv_torch/venv/bin/python -I analysis_v21/H69_stack/test_prof_h69.py   (log: analysis_v21/H69_stack/logs/test_prof_h69.log)
"""
import argparse, json, sys, tempfile
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H37_q38r'))
import q38r_split as S  # noqa: E402
import prof_h69 as P  # noqa: E402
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
from transformers import AutoConfig, AutoModelForSequenceClassification  # noqa: E402
with tempfile.TemporaryDirectory() as td:
    td = Path(td); seq = td / 'seq'; seq.mkdir(); (seq / 'config.json').write_text(json.dumps(cfg))
    C = AutoConfig.from_pretrained(seq); parent = AutoModelForSequenceClassification._model_mapping[type(C)]

    class TextOnly(parent):
        def __init__(self, config):
            super().__init__(config); del self.model.visual
    m0 = TextOnly(C).float()
    for p in m0.parameters():
        p.data.normal_(0, 0.05)
    m0.save_pretrained(seq); shards = sorted(seq.glob('*.safetensors'))
    real = torch.load(ROOT / 'out/v21/H37/ds/q38r__full.pt', map_location='cpu', weights_only=True)
    lm = m0.model.language_model; g = torch.Generator().manual_seed(1); sd = {}
    for k in real:
        if k.endswith('.lora_A.default.weight') or k.endswith('.lora_B.default.weight'):
            name = k[len('bb.base_model.model.'):].rsplit('.lora_', 1)[0]; mod = lm.get_submodule(name)
            sd[k] = torch.randn((16, mod.in_features) if '.lora_A.' in k else (mod.out_features, 16), generator=g) * 0.05
        else:
            sd[k] = real[k][..., :64].clone() if k.startswith('norms.') or k == 'head.weight' else real[k].clone()
    code = td / 'code'; code.mkdir(); torch.save(sd, code / 'q38r__full.pt'); del real
    S.make_halves(shards, seq / 'config.json', td / 'parts')
    out = td / 'prof.json'
    a = argparse.Namespace(halves=str(td / 'parts'), code=str(code), train=str(ROOT / 'data/name-that-llm/train.csv'), tokenizer=str(REF),
                           out=str(out), rows=8, prof_rows=4, bs_list='2,4', pbs=4, eos=248046, smoke=True)
    P.main(a)
    R = json.loads(out.read_text())
    check('P1 all configs timed in both parts', all(isinstance(R['P1'][k].get(f'part{j}'), float) for k in ('bs2_off', 'bs2_full', 'bs4_off', 'bs4_full') for j in (0, 1)), R['P1'])
    for j in (0, 1):
        sc = R['P2'][f'part{j}']['scope_calls']
        check(f'part {j} scopes fired (LIN4, LORA, SDPA, DELTA or DELTA_T)', sc['LIN4'] > 0 and sc['LORA'] > 0 and sc['SDPA'] > 0 and (sc['DELTA'] + sc['DELTA_T']) > 0, sc)
        check(f'part {j} P3 sync scopes > 0', all(R['P3'][f'part{j}']['scope_s'][k] >= 0 for k in P.SCOPES) and R['P3'][f'part{j}']['scope_s']['LIN4'] > 0, R['P3'][f'part{j}'])
    check('summary keys', all(k in R['summary'] for k in ('category_frac', 'rule_ge_40', 'verdict', 's_per_row', 'lora_ratio', 'speedup_vs_bs4_full', 'cover_est')), list(R['summary']))
    check('LoRA modules per part = 200', [p['lora_modules'] for p in R['parts']] == [200, 200], [p['lora_modules'] for p in R['parts']])
    print(json.dumps(R['summary'], default=str)[:1200])
print('== H69 PROF SMOKE', 'PASS' if ok else 'FAIL', '==', flush=True)
