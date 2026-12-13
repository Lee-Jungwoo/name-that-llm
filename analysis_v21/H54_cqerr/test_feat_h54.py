"""v21-H54 CPU smoke of feat_h54.py on a tiny random 64-layer Qwen3.5 (H37 test_split 꼴): runs, shape, pooled == whole-model hidden state masked mean.
  OMP_NUM_THREADS=2 nice -n 10 out/venv_torch/venv/bin/python -I -W ignore analysis_v21/H54_cqerr/test_feat_h54.py > analysis_v21/H54_cqerr/logs/test_feat_h54.log 2>&1"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; H37 = ROOT / 'analysis_v21/H37_q38r'
sys.path.insert(0, str(H37)); import q38r_split as S  # noqa: E402
torch.manual_seed(0); OK = True
def check(n, c, i=''):
    global OK; OK &= bool(c); print(('PASS ' if c else 'FAIL ') + n, i, flush=True)
REF = ROOT / 'out/v21/H37/dl/bundle/base'
cfg = json.loads((REF / 'config.json').read_text()); cfg.pop('quantization_config'); cfg['dtype'] = 'float32'
t = cfg['text_config']; t.update(hidden_size=64, intermediate_size=96, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                linear_num_key_heads=2, linear_key_head_dim=8, linear_num_value_heads=4, linear_value_head_dim=8, dtype='float32')
t['rope_parameters'] = dict(t['rope_parameters'], mrope_section=[2, 2, 0])
v = cfg['vision_config']; v.update(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64)
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
tok = AutoTokenizer.from_pretrained(REF, local_files_only=True)
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values[[3, 50, 700, 1500, 2600, 10]]
with tempfile.TemporaryDirectory() as td:
    td = Path(td); seq = td / 'seq'; seq.mkdir(); (seq / 'config.json').write_text(json.dumps(cfg))
    C = AutoConfig.from_pretrained(seq); parent = AutoModelForSequenceClassification._model_mapping[type(C)]
    class TextOnly(parent):
        def __init__(self, config):
            super().__init__(config); del self.model.visual
    m0 = TextOnly(C).float()
    for p in m0.parameters(): p.data.normal_(0, 0.05)
    m0.save_pretrained(seq); shards = sorted(seq.glob('*.safetensors'))
    S.make_halves(shards, seq / 'config.json', td / 'parts', parts=S.PARTS)
    (td / 'ids.txt').write_text('\n'.join(ids))
    r = subprocess.run([sys.executable, '-I', '-W', 'ignore', str(HERE / 'feat_h54.py'), '--halves', str(td / 'parts'), '--code', str(H37), '--train', str(ROOT / 'data/name-that-llm/train.csv'),
                        '--ids', str(td / 'ids.txt'), '--tokenizer', str(REF), '--out', str(td / 'f.npz'), '--bs', '4', '--max-len', '48', '--smoke'], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    check('feat_h54 runs', r.returncode == 0 and '== H54 FEAT DONE ==' in r.stdout)
    z = np.load(td / 'f.npz'); X = z['X'].astype(np.float64)
    check('shape (6, 16, 64), ids kept in order', X.shape == (6, 16, 64) and list(z['ids']) == list(ids), X.shape)
    # whole model reference: hidden_states[l] masked mean (first token excluded), one row at a time
    m0.eval(); lm = m0.model.language_model; LAY = list(z['layers']); eos = tok.eos_token_id or 0; mx = 0.0
    import q38r_reader as Q
    for i, s in enumerate(ids):
        e = tok([str(tr.text.values[list(tr.id.astype(str)).index(s)])], truncation=True, max_length=48 - 1, add_special_tokens=False)['input_ids'][0] + [eos]
        x = torch.tensor([e])
        with torch.inference_mode():
            o = lm(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True, use_cache=False)
        for j, l in enumerate(LAY):
            if l >= 60: continue
            ref = o.hidden_states[l][0, 1:].float().mean(0).numpy(); mx = max(mx, float(np.abs(ref - X[i, j]).max() / (np.abs(ref).max() + 1e-9)))
    check('pooled = whole-model hidden_states[l] masked mean (layers ≤ 56, rel max err < 2e-2 fp16)', mx < 2e-2, f'rel {mx:.2e}')
print('== TEST FEAT H54', 'PASS' if OK else 'FAIL', '==')
