"""v21-H37 CPU test of q38r_reader.Q38R against the author's code path (infer_lora5: AutoModel text + PEFT get_peft_model + Clf
forward with output_hidden_states), on a tiny random Qwen3.5 (64 layers, the bundle config's layer types, hidden 64).
Also: key mapping (815 keys, 400 LoRA modules), stage swap (two states give their own outputs), LoRA off = base,
tokenize = their rule, deadline path.

    PYTHONPATH=<scratch>/tfpkg <py with torch> -I analysis_v21/H37_q38r/test_q38r.py   (log: logs/test_q38r.log)
"""
import json, sys, tempfile, time, copy
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import q38r_reader as Q  # noqa: E402
ok = True
def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)

torch.manual_seed(0)
cfg = json.loads((ROOT / 'out/v21/H37/dl/bundle/base/config.json').read_text())
cfg.pop('quantization_config'); cfg['dtype'] = 'float32'
t = cfg['text_config']; t.update(hidden_size=64, intermediate_size=96, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                linear_num_key_heads=2, linear_key_head_dim=8, linear_num_value_heads=4, linear_value_head_dim=8, dtype='float32')
t['rope_parameters'] = dict(t['rope_parameters'], mrope_section=[2, 2, 0])   # rotary dims = head_dim * 0.25 / 2 = 2 pairs... keep sum = 4
v = cfg['vision_config']; v.update(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64)
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model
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
    # their base: a text-only model with the same weights
    txt = td / 'txt'; txt.mkdir()
    tcfg = AutoConfig.for_model(**dict(C.text_config.to_dict(), model_type='qwen3_5_text'))
    tm = AutoModel.from_config(tcfg).float(); tm.load_state_dict({k[len('model.language_model.'):]: v for k, v in m0.state_dict().items() if k.startswith('model.language_model.')})
    check('their text model = our seq-cls language model weights', all(torch.equal(a, b) for a, b in zip(tm.state_dict().values(), m0.model.language_model.state_dict().values())))
    # their classifier (infer_lora5.Clf + PEFT)
    sys.path.insert(0, str(ROOT / 'out/v21/H34/dl/code'))
    src = (ROOT / 'out/v21/H34/dl/code/infer_lora5.py').read_text(); ns = {}
    exec(src.split('def run_member')[0], ns); Clf = ns['Clf']
    targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj']
    def their_model(seed):
        bb = get_peft_model(copy.deepcopy(tm), LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=targets))
        clf = Clf(bb, 64, Q.POOL_LAYERS).eval(); g = torch.Generator().manual_seed(seed)
        for n, p in clf.named_parameters():
            if 'lora_B' in n or n.startswith(('norms', 'lw', 'head')):
                p.data = torch.randn(p.shape, generator=g) * (0.05 if 'lora' in n else 0.5) + (1.0 if n.startswith('norms') and n.endswith('weight') else 0.0)
        sd = {k: v for k, v in clf.state_dict().items() if 'lora_' in k or not k.startswith('bb.')}
        return clf, sd
    clf1, sd1 = their_model(1); clf2, sd2 = their_model(2)
    check('their saved state: 815 keys like q38r__full.pt', len(sd1) == 815, len(sd1))
    real = torch.load(ROOT / 'out/v21/H37/dl/w/q38r__full.pt', map_location='cpu', weights_only=True)
    check('same key names as q38r__full.pt', set(sd1) == set(real), sorted(set(sd1) ^ set(real))[:4])
    torch.save(sd1, td / 's1.pt'); torch.save(sd2, td / 's2.pt')
    # tokenizer: the bundle's
    tok = AutoTokenizer.from_pretrained(ROOT / 'out/v21/H37/dl/bundle/base')
    texts = ['Hello there, this is a short passage.', 'A somewhat longer passage of text, with commas; and more words to read here.' * 3, 'x', '']
    def theirs(clf, eos):
        enc = tok(texts, truncation=True, max_length=Q.MAX_LEN - 1, add_special_tokens=False)['input_ids']; enc = [e + [eos] for e in enc]
        L = max(map(len, enc)); ids = torch.full((len(enc), L), tok.pad_token_id); mask = torch.zeros((len(enc), L), dtype=torch.long)
        for r, e in enumerate(enc):
            ids[r, :len(e)] = torch.tensor(e); mask[r, :len(e)] = 1
        with torch.no_grad():
            return torch.log_softmax(clf(ids, mask).float(), -1).numpy()
    # ours
    model = Q.load_backbone(seq, quantized=False, device_map=False, dtype=torch.float32)
    rd = Q.Q38R(model, tok, tok.eos_token_id)
    check('eos = <|im_end|>', tok.convert_ids_to_tokens(tok.eos_token_id) == '<|im_end|>', tok.eos_token_id)
    n = rd.load_state(td / 's1.pt'); check('400 LoRA modules mapped', n == 400 and len(rd.hooked) == 400)
    o1, sc, st = rd.score(texts, bs=2); r1 = theirs(clf1, tok.eos_token_id)
    check('stage A: ours == theirs (max |dlp| < 2e-3)', np.abs(o1 - r1).max() < 2e-3, float(np.abs(o1 - r1).max()))
    rd.load_state(td / 's2.pt'); o2, _, _ = rd.score(texts, bs=4); r2 = theirs(clf2, tok.eos_token_id)
    check('swap to state B: ours == theirs', np.abs(o2 - r2).max() < 2e-3 and np.abs(o2 - o1).max() > 1e-2, float(np.abs(o2 - r2).max()))
    rd.eos = 248044; o3, _, _ = rd.score(texts, bs=4); r3 = theirs(clf2, 248044)
    check('eos 248044 variant matches theirs and differs from im_end', np.abs(o3 - r3).max() < 2e-3 and np.abs(o3 - o2).max() > 1e-4, float(np.abs(o3 - r3).max()))
    rd.enabled = False; rd.score(texts[:1], bs=1); rd.enabled = True
    check('LoRA off runs, raw mean recorded', 63 in rd.cur.get('raw', {}))
    _, sc, st = rd.score(texts * 5, bs=2, deadline=time.time() - 1)
    check('deadline: nothing scored, flagged', sc.sum() == 0 and st['deadline_hit'])
print('== TEST Q38R', 'PASS' if ok else 'FAIL', '==')
