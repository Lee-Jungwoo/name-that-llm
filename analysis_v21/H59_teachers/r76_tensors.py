"""v21-H59 R76 tensor check (server CPU, HTTP range reads only, about 0.5 GB per file):
for each GGUF, dequantize a set of tensors (gguf-py 0.19.0 quants.dequantize), map with g2hf.to_hf, and compare with the HF
Qwen/Qwen3.5-9B safetensors (rev c2022362) tensor: Pearson r and rel. RMSE; also r WITHOUT the inverse (raw), to show the inverse is needed.
  PYTHONPATH=<gguf-py> python3 analysis_v21/H59_teachers/r76_tensors.py > analysis_v21/H59_teachers/logs/r76_tensors.log
PASS rule (fixed before reading): base file every tensor r >= 0.99 (Q4/5/6_K noise); each distill every tensor r >= 0.9 and
r(inverse) >= r(raw) (raw = no inverse; for V-reordered tensors raw r is ~0.1, see log). A distill with r < 0.9 = convention break or a big FT -> look before the PC run."""
import json, struct, sys, urllib.request
from pathlib import Path
import numpy as np
from gguf import quants, GGMLQuantizationType as Q
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from models_h59 import M, ORDER  # noqa: E402
import g2hf  # noqa: E402
R76 = HERE.parents[1] / 'out/v21/H59/r76'
HFB = 'https://huggingface.co/Qwen/Qwen3.5-9B/resolve/c202236235762e1c871ad0ccb60c8ee5ba337b9a/'
BB = {'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q8_0': (32, 34), 'Q4_K': (256, 144), 'Q5_K': (256, 176), 'Q6_K': (256, 210)}


def fetch(u, a, b):
    req = urllib.request.Request(u, headers={'Range': f'bytes={a}-{b - 1}', 'User-Agent': 'python-urllib'})
    with urllib.request.urlopen(req, timeout=300) as r: return r.read()


# (gguf name, row range or None) — rows chosen so the transform is defined on the slice
CHECK = [('output_norm.weight', None), ('token_embd.weight', (1000, 1256)), ('output.weight', (1000, 1256)),
         ('blk.0.attn_norm.weight', None), ('blk.0.post_attention_norm.weight', None), ('blk.0.attn_qkv.weight', (4096, 8192)),
         ('blk.0.attn_gate.weight', None), ('blk.0.ssm_alpha.weight', None), ('blk.0.ssm_beta.weight', None), ('blk.0.ssm_a', None),
         ('blk.0.ssm_dt.bias', None), ('blk.0.ssm_conv1d.weight', None), ('blk.0.ssm_norm.weight', None), ('blk.0.ssm_out.weight', None),
         ('blk.0.ffn_down.weight', (0, 256)), ('blk.3.attn_q.weight', (0, 1024)), ('blk.3.attn_k.weight', None), ('blk.3.attn_v.weight', None),
         ('blk.3.attn_output.weight', (0, 512)), ('blk.3.attn_q_norm.weight', None), ('blk.3.attn_k_norm.weight', None),
         ('blk.17.attn_qkv.weight', (4096, 8192)), ('blk.30.ssm_out.weight', None)]
ix = json.loads(fetch(HFB + 'model.safetensors.index.json', 0, 10 << 20))['weight_map']
hdr = {}


def hf_tensor(key, rows):
    k = key.replace('model.', 'model.language_model.', 1) if key.startswith('model.') else key
    if key == 'lm_head.weight': k = 'lm_head.weight'
    sh = ix[k]
    if sh not in hdr:
        n = struct.unpack('<Q', fetch(HFB + sh, 0, 8))[0]; hdr[sh] = (8 + n, json.loads(fetch(HFB + sh, 8, 8 + n)))
    base, h = hdr[sh]; e = h[k]; assert e['dtype'] in ('BF16', 'F32'), e; shape = e['shape']; a0, _ = e['data_offsets']
    es = 2 if e['dtype'] == 'BF16' else 4; rowb = int(np.prod(shape[1:])) * es; ra, rb = rows if rows else (0, shape[0])
    rawb = fetch(HFB + sh, base + a0 + ra * rowb, base + a0 + rb * rowb)
    if es == 4: return np.frombuffer(rawb, np.float32).reshape(rb - ra, *shape[1:])
    raw = np.frombuffer(rawb, np.uint16)
    x = (raw.astype(np.uint32) << 16).view(np.float32).reshape(rb - ra, *shape[1:])
    return x


def gg_tensor(meta, name, rows):
    dims, typ, off = meta['tensors'][name]; ne0 = dims[0]; nrow = int(np.prod(dims[1:])) if len(dims) > 1 else 1
    eb, bb = BB[typ]; rowb = ne0 // eb * bb; ra, rb = rows if rows else (0, nrow)
    raw = np.frombuffer(fetch(meta['url'], meta['data_start'] + off + ra * rowb, meta['data_start'] + off + rb * rowb), np.uint8)
    if typ == 'F32': x = raw.view(np.float32).reshape(rb - ra, ne0)
    else: x = quants.dequantize(raw.reshape(rb - ra, rowb), Q[typ]).reshape(rb - ra, ne0)
    if len(dims) == 1: x = x.reshape(ne0)
    return x, typ


def corr(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64); return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')


hfc = {}; ok = {}
for k in ORDER:
    meta = json.load(open(R76 / f'{k}_tensors.json')); bad = []
    print(f'== {k} {M[k][0]}')
    for g, rows in CHECK:
        key = g2hf.hf_name(g); x, typ = gg_tensor(meta, g, rows)
        if (key, rows) not in hfc: hfc[(key, rows)] = hf_tensor(key, rows)
        h = hfc[(key, rows)]; y = g2hf.to_hf(g, x, rows=rows)
        assert y.shape == h.shape, (g, y.shape, h.shape)
        r = corr(y, h); rraw = corr(x.reshape(h.shape) if x.size == h.size else x, h) if x.size == h.size else float('nan')
        rel = float(np.sqrt(((y - h) ** 2).mean() / max((h ** 2).mean(), 1e-30)))
        thr = 0.99 if k == 'base' else 0.9
        flag = r >= thr and (not np.isfinite(rraw) or r >= rraw - 1e-6)
        if g.endswith('norm.weight') and not g.endswith('ssm_norm.weight'): flag = flag and rel < 0.2
        if not flag: bad.append(g)
        print(f'   {g:32s} {typ:5s} {str(rows):14s} hf {key:44s} r {r:.5f} raw_r {rraw:.5f} relRMSE {rel:.4f} {"ok" if flag else "BAD"}')
    ok[k] = not bad; print(f'   -> {k} {"PASS" if not bad else "FAIL " + str(bad)}')
print('== R76 TENSORS', 'PASS' if all(ok.values()) else 'FAIL', ok)
