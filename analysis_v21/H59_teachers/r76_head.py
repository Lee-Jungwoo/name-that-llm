"""v21-H59 R76: read the GGUF head (metadata + tensor table) of the six files by HTTP range, no full download.
  python3 analysis_v21/H59_teachers/r76_head.py > analysis_v21/H59_teachers/logs/r76_head.log
Prints per file: arch, general.* name/quantized_by, imatrix keys, file type, tokenizer hash, n tensors, quant-type counts,
tensor names/shapes/types of blk.0 (linear attention) and blk.3 (full attention), plus non-block tensors.
Writes out/v21/H59/r76/<key>_tensors.json (name -> [shape, type, offset]) for r76_tensors.py."""
import hashlib, json, struct, sys, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); from models_h59 import M, ORDER, url  # noqa: E402
OUT = HERE.parents[1] / 'out/v21/H59/r76'; OUT.mkdir(parents=True, exist_ok=True)
QT = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K',
      13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 30: 'BF16'}


def fetch(u, a, b):
    req = urllib.request.Request(u, headers={'Range': f'bytes={a}-{b - 1}', 'User-Agent': 'python-urllib'})
    with urllib.request.urlopen(req, timeout=120) as r: return r.read()


class Buf:
    def __init__(s, u): s.u, s.d, s.p = u, b'', 0
    def need(s, n):
        while len(s.d) < s.p + n: s.d += fetch(s.u, len(s.d), len(s.d) + (8 << 20))
    def rd(s, fmt):
        n = struct.calcsize(fmt); s.need(n); v = struct.unpack_from('<' + fmt, s.d, s.p); s.p += n; return v if len(v) > 1 else v[0]
    def st(s):
        n = s.rd('Q'); s.need(n); v = s.d[s.p:s.p + n]; s.p += n; return v.decode('utf-8', 'replace')


SC = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def val(b, t):
    if t == 8: return b.st()
    if t == 9:
        et, n = b.rd('I'), b.rd('Q')
        if et == 8:
            h = hashlib.sha256()
            for _ in range(n): h.update(b.st().encode() + b'\0')
            return f'<str[{n}] sha {h.hexdigest()[:12]}>'
        sz = struct.calcsize(SC[et]); b.need(n * sz); raw = b.d[b.p:b.p + n * sz]; b.p += n * sz
        return f'<{SC[et]}[{n}] sha {hashlib.sha256(raw).hexdigest()[:12]}>' if n > 8 else list(struct.unpack_from('<' + SC[et] * n, raw))
    return b.rd(SC[t])


for k in ORDER:
    u = url(k); b = Buf(u)
    assert b.rd('I') == 0x46554747, 'magic'; ver = b.rd('I'); nt, nkv = b.rd('Q'), b.rd('Q')
    kv = {}
    for _ in range(nkv):
        key = b.st(); kv[key] = val(b, b.rd('I'))
    ten = {}
    for _ in range(nt):
        name = b.st(); nd = b.rd('I'); dims = [b.rd('Q') for _ in range(nd)]; t = b.rd('I'); off = b.rd('Q'); ten[name] = [dims, QT.get(t, t), off]
    al = kv.get('general.alignment', 32); data0 = (b.p + al - 1) // al * al
    json.dump(dict(url=u, data_start=data0, tensors=ten, kv={a: v for a, v in kv.items() if not str(v).startswith('<')}), open(OUT / f'{k}_tensors.json', 'w'))
    arch = kv.get('general.architecture'); cnt = {}
    for d, t, _ in ten.values(): cnt[t] = cnt.get(t, 0) + 1
    print(f'== {k}: {M[k][0]}@{M[k][1][:10]} {M[k][2]}  gguf v{ver} arch {arch} n_tensors {nt} n_kv {nkv} data_start {data0}')
    for a in sorted(kv):
        if a.startswith(('general.', 'quantize.', f'{arch}.')) or a.startswith('tokenizer.ggml.') and a.split('.')[-1] in ('model', 'pre', 'tokens', 'merges', 'bos_token_id', 'eos_token_id', 'add_bos_token', 'token_type'):
            v = kv[a]; print(f'   {a} = {str(v)[:150]}')
    print(f'   quant types {cnt}')
    for name, (d, t, _) in ten.items():
        if not name.startswith('blk.') or name.startswith(('blk.0.', 'blk.3.')): print(f'   T {name} {d} {t}')
