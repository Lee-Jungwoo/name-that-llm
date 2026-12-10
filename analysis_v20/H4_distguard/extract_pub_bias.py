"""v20-H4: 공개 native fold 가중치에서 centered.bias(18)만 뽑음(safetensors 머리를 직접 읽음, 패키지 없이). sha256은 공개 manifest와 맞춤."""
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'out/v20/H4/pubw/ntl-native-q8-multidepth-fivefold-0679'
man = json.loads((ROOT / 'out/v20/H3/pub/ntl-native-q8-multidepth-fivefold-0679/manifest.json').read_text())
DT = {'F32': np.float32, 'F64': np.float64, 'BF16': None, 'F16': np.float16}
out, hs = [], []
for k in range(5):
    raw = (D / f'fold{k}' / 'trainables.safetensors').read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    assert h == man['file_hashes'][f'fold{k}/trainables.safetensors'], (k, h)
    n = struct.unpack('<Q', raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    e = head['centered.bias']
    a, b = e['data_offsets']
    v = np.frombuffer(raw[8 + n + a:8 + n + b], dtype=DT[e['dtype']]).reshape(e['shape']).astype(np.float64)
    assert v.shape == (18,) and np.isfinite(v).all()
    out.append(v); hs.append(h)
    print(f'fold{k}: sha256 {h[:12]}… = manifest, centered.bias {e["dtype"]} {e["shape"]} mean {v.mean():+.4f} min {v.min():+.4f} max {v.max():+.4f}')
np.savez(Path(__file__).resolve().parent / 'pub_centered_bias.npz', centered_bias=np.stack(out), sha256=np.array(hs))
print('saved pub_centered_bias.npz', np.stack(out).shape)
