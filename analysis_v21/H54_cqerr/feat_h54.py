"""v21-H54 K2: q38r 27B 베이스(LoRA 끔) 중간층 masked mean pooled 특징 — 정직(베이스 사전학습만), 판정은 judge_h54.py(CPU).
코드는 H37 q38r_split.py(두 토막) 그대로 쓰고 POOL_LAYERS · MAX_LEN만 바꿈. 출력 npz: ids, layers, X (n, len(layers), H) fp16, time.
  python -u feat_h54.py --halves /content/parts --code in --train train.csv --ids in/rows_h54_gg.txt --tokenizer /content/m27 --out out/feat_gg.npz
  smoke(CPU, 작은 무작위 64층): python feat_h54.py --smoke ..."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--halves', required=True); ap.add_argument('--code', required=True, help='dir with q38r_split.py · q38r_reader.py')
ap.add_argument('--train', required=True); ap.add_argument('--ids', required=True); ap.add_argument('--tokenizer', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--bs', type=int, default=4); ap.add_argument('--max-len', type=int, default=256)
ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()
sys.path.insert(0, str(Path(a.code).resolve()))
import q38r_split as S  # noqa: E402
import q38r_reader as Q  # noqa: E402
LAYERS = list(range(4, 64, 4)) + [63]                 # 4, 8, …, 60, 63 (출력 = 그 층 디코더 블록 뒤)
Q.POOL_LAYERS = LAYERS; Q.MAX_LEN = a.max_len          # Half · batches가 모듈 전역을 읽음
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
tr = pd.read_csv(a.train); ids = [s.strip() for s in Path(a.ids).read_text().split() if s.strip()]
pos = {s: i for i, s in enumerate(tr.id.astype(str))}; assert all(s in pos for s in ids), 'ids 없음'
texts = tr.text.fillna('').values[[pos[s] for s in ids]].tolist()
tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
assert tok.convert_ids_to_tokens(248046) == '<|im_end|>' or a.smoke
t0 = time.time(); log = lambda *x: print(f'[{time.time() - t0:7.1f}s]', *x, flush=True)
log('rows', len(ids), 'layers', LAYERS, 'max_len', a.max_len, 'gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
dm = {'': 0} if torch.cuda.is_available() else None; dt = torch.float32 if a.smoke else None
loaders = [(lambda j=j: S.load_half(Path(a.halves) / f'part{j}', device_map=dm, quantized=not a.smoke, dtype=dt)) for j in range(len(S.PARTS))]
res = S.run_parts(loaders, tok, {'F': (texts, 248046 if not a.smoke else (tok.eos_token_id or 0), None)}, {}, bs=a.bs, log=log, parts=S.PARTS)
P = res['F']['pooled']; assert sorted(P) == LAYERS, sorted(P)
X = np.stack([P[l].numpy() for l in LAYERS], 1).astype(np.float16); assert np.isfinite(X.astype(np.float32)).all()
tm = res['_time']; s_row = sum(tm['F']) / len(ids)
np.savez_compressed(a.out, ids=np.array(ids), layers=np.array(LAYERS), X=X)
info = dict(rows=len(ids), shape=list(X.shape), s_per_row=round(s_row, 4), load_s=tm['_load'], peak_gib=tm.get('_peak_gib'), total_s=round(time.time() - t0, 1), max_len=a.max_len)
Path(a.out).with_suffix('.json').write_text(json.dumps(info, indent=1)); log('info', info)
print('== H54 FEAT DONE ==', flush=True)
