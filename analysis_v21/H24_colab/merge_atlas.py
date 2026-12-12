"""v21-H24 ATLAS: Colab(rows_{f} 순서) · PC(Claude = rows_claude 순서, GPT = rows_gpt_rev 순서) 점수를 rows_{f} 순서로 합침; 둘 다 있으면 평균.
  python merge_atlas.py <colab_dir> <pc_dir|-> <out_dir>   → <out_dir>/{gpt,claude}.npy + 행 수 · 겹친 행 차 출력"""
import sys
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[2] / 'out/v21/H24/atlas'
cd, pd_, od = sys.argv[1], sys.argv[2], Path(sys.argv[3]); od.mkdir(parents=True, exist_ok=True)
def ld(p):
    try: return np.load(p)
    except Exception: return None
for f in ('gpt', 'claude'):
    n = len(np.load(A / f'rows_{f}.npy')); acc = np.zeros((n, 5)); cnt = np.zeros(n); vals = []
    c = ld(f'{cd}/{f}_a.npy')
    if c is not None: vals.append(('colab', c))
    if pd_ != '-':
        p = ld(f'{pd_}/{f}_pc.npy')
        if p is not None: vals.append(('pc', p[::-1] if f == 'gpt' else p))
    ok = {}
    for nm, v in vals:
        assert v.shape == (n, 5), (nm, v.shape); m = np.isfinite(v).all(1); ok[nm] = m; acc[m] += v[m]; cnt[m] += 1
    out = np.full((n, 5), np.nan, np.float32); out[cnt > 0] = (acc[cnt > 0] / cnt[cnt > 0, None]).astype(np.float32)
    np.save(od / f'{f}.npy', out)
    msg = f'{f}: {int((cnt > 0).sum())}/{n} rows ' + ' '.join(f'{k} {int(m.sum())}' for k, m in ok.items())
    if len(vals) == 2:
        both = ok['colab'] & ok['pc']
        if both.any():
            a_, b_ = vals[0][1][both], vals[1][1][both]; d = np.abs((a_ - a_.mean(1, keepdims=True)) - (b_ - b_.mean(1, keepdims=True))).max()
            msg += f' | both {int(both.sum())}, centered max|colab−pc| {d:.4f}'
    print(msg)
