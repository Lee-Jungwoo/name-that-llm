"""v21-H62 결과 뒤 참고(R55, 판정 안 바꿈): pt_e14v2 PASS 분해 — E11 바탕(묶음 중심화 없음) · E14v2 style 성분(되찾은 묶음 중심화) 각각 Cq 위,
그리고 E14v2를 E11 위에(E11을 Cq에 먼저 넣은 바탕) 더한 몫.
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H62_honestoof/supp_h62.py > analysis_v21/H62_honestoof/logs/supp_h62.log"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.argv = [sys.argv[0], '--noop']
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base, cands_h62 as CC  # noqa: E402
b = cq_base.load(); y, fold, G, J, LABELS, wba, Cq = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Cq'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y)
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)
def nested(base, add):
    out = base.copy(); ws = []
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * add[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * add[bm]
    return out, ws
E = CC.KG / 'petertony25__ntl-e14-artifacts/E14_Artifacts/E14v2'
d = pd.read_csv(E / 'e14_v2_oof_probabilities.csv'); r = CC.by_id(d.id.astype(str), ids)
def grab(df, pre):
    X = np.zeros((N, 18)); X[r if df is d else CC.by_id(df.id.astype(str), ids)] = df[[f'{pre}{l}' for l in LABELS]].values; return CC.to_lp(X, LABELS, LABELS)[0]
E14, E11 = grab(d, 'E14v2::'), grab(d, 'E11::')
ds = pd.read_csv(E / 'e14_v2_style_oof_probabilities.csv'); sty_cols = [c for c in ds.columns if '::' in c]; print('style csv columns sample', sty_cols[:4], len(sty_cols))
pre = sty_cols[0].split('::')[0] + '::'; ST = grab(ds, pre) if all(f'{pre}{l}' in ds.columns for l in LABELS) else None
res = {}
for nm, L, base in (('E14v2_over_Cq', E14, Cq), ('E11_over_Cq', E11, Cq), ('style_over_Cq', ST, Cq)):
    if L is None: continue
    C2, w = nested(base, L); res[nm] = dict(w=w, ba_single=round(wba(y, L.argmax(1)), 4), **J.paired(y, base.argmax(1), C2.argmax(1), G, np.random.RandomState(62)))
CqE11, w11 = nested(Cq, E11)
C3, w = nested(CqE11, E14); res['E14v2_over_Cq+E11'] = dict(w=w, base_w=w11, **J.paired(y, CqE11.argmax(1), C3.argmax(1), G, np.random.RandomState(62)))
for k, v in res.items(): print(k, json.dumps(v))
json.dump(res, open(HERE / 'supp_h62.json', 'w'), indent=1)
