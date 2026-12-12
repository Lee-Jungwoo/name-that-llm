"""K4 R75 진단: 규칙 세 조건이 각각 몇 행에서 참인지(결과 판정 바꾸지 않음, 기록용)."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'analysis_v21/H29_pubdiff')); sys.argv = ['x']
import importlib.util
spec = importlib.util.spec_from_file_location('k4', ROOT / 'analysis_v21/H29_pubdiff/proxy_k4_shape.py')
src = open(spec.origin).read().split('\ntr, logA, y, fold = load_base()')[0]; ns = {'__file__': spec.origin}; exec(src, ns)
tr, logA, y, fold = ns['load_base'](); LABELS = ns['LABELS']; G4 = ns['G4']; gi = [LABELS.index(c) for c in G4]
base = logA.argmax(1); txt = tr.text.values; isg = np.isin(y, gi); out = dict(gpt_rows=0, close=0, agree=0, strong=0, all3=0, maxprob_q=[])
mp = []
for k in range(5):
    rows = np.flatnonzero((fold == k) & np.isin(base, gi)); m = ns['style_reader']().fit(txt[isg & (fold != k)], np.array(LABELS)[y[isg & (fold != k)]])
    cls = list(m.classes_); sp = m.predict_proba(txt[rows])[:, [cls.index(c) for c in G4]]; sc = logA[rows][:, gi]
    o = np.argsort(-sc, 1, kind='stable'); r = np.arange(len(rows)); w, ru = o[:, 0], o[:, 1]
    c1 = sc[r, w] - sc[r, ru] <= 0.20; c2 = sp.argmax(1) == ru; c3 = sp[r, ru] >= 0.55
    out['gpt_rows'] += len(rows); out['close'] += int(c1.sum()); out['agree'] += int((c1 & c2).sum()); out['strong'] += int(c3.sum()); out['all3'] += int((c1 & c2 & c3).sum()); mp += list(sp.max(1))
out['maxprob_q'] = [round(float(q), 3) for q in np.quantile(mp, [0.5, 0.9, 0.99, 1.0])]
print(json.dumps(out)); json.dump(out, open(ROOT / 'analysis_v21/H29_pubdiff/logs/diag_k4.json', 'w'))
