"""v21-H71 R1e-04 P0 재료 세기(design ebb1177 5장, 라벨 안 씀): H56 대리 꼴(Bn · Cq + INT4@c_kim) Kimi 큐에서 지금 덮개(104k) · (a) 138k · 40 % 띠에
H35 · H58 L69 풀링 1,168행이 몇 행 들어 있는가.  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H71_notwin/cover_count_h71.py"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
for p in ('analysis_v21/H56_kimint4', 'analysis_v21/H54_cqerr', 'analysis_v21/H36_glmint4', 'analysis_v21/H35_kimi', 'analysis_v21/H41_kirilltym/nbfiles'):
    sys.path.insert(0, str(ROOT / p))
import cq_base, p0_int4 as H36, kimi_plan as KP  # noqa: E402
from proxy_h56 import decide  # noqa: E402
b = cq_base.load(); labels = b['LABELS']; n = len(b['y'])
c_kim = json.load(open(ROOT / 'analysis_v21/H56_kimint4/ledger_h56.json'))['c_kim']
L = np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)
ids = set()
for f in ('out/v21/H35/kernel_out_p0/h35/pooled.npz', 'out/v21/H58/kernel_out_kimi2/h58/pooled.npz'):
    ids |= set(np.load(ROOT / f)['rows'].astype(str).tolist())
have = np.array([s in ids for s in b['ids']])
g = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
k0 = int(round(521)); ka = int(round(521 * 138 / 104)); k40 = int(round(0.40 * n))
out = dict(pooled_rows=int(have.sum()), cut_now=k0, cut_a=ka, cut_40=k40)
for bn in ('Bn', 'Cq'):
    X = b[bn]; order = np.argsort(-np.exp(X[:, g]).sum(1), kind='stable')
    XI, _ = H36.v1_update(X, L['int4'], order, c_kim); sI, lI, pI = decide(X, XI, labels)
    q, ctr = KP.candidates(sI, labels, pI, lI, np.zeros((n, 2)))
    out[bn] = dict(queue_len=int(len(q)), pooled_in_now=int(have[q[:k0]].sum()), pooled_in_a_band=int(have[q[k0:ka]].sum()),
                   pooled_in_40_band=int(have[q[k0:k40]].sum()), band_a_rows=int(len(q[k0:ka])), band_40_rows=int(len(q[k0:k40])))
print(json.dumps(out, ensure_ascii=False)); (ROOT / 'analysis_v21/H71_notwin/logs/cover_count_h71.json').write_text(json.dumps(out, indent=1))
