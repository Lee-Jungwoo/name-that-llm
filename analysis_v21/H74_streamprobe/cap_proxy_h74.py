"""v21-H74 design input (before the probe; labels only through the v21-H36 B0 proxy): BA of the A-approx base B0 with
INT4 V1 at the cover a 3,300 s streamed cap leaves, vs X_A (IQ3-A @ 0.243) — and the same with IQ3 on the rows after.
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H74_streamprobe/cap_proxy_h74.py | tee analysis_v21/H74_streamprobe/logs/cap_proxy_h74.log
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H36_glmint4'))
import p0_int4 as H36  # noqa: E402
from p0_int4 import load_base, LABELS, wba  # noqa: E402
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base  # noqa: E402

tr, logA, y, fold = load_base(); ids = tr.id.astype(str).values
L = np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)
assert [str(x) for x in L['labels']] == list(LABELS) and (L['ids'].astype(str) == ids).all()
J = cq_base.load()['J']; pid = tr.prompt_id.values
g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')
order = np.argsort(-np.exp(logA[:, [g53, gf]]).sum(1), kind='stable')
XA = H36.v1_update(logA, L['iq3_A'], order, 0.243)[0]; baA = wba(y, XA.argmax(1)); ba0 = wba(y, logA.argmax(1))
print(f'B0 {ba0:.4f} | X_A IQ3-A@0.243 {baA:.4f}')
out = {}
for c in (0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.243, 0.2946):
    z = H36.v1_update(logA, L['int4'], order, c)[0]
    d = J.paired(y, XA.argmax(1), z.argmax(1), pid, np.random.RandomState(0))
    out[f'int4@{c}'] = dict(ba=round(wba(y, z.argmax(1)), 4), d=d['delta'], ci95=d['ci95'])
    print(f'INT4 only @{c:<6} BA {wba(y, z.argmax(1)):.4f}  Δ vs X_A {d["delta"]:+.4f} [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}]')
# hybrid: INT4 on the first c rows, IQ3-A on the next rows up to cover c2 (one ll matrix, same update)
for c, c2 in ((0.10, 0.20), (0.10, 0.243), (0.12, 0.243)):
    n1 = int(c * len(y)); ll = L['iq3_A'].copy(); ll[order[:n1]] = L['int4'][order[:n1]]
    z = H36.v1_update(logA, ll, order, c2)[0]
    d = J.paired(y, XA.argmax(1), z.argmax(1), pid, np.random.RandomState(0))
    out[f'int4@{c}+iq3_to@{c2}'] = dict(ba=round(wba(y, z.argmax(1)), 4), d=d['delta'], ci95=d['ci95'])
    print(f'INT4 @{c} + IQ3-A to {c2}  BA {wba(y, z.argmax(1)):.4f}  Δ vs X_A {d["delta"]:+.4f} [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}]')
(HERE / 'logs/cap_proxy_h74.json').write_text(json.dumps(dict(ba0=ba0, baA=baA, arms=out), indent=1, default=float))
