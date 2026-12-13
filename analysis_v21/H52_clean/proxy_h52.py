"""v21-H52 proxy (design 27b0ac1, rules fixed before results): drop OQ4 (q14-lora-v4) from n14b_clean in the H34 B frame.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H52_clean/proxy_h52.py > analysis_v21/H52_clean/logs/proxy_h52.log
"""
import json, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import judge_h20 as J  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

tr, S0m, y, fold = J.load_base(); ids = tr.id.astype(str).values; G = tr.prompt_id.values; N = len(y)
R = {n: J.lsm(np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz')['logits'].astype(np.float64)) for n in J.READERS}
bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
bl = [str(x) for x in bank['labels']]; perm = [bl.index(l) for l in LABELS]
pos = {s: i for i, s in enumerate(bank['ids'].astype(str))}; ix = np.array([pos[s] for s in ids])
def lp(p):
    p = p[ix][:, perm].astype(np.float64)
    return J.lsm(p) if p.min() < 0 else np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, 1))
nq8 = lp(bank['m_nq8'])
pb = np.load(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz', allow_pickle=False); assert (pb['y'] == bank['y']).all()
PBmt = lp(pb['mt_lr'])

def ours(f):
    d = np.load(ROOT / f, allow_pickle=False)
    lab = [str(x) for x in d['labels']]; assert (d['ids'].astype(str) == ids).all() and (d['y'] == y).all()
    return J.lsm(d['oof'][:, [lab.index(l) for l in LABELS]].astype(np.float64))
OQ4s = ours('out/v15/H11/oof.npz'); N14s = {'s42': ours('out/v15/H3/oof.npz'), 's1042': ours('out/v15/H3/s1042/oof.npz')}

g = np.round(np.arange(0, 2.01, 0.1), 2)
def nested(base, add, grid=g):
    out = base.copy(); ws = []
    for k in range(5):
        a = fold != k; b = fold == k
        w = max(grid, key=lambda w: (wba(y[a], (base[a] + w * add[a]).argmax(1)), -w)); ws.append(float(w)); out[b] = base[b] + w * add[b]
    return out, ws
def full(spine):
    S1, w1 = nested(spine, nq8); B, w2 = nested(S1, PBmt); return B, w1, w2

rdr = 3 * R['q14v5'] + 2 * R['q8v5'] + R['ll8v5']
spD = J.lsm(rdr / 6)
BD, w1, w2 = full(spD); baD = wba(y, BD.argmax(1))
print('B_D (=H34 B) BA', round(baD, 4), w1, w2, flush=True)
assert abs(baD - 0.7109) <= 0.001, 'B reproduction outside 0.7109 +- 0.001: stop'

res = dict(design='27b0ac1', stand_in=dict(OQ4='v15-H11 oof (Qwen3-14B L27, 0.6376)', N14B='v15-H3m oof (Qwen3-8B, 0.6164)'),
           single=dict(OQ4s=round(wba(y, OQ4s.argmax(1)), 4), **{f'N14s_{k}': round(wba(y, v.argmax(1)), 4) for k, v in N14s.items()}),
           mix_single={k: round(wba(y, (0.72 * OQ4s + 0.28 * v).argmax(1)), 4) for k, v in N14s.items()})
print('singles', res['single'], 'n14b mix single', res['mix_single'], flush=True)
for k, N14 in N14s.items():
    rs = np.random.RandomState(0)
    sp_base = J.lsm((rdr + 2.5 * (0.72 * OQ4s + 0.28 * N14)) / 8.5)
    sp_clean = J.lsm((rdr + 2.5 * N14) / 8.5)
    Bb, wb1, wb2 = full(sp_base); Bc, wc1, wc2 = full(sp_clean)
    r = dict(w_base=[wb1, wb2], w_clean=[wc1, wc2],
             spine_clean_vs_base=J.paired(y, sp_base.argmax(1), sp_clean.argmax(1), G, rs),
             MAIN_B_clean_vs_base=J.paired(y, Bb.argmax(1), Bc.argmax(1), G, rs),
             D_vs_base=J.paired(y, Bb.argmax(1), BD.argmax(1), G, rs),
             clean_vs_D=J.paired(y, BD.argmax(1), Bc.argmax(1), G, rs),
             changed_rows_clean_vs_base=int((Bb.argmax(1) != Bc.argmax(1)).sum()))
    res[k] = r
    for kk, v in r.items(): print(k, kk, json.dumps(v), flush=True)
d = res['s42']['MAIN_B_clean_vs_base']['delta']
band = 'lighter than band' if d >= -0.006 else ('inside band' if d >= -0.017 else 'heavier than band')
res['verdict_input'] = f"MAIN s42 Δ {d:+.4f} {res['s42']['MAIN_B_clean_vs_base']['ci95']} → {band} (R1c-09 LB −0.006 ~ −0.017)"
print('판정 입력:', res['verdict_input'])
(Path(__file__).parent / 'proxy_h52.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')
print('== PROXY H52 DONE ==')
