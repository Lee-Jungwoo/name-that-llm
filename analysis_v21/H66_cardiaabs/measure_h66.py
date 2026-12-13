"""v21-H66 K1 P0b judge (design c2124a6; rule fixed before results). Input = PC run outputs pulled to the server:
  out/v21/H66/pc/cardia_oof_lp.npz (+ cardia_oof_feat.npy for the reference LR line).
Judged line pc_oof_abs: PASS = Delta over Cq >= 2SD and CI low > 0 and Delta over Cql > 0; BUNDLE = Delta > 0 and CI low > -0.002; else FAIL.
Gates: G0 single BA in [0.40, 0.62] (> 0.76 = leak), G1 median best cosine (report; < 0.99 -> fold rule 'judge'), fold prompt-disjoint.
Undecided (budget): fewer than 2 full quarters (rows < 1,349).
    OMP_NUM_THREADS=2 nice -n 10 out/venv_torch/venv/bin/python -I analysis_v21/H66_cardiaabs/measure_h66.py [npz] > analysis_v21/H66_cardiaabs/logs/measure_h66.log 2>&1
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
import cq_base  # noqa: E402
import cands_h44 as C44  # noqa: E402
NPZ = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'out/v21/H66/pc/cardia_oof_lp.npz'
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y)
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)


def nested(base, add, sel, cols=None):   # verbatim H62/H63
    out = base.copy(); ws = []
    A = add if cols is None else np.where(np.isin(np.arange(18), cols)[None, :], add, 0.0)
    A = A * sel[:, None]
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * A[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
    return out, ws


z = np.load(NPZ, allow_pickle=False); st = json.loads(str(z['stats'])); rows_i = z['rows']
ZL = [str(l) for l in z['labels']]; PERM = [ZL.index(l) for l in LABELS]   # probe = alphabetical LABELS, cq_base = A order -> permute by name
assert sorted(ZL) == sorted(LABELS) and (np.array(ZL)[z['y']] == np.array(LABELS)[y[rows_i]]).all(), 'label names / row y mismatch'
rows = np.zeros(N, bool); rows[rows_i] = True
print('PC stats', json.dumps({k: v for k, v in st.items() if k != 'mid_checks'}), flush=True)
print('mid checks', st.get('mid_checks'), flush=True)
undecided = rows.sum() < 1349
lp = np.zeros((N, 18)); lp[rows_i] = z['oof_abs'][:, PERM]
CAND = {'pc_oof_abs': lp}
featf = NPZ.parent / 'cardia_oof_feat.npy'
if featf.exists():
    X = np.zeros((N, np.load(featf, mmap_mode='r').shape[1]), np.float32); X[rows_i] = np.load(featf).astype(np.float32)
    LR = np.zeros((N, 18))
    for k in range(5):
        a = (fold != k) & rows; bm = (fold == k) & rows
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-6; pca = PCA(512, random_state=0).fit((X[a] - mu) / sd)
        Za, Zb = pca.transform((X[a] - mu) / sd), pca.transform((X[bm] - mu) / sd); s2 = Za.std(0) + 1e-6; Za, Zb = Za / s2, Zb / s2
        best = None
        for C in (0.01, 0.03, 0.1, 0.3):
            pr = np.zeros(a.sum(), int)
            for ti, vi in GroupKFold(3).split(Za, y[a], G[a]): pr[vi] = LogisticRegression(C=C, max_iter=300).fit(Za[ti], y[a][ti]).predict(Za[vi])
            s = wba(y[a], pr); best = max(best or (s, C), (s, C))
        LR[bm] = LogisticRegression(C=best[1], max_iter=500).fit(Za, y[a]).predict_log_proba(Zb)
    CAND['pc_feat_lr(ref)'] = LR
L24 = C44.stackfile(ROOT / 'out/v21/H63/dl/lv/notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
allr = np.ones(N, bool); Cql, wl = nested(Cq, L24, allr)
srt = np.sort(Bn, 1); mg = srt[:, -1] - srt[:, -2]; low25 = mg <= np.quantile(mg, 0.25)
GEM = [LABELS.index(l) for l in LABELS if l.startswith('gemini')]
res = dict(rows=int(rows.sum()), Cq=round(wba(y, Cq.argmax(1)), 4), Cql=round(wba(y, Cql.argmax(1)), 4), pc=st)
for k, c in CAND.items():
    pc = c[rows].argmax(1); r = dict(ba_single=round(wba(y[rows], pc), 4))
    eb, ec = (Cq[rows].argmax(1) != y[rows]).astype(float), (pc != y[rows]).astype(float)
    r.update(err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4), acc_on_Cq_wrong=round(float(1 - ec[eb == 1].mean()), 4))
    for tag, base, sel, cols in (('over_Cq', Cq, rows, None), ('over_Cql', Cql, rows, None), ('over_Bn_ref', Bn, rows, None),
                                 ('over_Cq_low25', Cq, rows & low25, None), ('over_Cq_gemini_cols', Cq, rows, GEM)):
        Cc, w = nested(base, c, sel, cols); r[tag] = dict(w=w, **J.paired(y, base.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
    o, g = r['over_Cq'], r['over_Cql']
    gates = 0.40 <= r['ba_single'] <= 0.62 and st['prompt_disjoint']
    v = ('UNDECIDED(budget)' if undecided else 'GATE-FAIL' if not gates else
         'PASS' if o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0 else
         'BUNDLE' if o['delta'] > 0 and o['ci95'][0] > -0.002 else 'FAIL')
    r['verdict'] = v if k == 'pc_oof_abs' else 'REF:' + v; res[k] = r
    print(k, r['verdict'], json.dumps(r, default=str), flush=True)
o = res['pc_oof_abs']
print(f"\n판정 입력: pc_oof_abs {o['verdict']} | 단독 {o['ba_single']} · G1 {st['G1_median_cos']} ({st['variant']}, fold {st['fold_rule']}, disjoint {st['prompt_disjoint']}) "
      f"| Cq 위 Δ {o['over_Cq']['delta']:+.4f} {o['over_Cq']['ci95']} 고침 {o['over_Cq']['fix']} / 망침 {o['over_Cq']['brk']} (2SD {o['over_Cq']['two_sd']}) "
      f"| Cql {o['over_Cql']['delta']:+.4f} | low25 {o['over_Cq_low25']['delta']:+.4f} | Gemini 열 {o['over_Cq_gemini_cols']['delta']:+.4f}")
json.dump(res, open(HERE / ('measure_h66.json' if len(sys.argv) < 3 else sys.argv[2]), 'w'), indent=1, default=str)
