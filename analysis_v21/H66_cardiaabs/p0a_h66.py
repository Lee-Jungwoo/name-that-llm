"""v21-H66 K1 P0a (server CPU, design c2124a6): cardia PUBLIC oof_features -> proxies over Cq (H62/H63 rule, nested 0..3/0.05).
  (a) pubfeat_lr   = judged: LayerNorm-free standardize -> PCA 512 (fit on the outer-train part) -> multinomial LR, C by inner GroupKFold(3);
                     outer = B0 5 folds; no prompt-group info anywhere.
  (b) pubabs_mean5 = reference: mean of the 5 public abs heads' log-probs (heads may have seen the row -> optimistic).
  (c) pubabs_fold  = reference: per row the public abs head that best matches the public oof_probs (selection tied to the answer -> optimistic).
Launch gate for P0b (fixed before results): (a) Delta over Cq > 0 -> recommend launching K1 P0b; else default 'do not launch'.
    OMP_NUM_THREADS=2 nice -n 10 out/venv_torch/venv/bin/python -I analysis_v21/H66_cardiaabs/p0a_h66.py > analysis_v21/H66_cardiaabs/logs/p0a_h66.log 2>&1
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
import cq_base  # noqa: E402
import cands_h44 as C44  # noqa: E402
t0 = time.time()
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y)
assert (np.array(LABELS)[y] == tr.model.values).all()
D = ROOT / 'out/v21/H66/pc_in/cardia/cardia_qwen3_lora_out'
X = np.load(D / 'oof_features.npy').astype(np.float32); P = np.load(D / 'oof_probs.npy'); T = np.load(D / 'oof_targets.npy')
lab_c = [str(s) for s in json.load(open(D / 'label_classes.json'))]; PERM = [lab_c.index(l) for l in LABELS]
assert X.shape[0] == N and (np.array(lab_c)[T] == tr.model.values).all(), 'row order / targets != train.csv'
print('features', X.shape, 'targets == train labels: True', flush=True)
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)
def lsm(z): z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))


def nested(base, add, sel, cols=None):   # verbatim H62/H63
    out = base.copy(); ws = []
    A = add if cols is None else np.where(np.isin(np.arange(18), cols)[None, :], add, 0.0)
    A = A * sel[:, None]
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * A[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
    return out, ws


# (a) our LR on public features, B0 outer folds, inner GroupKFold(3) for C
LR = np.zeros((N, 18)); CS = [0.01, 0.03, 0.1, 0.3]; chosen = []
for k in range(5):
    a = fold != k; bm = fold == k
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-6
    pca = PCA(512, random_state=0).fit((X[a] - mu) / sd)
    Za, Zb = pca.transform((X[a] - mu) / sd), pca.transform((X[bm] - mu) / sd)
    s2 = Za.std(0) + 1e-6; Za, Zb = Za / s2, Zb / s2
    best = None
    for C in CS:
        pr = np.zeros(a.sum(), int)
        for ti, vi in GroupKFold(3).split(Za, y[a], G[a]):
            pr[vi] = LogisticRegression(C=C, max_iter=300).fit(Za[ti], y[a][ti]).predict(Za[vi])
        s = wba(y[a], pr); best = max(best or (s, C), (s, C))
    chosen.append(best[1])
    m = LogisticRegression(C=best[1], max_iter=500).fit(Za, y[a]); LR[bm] = m.predict_log_proba(Zb)
    print(f'fold {k}: C {best[1]} inner BA {best[0]:.4f} outer BA {wba(y[bm], LR[bm].argmax(1)):.4f} ({time.time()-t0:.0f}s)', flush=True)
# (b), (c) public heads
H = [torch.load(D / f'head_fold{k}.pt', map_location='cpu', weights_only=True) for k in range(5)]
with torch.no_grad():
    Xt = torch.tensor(X)
    def head(h, w):
        Z = torch.nn.functional.layer_norm(Xt, (Xt.shape[1],), h[f'norm_{w}']['weight'].float(), h[f'norm_{w}']['bias'].float())
        return (Z @ h[f'head_{w}']['weight'].float().T + h[f'head_{w}']['bias'].float()).numpy()
    ABS = np.stack([lsm(head(h, 'abs')) for h in H])
PROB = P[:, PERM]
err = np.abs(np.exp(ABS[:, :, PERM]) - P[None]).max(2); fsel = err.argmin(0)
CAND = {'pubfeat_lr': LR, 'pubabs_mean5': lsm(ABS.mean(0)[:, PERM]), 'pubabs_fold': ABS[fsel, np.arange(N)][:, PERM],
        'pub_oofprobs(H55 ref)': np.log(np.clip(PROB, 1e-9, 1))}
L24 = C44.stackfile(ROOT / 'out/v21/H63/dl/lv/notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
allr = np.ones(N, bool); Cql, wl = nested(Cq, L24, allr)
srt = np.sort(Bn, 1); mg = srt[:, -1] - srt[:, -2]; low25 = mg <= np.quantile(mg, 0.25)
GEM = [LABELS.index(l) for l in LABELS if l.startswith('gemini')]
res = dict(Bn=round(wba(y, Bn.argmax(1)), 4), Cq=round(wba(y, Cq.argmax(1)), 4), Cql=round(wba(y, Cql.argmax(1)), 4), lr_C=chosen)
print('\nBn', res['Bn'], '| Cq', res['Cq'], '| Cql', res['Cql'], wl, flush=True)
for k, lp in CAND.items():
    pc = lp.argmax(1); eb, ec = (Cq.argmax(1) != y).astype(float), (pc != y).astype(float)
    r = dict(ba_single=round(wba(y, pc), 4), agree_Cq=round(float((Cq.argmax(1) == pc).mean()), 4), err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4),
             acc_on_Cq_wrong=round(float(1 - ec[eb == 1].mean()), 4))
    for tag, base, sel, cols in (('over_Cq', Cq, allr, None), ('over_Cql', Cql, allr, None), ('over_Bn_ref', Bn, allr, None),
                                 ('over_Cq_low25', Cq, low25, None), ('over_Cq_gemini_cols', Cq, allr, GEM)):
        Cc, w = nested(base, lp, sel, cols); r[tag] = dict(w=w, **J.paired(y, base.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
    o, g = r['over_Cq'], r['over_Cql']
    v = ('PASS' if o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0 else
         'BUNDLE' if o['delta'] > 0 and o['ci95'][0] > -0.002 else 'FAIL')
    r['verdict_rule'] = v if k == 'pubfeat_lr' else 'REF:' + v
    res[k] = r
    print(k, r['verdict_rule'], json.dumps(r, default=str), flush=True)
a_ = res['pubfeat_lr']['over_Cq']
res['launch_P0b'] = bool(a_['delta'] > 0)
print(f"\n판정 입력(P0a): pubfeat_lr Cq 위 Δ {a_['delta']:+.4f} {a_['ci95']} → P0b 띄움 {'권함' if res['launch_P0b'] else '안 함(기본값)'} ({time.time()-t0:.0f}s)")
json.dump(res, open(HERE / 'p0a_h66.json', 'w'), indent=1, default=str)
np.savez_compressed(ROOT / 'out/v21/H66/p0a_lp.npz', **{k.split('(')[0]: v for k, v in CAND.items()})
