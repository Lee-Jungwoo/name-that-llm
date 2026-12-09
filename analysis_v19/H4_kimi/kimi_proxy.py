"""v19-H4 CPU proxy: what would a Kimi-K3 likelihood stage add on Kimi-vs-GPT/Claude top-2 rows?

Inputs (all local, no GPU):
  - v19 OOF readers (H9 0.3 / V17 0.7) for the top-2 choice (a proxy of A's final probabilities),
  - v19 SK argmax predictions saved by tools/eval/ntl_eval.py --save (baseline predictions),
  - public Kimi-K3 train likelihood features (teddybrown414/kimi-k3-likelihood-name-that-llm,
    kimi_k3_train_features.csv, 1,934 train rows, Kimi-K3 UD-Q1_0, max 192 tokens).
The Kimi head is a GroupKFold(prompt_id) logistic regression, so its scores are out-of-fold.
BA change is counted directly: one fixed row = +1/150/18 BA. No blend/gate/Sinkhorn/bootstrap is rebuilt;
the baseline SK predictions are taken as they are and only rows on the candidate pair are switched.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument('--feats', required=True)
ap.add_argument('--sk', required=True)
ap.add_argument('--train', default='data/name-that-llm/train.csv')
ap.add_argument('--h9', default='out/v15/H9/ntl_lora_v15h9_oof.npz')
ap.add_argument('--v17', default='out/v17/H1/oof.npz')
ap.add_argument('--n-test', type=int, default=4000)
ap.add_argument('--ref', action='append', default=[], help='reference-LM feature csv(s): add kimi minus ref columns')
ap.add_argument('--ref-only', action='store_true', help='control: use only the first --ref table (no Kimi)')
ap.add_argument('--out', required=True)
a = ap.parse_args()

v17 = np.load(a.v17, allow_pickle=True)
h9 = np.load(a.h9, allow_pickle=True)
sk = np.load(a.sk, allow_pickle=True)
labels = [str(x) for x in v17['labels']]
ids = v17['ids'].astype(str)
y = v17['y'].astype(int)
fold = v17['fold'].astype(int)
assert (h9['ids'].astype(str) == ids).all() and (sk['ids'].astype(str) == ids).all() and (sk['y'] == y).all()
pred0 = sk['sk'].astype(int)
N, C = len(y), len(labels)
K = labels.index('kimi-k3')
GPT = [i for i, l in enumerate(labels) if l.startswith('gpt')]
CLA = [i for i, l in enumerate(labels) if l.startswith('claude')]
GC = GPT + CLA

tr = pd.read_csv(a.train, usecols=['id', 'prompt_id', 'model']).set_index('id').loc[ids]
assert (tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy() == y).all()
groups = tr.prompt_id.to_numpy()

# reader mix (proxy of A's final probabilities for the top-2 choice)
lp = 0.3 * log_softmax(h9['oof'], 1) + 0.7 * log_softmax(v17['oof'], 1)
lp = log_softmax(lp, 1)
top2 = np.argsort(-lp, 1)[:, :2]
has_k = (top2 == K).any(1)
other = np.where(top2[:, 0] == K, top2[:, 1], top2[:, 0])
cand_gc = has_k & np.isin(other, GC)
cand_any = has_k

def ba(p):
    return float(np.mean([(p[y == c] == c).mean() for c in range(C)]))

out = {'ba_sk_base': ba(pred0), 'n_train': N}
out['kimi_recall_sk'] = float((pred0[y == K] == K).mean())
out['kimi_precision_sk'] = float((y[pred0 == K] == K).mean())
miss = pred0[(y == K) & (pred0 != K)]
out['kimi_misses_to'] = {'gpt': int(np.isin(miss, GPT).sum()), 'claude': int(np.isin(miss, CLA).sum()),
                         'other': int((~np.isin(miss, GC)).sum()), 'total': int(len(miss))}
out['cand_gc_frac'] = float(cand_gc.mean()); out['cand_any_frac'] = float(cand_any.mean())
out['cand_gc_test_rows'] = int(round(cand_gc.mean() * a.n_test))
out['cand_any_test_rows'] = int(round(cand_any.mean() * a.n_test))
out['cand_gc_kimi_rows'] = int((cand_gc & (y == K)).sum())
out['cand_gc_pair_true'] = int((cand_gc & ((y == K) | (y == other))).sum())
out['kimi_rows_in_cand_gc_share'] = float((cand_gc & (y == K)).sum() / (y == K).sum())
# oracle on the pair: every candidate row whose truth is kimi or the other label gets it right
orc = pred0.copy(); m = cand_gc & ((y == K) | (y == other)); orc[m] = y[m]
out['ba_oracle_pair_all_rows'] = ba(orc)

# Kimi-K3 features
F = pd.read_csv(a.feats, dtype={'id': str}).set_index('id')
cols = [c for c in F.columns if F[c].dtype.kind in 'fi']
if a.ref_only:
    F = pd.read_csv(a.ref[0], dtype={'id': str}).set_index('id').reindex(F.index)
for j, r in enumerate([] if a.ref_only else a.ref):
    R = pd.read_csv(r, dtype={'id': str}).set_index('id').reindex(F.index)
    for c in ('lp_mean', 'lp_std', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'ent_mean', 'fdg', 'surprise_mean', 'logrank_mean', 'top1', 'bpc'):
        F[f'd{j}_{c}'] = F[c] - R[c]
    F[f'r{j}_bpc'] = R['bpc']
cols = [c for c in F.columns if F[c].dtype.kind in 'fi']
out['feat_cols'] = len(cols)
have = np.isin(ids, F.index)
out['feat_rows'] = int(have.sum()); out['feat_kimi_rows'] = int((have & (y == K)).sum())
X = F.reindex(ids[have])[cols].to_numpy(np.float64)
X = np.nan_to_num(X)
yh, gh, idx = y[have], groups[have], np.flatnonzero(have)
s = np.zeros(len(idx))  # OOF kimi-vs-rest logit
for trn, val in GroupKFold(5).split(X, yh, gh):
    scl = StandardScaler().fit(X[trn])
    m_ = LogisticRegression(C=0.3, max_iter=2000, class_weight='balanced').fit(scl.transform(X[trn]), (yh[trn] == K).astype(int))
    s[val] = m_.decision_function(scl.transform(X[val]))
sfull = np.full(N, np.nan); sfull[idx] = s
isk = (yh == K)
out['auc_kimi_vs_all'] = float(roc_auc_score(isk, s))
gc_rows = isk | np.isin(yh, GC)
out['auc_kimi_vs_gpt_claude'] = float(roc_auc_score(isk[gc_rows], s[gc_rows]))
out['auc_kimi_vs_gpt'] = float(roc_auc_score(isk[isk | np.isin(yh, GPT)], s[isk | np.isin(yh, GPT)]))
out['auc_kimi_vs_claude'] = float(roc_auc_score(isk[isk | np.isin(yh, CLA)], s[isk | np.isin(yh, CLA)]))
# AUC inside the candidate rows (truth kimi vs truth = the other label)
cm = cand_gc & have & ((y == K) | (y == other))
out['cand_gc_with_feats_pair_rows'] = int(cm.sum())
if cm.sum() > 5 and 0 < (y[cm] == K).sum() < cm.sum():
    out['auc_in_cand_pair'] = float(roc_auc_score(y[cm] == K, sfull[cm]))
    out['auc_reader_in_cand_pair'] = float(roc_auc_score(y[cm] == K, lp[cm, K] - lp[cm, other[cm]]))
    out['auc_reader_plus_kimi_w1_in_cand_pair'] = float(roc_auc_score(y[cm] == K, lp[cm, K] - lp[cm, other[cm]] + sfull[cm]))

# switch rule on candidate rows with features, only where the SK prediction is on the pair
def apply(w, b=0.0, mask=None):
    p = pred0.copy()
    m = cand_gc & have & np.isin(pred0, [K]) | cand_gc & have & (pred0 == other)
    if mask is not None:
        m &= mask
    L = lp[:, K] - lp[np.arange(N), other] + w * np.nan_to_num(sfull) + b
    p[m] = np.where(L[m] > 0, K, other[m])
    return p

grid = [(w, b) for w in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0) for b in (-1.0, -0.5, 0.0, 0.5, 1.0)]
rows = []
for w, b in grid:
    p = apply(w, b)
    rows.append({'w': w, 'b': b, 'ba': ba(p), 'd': ba(p) - out['ba_sk_base'],
                 'fix': int(((p == y) & (pred0 != y)).sum()), 'break': int(((p != y) & (pred0 == y)).sum())})
g = pd.DataFrame(rows)
out['grid_best'] = g.sort_values('d', ascending=False).head(5).to_dict('records')
out['w1_b0'] = rows[[i for i, r in enumerate(rows) if r['w'] == 1.0 and r['b'] == 0.0][0]]
out['w0_b0_reader_only'] = rows[[i for i, r in enumerate(rows) if r['w'] == 0.0 and r['b'] == 0.0][0]]
# nested: choose (w,b) on 4 folds, apply on the 5th
pn = pred0.copy()
for f in np.unique(fold):
    inner = fold != f
    sc = []
    for w, b in grid:
        p = apply(w, b, mask=inner)
        sc.append(float(np.mean([(p[(y == c) & inner] == c).mean() for c in range(C)])))
    w, b = grid[int(np.argmax(sc))]
    pf = apply(w, b, mask=(fold == f))
    pn[fold == f] = pf[fold == f]
out['nested_ba'] = ba(pn); out['nested_d'] = ba(pn) - out['ba_sk_base']
out['nested_fix'] = int(((pn == y) & (pred0 != y)).sum()); out['nested_break'] = int(((pn != y) & (pred0 == y)).sum())
out['feat_cover'] = float(have.mean())
out['nested_d_scaled_full_cover'] = out['nested_d'] / out['feat_cover']
out['kimi_recall_nested'] = float((pn[y == K] == K).mean())
print(json.dumps(out, indent=1))
json.dump(out, open(a.out, 'w'), indent=1)

# SK-anchored rule: keep the SK prediction unless the out-of-fold Kimi head is confident against it
# (pred0 == other and s > t -> kimi; pred0 == kimi and s < -t -> other). t chosen on 4 folds, applied on the 5th.
def anchored(t, mask=None):
    p = pred0.copy()
    sv = np.nan_to_num(sfull)
    m = cand_gc & have
    if mask is not None:
        m &= mask
    up = m & (pred0 == other) & (sv > t)
    dn = m & (pred0 == K) & (sv < -t)
    p[up] = K
    p[dn] = other[dn]
    return p

T = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 99.0]
rowsA = []
for t in T:
    p = anchored(t)
    rowsA.append({'t': t, 'd': ba(p) - out['ba_sk_base'], 'fix': int(((p == y) & (pred0 != y)).sum()),
                  'break': int(((p != y) & (pred0 == y)).sum())})
pa = pred0.copy()
for f in np.unique(fold):
    inner = fold != f
    sc = [float(np.mean([(anchored(t, inner)[(y == c) & inner] == c).mean() for c in range(C)])) for t in T]
    pa[fold == f] = anchored(T[int(np.argmax(sc))], fold == f)[fold == f]
out['anchored_grid'] = rowsA
out['anchored_nested_d'] = ba(pa) - out['ba_sk_base']
out['anchored_nested_fix'] = int(((pa == y) & (pred0 != y)).sum())
out['anchored_nested_break'] = int(((pa != y) & (pred0 == y)).sum())
out['anchored_nested_d_scaled_full_cover'] = out['anchored_nested_d'] / out['feat_cover']
print('ANCHORED', json.dumps({k: out[k] for k in out if k.startswith('anchored')}))
json.dump(out, open(a.out, 'w'), indent=1)
