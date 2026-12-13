"""v21-H69 R55 code probe (after v0): OVO pair logistic coefficients with v0 weights (1/n_class) vs mean-1 weights, Bn, fold 0, K10 first 4 pairs."""
import sys, numpy as np
sys.argv = [sys.argv[0], 'test']
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import stack_h69 as S
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
y, fold, X = S.y, S.fold, S.Bn
cw = np.bincount(y, minlength=18).astype(float)
top2 = np.sort(np.argsort(-X, 1)[:, :2], 1)
for a, b in S.K10[:4]:
    lo, hi = min(a, b), max(a, b); route = (top2[:, 0] == lo) & (top2[:, 1] == hi)
    tr = route & (fold != 0) & np.isin(y, [a, b]); te = route & (fold == 0) & np.isin(y, [a, b])
    F = S.ovo_feats(X, X, tr, a, b); sc = StandardScaler().fit(F); t = (y[tr] == a).astype(int)
    for nm, sw in (('as-coded 1/n', 1.0 / cw[y[tr]]), ('mean-1', (1.0 / cw[y[tr]]) / (1.0 / cw[y[tr]]).mean())):
        lr = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(F), t, sample_weight=sw)
        p = lr.predict_proba(sc.transform(S.ovo_feats(X, X, te, a, b)))[:, 1]
        acc = ((p > 0.5) == (y[te] == a)).mean(); base = ((X[te, a] > X[te, b]) == (y[te] == a)).mean()
        print(S.L[a], S.L[b], nm, 'coef|max|', round(float(np.abs(lr.coef_).max()), 4), 'pair acc fold0', round(acc, 3), 'base', round(base, 3), 'n', int(te.sum()), flush=True)
