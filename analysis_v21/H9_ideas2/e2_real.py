"""v21-H9 E2 현실 판(design 4장, 결과 전 3d0261f): 프롬프트마다 m개 뽑은 가짜 test → A의 capped_agglo로 묶음 되찾기 → 묶음 안 Hungarian."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_h9 import load_base, wba, paired  # noqa: E402


def capped_agglo(S, cap=18, thr=0.02):   # A infer.py 그대로
    n = len(S); A = S.astype(np.float32).copy(); np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32); alive = np.ones(n, bool); lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf); k = int(np.argmax(M)); i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr: break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new; A[:, i] = new; A[i, i] = -np.inf; A[j] = -np.inf; A[:, j] = -np.inf
        size[i] += size[j]; alive[j] = False; lab[lab == j] = i
    return lab


def main(out):
    tr, L, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]; texts = tr.text.fillna('').astype(str).values
    res = {}
    for m in (2, 3, 6):
        reps = []; allo, alln, ally, allg = [], [], [], []
        for r in range(5):
            rs = np.random.RandomState(200 + r)
            ix = np.concatenate([rs.choice(np.flatnonzero(pid == p), m, replace=False) for p in np.unique(pid)])
            v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
            Xc = v.fit_transform(texts[ix]); G = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.15)
            Ls = L[ix]; base = Ls.argmax(1); pred = base.copy()
            for g in np.unique(G):
                rows = np.flatnonzero(G == g)
                if len(rows) < 2: continue
                ri, ci = linear_sum_assignment(-Ls[rows]); pred[rows[ri]] = ci
            # 되찾기 순도: 같은 묶음 쌍 중 같은 프롬프트 비율, 같은 프롬프트 쌍 중 같은 묶음 비율
            same_g = G[:, None] == G[None, :]; same_p = pid[ix][:, None] == pid[ix][None, :]; np.fill_diagonal(same_g, False); np.fill_diagonal(same_p, False)
            prec = float((same_g & same_p).sum() / max(1, same_g.sum())); rec = float((same_g & same_p).sum() / max(1, same_p.sum()))
            sizes = np.bincount(np.bincount(G)[np.bincount(G) > 0]).tolist()
            pr = paired(y[ix], base, pred, pid[ix], seed=r)
            reps.append(dict(delta=pr['delta'], fix=pr['fix'], brk=pr['brk'], pair_precision=round(prec, 3), pair_recall=round(rec, 3), size_hist=sizes))
            allo.append(base); alln.append(pred); ally.append(y[ix]); allg.append(pid[ix] * 10 + r)
        tot = paired(np.concatenate(ally), np.concatenate(allo), np.concatenate(alln), np.concatenate(allg))
        neg = sum(x['delta'] < 0 for x in reps)
        res[m] = dict(pooled=tot, reps=reps, n_neg=neg, p0=('PASS' if tot['p0'] == 'PASS' and neg <= 1 else 'FAIL'))
        print(m, json.dumps(res[m]), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / 'e2_real.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
