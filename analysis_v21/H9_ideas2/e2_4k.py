"""v21-H9 E2 test 크기 판(design 5장, 결과 전): 라벨 150×m + Open Pool 방해 글 → 4,000행에서 capped_agglo → 묶음 안 Hungarian."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_h9 import load_base, wba, paired, LABELS  # noqa: E402
from e2_real import capped_agglo  # noqa: E402

N = 4000
ROOT = Path(__file__).resolve().parents[2]


def main(out):
    tr, L, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]
    texts = tr.text.fillna('').astype(str).values
    pool = pd.read_parquet(ROOT / 'data/open-pool/ntl_open_pool.parquet', columns=['text', 'model', 'prompt_group', 'flag_train_prompt_regen', 'flag_near_train_prompt'])
    pool = pool[(~pool.flag_train_prompt_regen.fillna(False).astype(bool)) & (~pool.flag_near_train_prompt.fillna(False).astype(bool)) & pool.model.isin(LABELS) & pool.prompt_group.notna()]
    l2i = {l: i for i, l in enumerate(LABELS)}
    pool = pool.reset_index(drop=True); gidx = pool.groupby('prompt_group').indices
    nu = pool.groupby('prompt_group').model.nunique(); valid = {m: nu.index[nu >= m].values for m in (2, 3)}
    print('pool rows', len(pool), 'groups', len(nu), flush=True)
    res = {}
    for m in (2, 3):
        allo, alln, ally, allg, reps = [], [], [], [], []
        for r in range(3):
            rs = np.random.RandomState(300 + r)
            ix = np.concatenate([rs.choice(np.flatnonzero(pid == p), m, replace=False) for p in np.unique(pid)])
            need = N - len(ix)
            groups = rs.permutation(valid[m])
            rows = []; tot_rows = 0
            for pg in groups:
                d = pool.iloc[gidx[pg]].drop_duplicates('model')
                rows.append(d.sample(min(m, len(d)), random_state=rs)); tot_rows += len(rows[-1])
                if tot_rows >= need: break
            D = pd.concat(rows).head(need)
            dl = D.model.map(l2i).values
            Ld = np.stack([L[rs.choice(np.flatnonzero(y == c))] for c in dl])
            T = np.r_[texts[ix], D.text.fillna('').astype(str).values]; LL = np.r_[L[ix], Ld]
            v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
            Xc = v.fit_transform(T); G = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.15)
            base = LL.argmax(1); pred = base.copy()
            for gg in np.unique(G):
                rr = np.flatnonzero(G == gg)
                if len(rr) < 2: continue
                ri, ci = linear_sum_assignment(-LL[rr]); pred[rr[ri]] = ci
            n = len(ix); Gl = G[:n]
            same_g = Gl[:, None] == Gl[None, :]; same_p = pid[ix][:, None] == pid[ix][None, :]; np.fill_diagonal(same_g, False); np.fill_diagonal(same_p, False)
            mixed = float(np.mean([np.any(G[n:] == Gl[i]) for i in range(n)]))   # 라벨 행 묶음에 방해 글이 섞인 비율
            prec = float((same_g & same_p).sum() / max(1, same_g.sum())); rec = float((same_g & same_p).sum() / max(1, same_p.sum()))
            pr = paired(y[ix], base[:n], pred[:n], pid[ix], seed=r)
            reps.append(dict(delta=pr['delta'], fix=pr['fix'], brk=pr['brk'], pair_precision=round(prec, 3), pair_recall=round(rec, 3), share_with_distractor=round(mixed, 3), n_rows=len(T)))
            allo.append(base[:n]); alln.append(pred[:n]); ally.append(y[ix]); allg.append(pid[ix] * 10 + r)
            print(m, r, reps[-1], flush=True)
        tot = paired(np.concatenate(ally), np.concatenate(allo), np.concatenate(alln), np.concatenate(allg))
        pmin = min(x['pair_precision'] for x in reps)
        res[m] = dict(pooled=tot, reps=reps, p0=('PASS' if tot['p0'] == 'PASS' and pmin >= 0.90 else 'FAIL'))
        print(m, json.dumps(res[m]['pooled']), res[m]['p0'], flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / 'e2_4k.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
