"""v21-H27 덧붙임 2(design 33139da): G4-m2 재현(시드 1·2·3) + D2 묶음 친구 A 확률 결합 머리(m3 시드 0)."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_h27 as H  # noqa: E402


def mates_feat(PA, g):
    M = np.zeros_like(PA)
    for gi in np.unique(g):
        idx = np.flatnonzero(g == gi)
        if len(idx) == 1: continue
        for a in idx: M[a] = PA[[b for b in idx if b != a]].max(0)
    return M


def d2(logA, y, fold, g, shuffle=None):
    PA = np.exp(logA); Mt = mates_feat(PA, g)
    if shuffle is not None:
        rs = np.random.RandomState(shuffle)
        for k in range(5):
            ix = np.flatnonzero(fold == k); Mt[ix] = Mt[rs.permutation(ix)]
    X = np.c_[logA, Mt]; LP = np.zeros_like(logA)
    for k in range(5):
        fit, app = fold != k, fold == k
        sc = StandardScaler().fit(X[fit]); m = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X[fit]), y[fit])
        LP[app] = np.log(np.clip(m.predict_proba(sc.transform(X[app])), 1e-9, 1))
    return H.decode(LP, g, None, 0, 6, True)


def main():
    tr, logA, y, fold = H.load_base(); pid = tr.prompt_id.values; predA = logA.argmax(1); F = H.load_feats(tr); res = {}
    for seed in (1, 2, 3):
        g = H.split_groups(pid, 2, seed); e2 = H.decode(logA, g, None, 0, 6, True)
        p = H.run_card(tr, logA, y, fold, pid, g, F['G1'], 'lda', 1.0, 6)[0]; r = H.compare(y, e2, p, pid)
        res[f'G4_m2_s{seed}'] = r; H.log(f'G4 m2 s{seed} Δ', r['delta'], r['ci95'], '2SD', r['two_sd'], f"{r['fix']}/{r['brk']}")
    g = H.split_groups(pid, 3, 0); e2 = H.decode(logA, g, None, 0, 6, True)
    p = d2(logA, y, fold, g); r = H.compare(y, e2, p, pid); ps = d2(logA, y, fold, g, shuffle=7); rs_ = H.compare(y, e2, ps, pid)
    r['shuffle_delta'] = rs_['delta']; r['verdict'] = H.verdict(r, rs_); r['vs_A'] = H.compare(y, predA, p, pid)['delta']
    res['D2_m3_s0'] = r; H.log('D2 m3 s0 Δ', r['delta'], r['ci95'], '2SD', r['two_sd'], f"{r['fix']}/{r['brk']}", 'shuf', r['shuffle_delta'], r['verdict'], 'vsA', r['vs_A'], r['fam'])
    json.dump(res, open(H.OUT / 'res_d2.json', 'w'), ensure_ascii=False, indent=1, default=str); H.log('done')


main()
