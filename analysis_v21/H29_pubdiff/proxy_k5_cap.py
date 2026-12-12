"""v21-H29 K5 대리: IQ3 GLM 우도 읽기 캡 160 → 256 · 384(같은 토큰 예산) on A 근사 OOF. design 덧붙임(결과 전)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.append(str(ROOT / 'out/v21/H29/kmods'))
from judge_h20 import load_base, paired, LABELS  # noqa
from threadpoolctl import threadpool_limits
import v1_stage as vs  # noqa
TED = ROOT / 'out/v21/H29/ext/teddy'; OUT = ROOT / 'analysis_v21/H29_pubdiff/logs'
LL = json.load(open(ROOT / 'out/v21/H29/kmods/ll_model.json')); W, HREF = LL['W'], LL['entropy_ref']; PFX = 30


def feats(cap, ids):
    d = pd.read_csv(TED / f'features_{cap}.csv', dtype={'id': str}).set_index('id').loc[ids]
    fl = d[[c for c in d if c.startswith('flash:')]]; gl = d[[c for c in d if c.startswith('glm53:')]]
    names = [c.split(':', 1)[1] for c in fl]; assert names == [c.split(':', 1)[1] for c in gl]
    X = np.column_stack([fl.values, gl.values, fl.values - gl.values]).astype(float)
    assert np.isfinite(X).all(); return X


def update(logA, ll18, sel_rows, n):
    order_pos = sel_rows  # rows in GLM-mass order (already sorted)
    frac = np.arange(len(order_pos)) / n; ramp = np.clip((frac - 0.30) / 0.10, 0, 1)
    llsel = ll18[order_pos]
    delta, info = vs.compute_hybrid_delta(logA, llsel, LABELS, W, HREF, hybrid_alpha=0.55, marg_w=1.2, marg_href=0.90)
    delta = delta + 0.10 * ramp[:, None] * (info['w3'] * vs.marginal_logodds(llsel, LABELS) - info['w18'] * llsel)
    z = logA.copy(); z[order_pos] += delta; return z.argmax(1)


def oof(X, y, fold, tag=None):
    cf = OUT / f'k5_ll_{tag}.npy'
    if tag and cf.exists(): return np.load(cf)
    ll = np.full((len(y), 18), np.nan)
    for k in range(5):
        h = fold == k; ll[h] = vs.predict_pb115(X[~h], y[~h], X[h], 18)
    if tag: np.save(cf, ll)
    return ll


def main():
    tr, logA, y, fold = load_base(); ids = tr.id.astype(str).values; n = len(y)
    L = np.diff(np.load(TED / 'glm53_prefix_scores.npz')['offsets'])  # ids order checked in K1 (same file)
    assert np.array_equal(np.load(TED / 'glm53_prefix_scores.npz')['ids'].astype(str), ids)
    g = [LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')]; mass = np.exp(logA)[:, g].sum(1); order = np.argsort(-mass, kind='stable')
    n40 = int(round(0.40 * n)); budget = (np.minimum(L, 160) + PFX)[order[:n40]].sum()
    base = logA.argmax(1); rs = np.random.RandomState(0); grp = tr.prompt_id.values; res = {}; preds = {}
    import os
    for cap in [int(c) for c in os.environ.get('K5_CAPS', '160,256,384').split(',')]:
        X = feats(cap, ids); ll = oof(X, y, fold, str(cap))
        cost = np.cumsum((np.minimum(L, cap) + PFX)[order]); m = int(np.searchsorted(cost, budget, side='right'))
        preds[f'{cap}_budget'] = update(logA, ll, order[:m], n); preds[f'{cap}_c40'] = update(logA, ll, order[:n40], n)
        glm_rec = lambda p: [round(float((p[y == c] == c).mean()), 4) for c in g]
        res[f'cap{cap}'] = dict(cover_budget=round(m / n, 4), glm_recall_budget=glm_rec(preds[f'{cap}_budget']), glm_recall_c40=glm_rec(preds[f'{cap}_c40']),
                               vs_base_budget=paired(y, base, preds[f'{cap}_budget'], grp, rs))
        print(cap, res[f'cap{cap}'], flush=True)
        if cap == 384:
            perm = np.random.RandomState(1).permutation(n); lls = oof(X[perm], y, fold, 'shuf384')
            res['shuffled384_vs_base'] = paired(y, base, update(logA, lls, order[:m], n), grp, rs)
    if len(preds) < 6: return
    res['MAIN_384b_vs_160'] = paired(y, preds['160_c40'], preds['384_budget'], grp, rs)
    res['256b_vs_160'] = paired(y, preds['160_c40'], preds['256_budget'], grp, rs)
    res['384c40_vs_160_upper'] = paired(y, preds['160_c40'], preds['384_c40'], grp, rs)
    m_ = res['MAIN_384b_vs_160']
    res['pass'] = bool(m_['delta'] >= m_['two_sd'] and m_['ci95'][0] > 0 and m_['fix'] > 1.3 * m_['brk'] and res['shuffled384_vs_base']['delta'] <= 0)
    json.dump(res, open(OUT / 'proxy_k5_cap.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if not k.startswith('cap')}, indent=1))


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        main()
