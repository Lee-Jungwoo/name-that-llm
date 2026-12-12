"""v21-H7 대리 측정 (design.md ff216d8, 결과 전 고정 판정).

    nice -n 10 .venv/bin/python analysis_v21/H7_postprior/measure_post.py analysis_v21/H7_postprior/out

대리 = B0 A 근사 OOF(judge_h20.load_base). 기준 = A의 decide_scores(s 0.30, ρ 0.35)를 2,699행에 한 번에.
"""
import json, sys, os
from pathlib import Path
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base, lsm  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

NBOOT, NSTRESS = 2000, 20
FAM = np.array([l.split('-')[0] for l in LABELS])


def sinkhorn_scores(logP, s, rho, prior=None):
    """A infer.py decide_scores 그대로(P = softmax(logP))."""
    P = np.exp(logP - logP.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    Q = P.copy()
    marg = np.clip(P.mean(0), 1e-6, None); marg /= marg.sum()
    if prior is None: prior = np.full(P.shape[1], 1.0 / P.shape[1])
    target = np.clip((1 - rho) * marg + rho * prior, 1e-6, None); target /= target.sum()
    for _ in range(100):
        Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return (1 - s) * np.log(P + 1e-12) + s * np.log(Q + 1e-12)


def base_scores(L):
    return sinkhorn_scores(L, 0.30, 0.35)


# ---- K2 무리 안 균형 ----
def fam_balance_full(S):
    S = S.copy(); pred = S.argmax(1)
    for f in np.unique(FAM):
        cols = np.flatnonzero(FAM == f)
        if len(cols) < 2: continue
        rows = np.flatnonzero(FAM[pred] == f)
        if len(rows) < 2 * len(cols): continue
        sub = S[np.ix_(rows, cols)]
        S[np.ix_(rows, cols)] = sinkhorn_scores(sub, 1.0, 1.0)
    return S


def fam_balance_band(S):
    """V51 GPT 셋 규칙을 모든 무리로: 조건부 확률 합의 초과분 r이 띠 2√(n(k−1)/k²) 밖일 때만 승산 × 1/(1+k r/n)."""
    S = S.copy(); pred = S.argmax(1)
    for f in np.unique(FAM):
        cols = np.flatnonzero(FAM == f); k = len(cols)
        if k < 2: continue
        rows = np.flatnonzero(FAM[pred] == f); n = len(rows)
        if n < 2: continue
        sub = S[np.ix_(rows, cols)]
        p = np.exp(sub - sub.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        dev = p.sum(0) - n / k; band = 2 * np.sqrt(n * (k - 1) / k ** 2)
        r = np.sign(dev) * np.clip(np.abs(dev) - band, 0, None)
        adj = -np.log(np.clip(1 + k * r / n, 1e-3, None))
        S[np.ix_(rows, cols)] = sub + adj[None, :]
    return S


# ---- K3 클래스 bias ----
def fit_bias(S, y, grid=np.round(np.arange(-1.0, 1.01, 0.1), 2), passes=3):
    b = np.zeros(S.shape[1])
    for _ in range(passes):
        for c in range(S.shape[1]):
            best = (wba(y, (S + b).argmax(1)), b[c])
            for g in grid:
                bb = b.copy(); bb[c] = g; v = wba(y, (S + bb).argmax(1))
                if v > best[0] + 1e-12: best = (v, g)
            b[c] = best[1]
    return b


# ---- K4 EM prior shift ----
def em_prior(L, iters=100, tol=1e-6):
    P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    pi_tr = np.full(P.shape[1], 1.0 / P.shape[1]); pi = pi_tr.copy()
    for _ in range(iters):
        Q = P * (pi / pi_tr)[None, :]; Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - pi).max() < tol: pi = new; break
        pi = new
    return np.log(Q + 1e-12), pi


def paired(y, old, new, groups, rs):
    d = wba(y, new) - wba(y, old); fix = int(((new == y) & (old != y)).sum()); brk = int(((new != y) & (old == y)).sum())
    ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}; bs = []
    for _ in range(NBOOT):
        ix = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))]); bs.append(wba(y[ix], new[ix]) - wba(y[ix], old[ix]))
    n = len(y); f = (fix + brk) / n; sd = float(np.sqrt(f / n))
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return dict(ba_old=round(wba(y, old), 4), ba_new=round(wba(y, new), 4), delta=round(d, 4), ci95=[round(lo, 4), round(hi, 4)],
                fix=fix, brk=brk, f=round(f, 4), sd=round(sd, 4), two_sd=round(2 * sd, 4))


def nested_pick(cands, y, fold):
    """cands: {key: pred (2699,)} (전체에 한 번 돈 결정). fold k는 나머지 fold BA 최고 key로."""
    out = np.empty_like(y); picks = {}
    for k in range(5):
        tr = fold != k
        key = max(cands, key=lambda c: wba(y[tr], cands[c][tr]))
        picks[k] = key; out[fold == k] = cands[key][fold == k]
    return out, picks


def stress(rule, L, y, seed=1):
    """불균형 test: Dirichlet(5) 클래스 비율로 부분표본, 기준 · 규칙을 그 표본에 다시 돌림."""
    rs = np.random.RandomState(seed); ds = []
    for _ in range(NSTRESS):
        w = rs.dirichlet(np.full(18, 5.0)); w = w / w.max()
        ix = np.concatenate([rs.choice(np.flatnonzero(y == c), int(round(w[c] * (y == c).sum())), replace=False) for c in range(18)])
        Ls, ys = L[ix], y[ix]
        ds.append(wba(ys, rule(Ls).argmax(1)) - wba(ys, base_scores(Ls).argmax(1)))
    return dict(mean=round(float(np.mean(ds)), 4), min=round(float(np.min(ds)), 4), max=round(float(np.max(ds)), 4))


def verdict(r, st):
    ok = r['delta'] >= r['two_sd'] and r['ci95'][0] > 0 and (st is None or st['mean'] >= 0)
    return 'PASS' if ok else ('FAIL(≤ −2SD)' if r['delta'] <= -r['two_sd'] else 'FAIL')


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tr, L, y, fold = load_base(); groups = tr.prompt_id.values
    rs = lambda: np.random.RandomState(0)
    S0 = base_scores(L); p0 = S0.argmax(1)
    res = dict(n=len(y), ba_argmax=round(wba(y, L.argmax(1)), 4), ba_base=round(wba(y, p0), 4),
               pred_count_argmax=np.bincount(L.argmax(1), minlength=18).tolist(), pred_count_base=np.bincount(p0, minlength=18).tolist(),
               labels=LABELS)
    res['argmax_vs_base'] = paired(y, p0, L.argmax(1), groups, rs())
    print('base', res['ba_base'], 'argmax', res['ba_argmax'], flush=True)

    # K1 grid
    grid = {(s, r): sinkhorn_scores(L, s, r).argmax(1) for s in (0, 0.15, 0.30, 0.50, 0.70, 1.0) for r in (0, 0.35, 0.70, 1.0)}
    res['K1_grid'] = {f'{s}_{r}': round(wba(y, p), 4) for (s, r), p in grid.items()}
    k1, picks = nested_pick(grid, y, fold)
    r1 = paired(y, p0, k1, groups, rs()); best = max(grid, key=lambda c: wba(y, grid[c]))
    st1 = stress(lambda Ls: sinkhorn_scores(Ls, *best), L, y)
    res['K1'] = dict(nested=r1, picks={k: f'{v[0]}_{v[1]}' for k, v in picks.items()}, full_best=f'{best[0]}_{best[1]}', stress_fullbest=st1, verdict=verdict(r1, st1))
    print('K1', res['K1'], flush=True)

    # K2 무리 안 균형(c 뒤)
    for nm, fn in (('K2_full', fam_balance_full), ('K2_band', fam_balance_band)):
        p = fn(S0).argmax(1); r = paired(y, p0, p, groups, rs()); st = stress(lambda Ls, fn=fn: fn(base_scores(Ls)), L, y)
        res[nm] = dict(fixed=r, stress=st, verdict=verdict(r, st)); print(nm, res[nm], flush=True)

    # K3 클래스 bias nested
    p3 = np.empty_like(y); bs = {}
    for k in range(5):
        trm = fold != k; b = fit_bias(S0[trm], y[trm]); bs[k] = b.round(2).tolist()
        p3[fold == k] = (S0[fold == k] + b).argmax(1)
    r3 = paired(y, p0, p3, groups, rs())
    insample = fit_bias(S0, y)
    res['K3'] = dict(nested=r3, bias_fold=bs, insample_ba=round(wba(y, (S0 + insample).argmax(1)), 4), verdict=verdict(r3, None))
    print('K3', res['K3']['nested'], res['K3']['insample_ba'], flush=True)

    # K4 EM prior shift
    E, pi = em_prior(L); r4 = paired(y, p0, E.argmax(1), groups, rs()); st4 = stress(lambda Ls: em_prior(Ls)[0], L, y)
    res['K4'] = dict(fixed=r4, pi_hat_min_max=[round(float(pi.min()), 4), round(float(pi.max()), 4)], stress=st4, verdict=verdict(r4, st4))
    print('K4', res['K4'], flush=True)

    # K5 온도
    tg = {t: sinkhorn_scores(L / t, 0.30, 0.35).argmax(1) for t in (0.5, 0.7, 1.0, 1.5, 2.0)}
    res['K5_grid'] = {str(t): round(wba(y, p), 4) for t, p in tg.items()}
    p5, pk5 = nested_pick(tg, y, fold); r5 = paired(y, p0, p5, groups, rs())
    bt = max(tg, key=lambda t: wba(y, tg[t])); st5 = stress(lambda Ls: sinkhorn_scores(Ls / bt, 0.30, 0.35), L, y)
    res['K5'] = dict(nested=r5, picks=pk5, full_best=bt, stress_fullbest=st5, verdict=verdict(r5, st5))
    print('K5', res['K5'], flush=True)

    (out / 'measure_post.json').write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    print('판정 입력:', {k: res[k]['verdict'] for k in ('K1', 'K2_full', 'K2_band', 'K3', 'K4', 'K5')}, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
