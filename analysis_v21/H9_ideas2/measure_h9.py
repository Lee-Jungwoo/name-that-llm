"""v21-H9 대리 측정 (design.md aabe0fe, 결과 전 고정).

    nice -n 10 .venv/bin/python analysis_v21/H9_ideas2/measure_h9.py <yuna_dir> analysis_v21/H9_ideas2/out
"""
import json, sys, os, re, types
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base, lsm  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

NBOOT = 2000


def load_residual():
    """사본 노트북 셀 11의 pngy_residual.py 원문 그대로 불러옴."""
    nb = json.load(open(ROOT / 'analysis_v20/H19_av734/kernel_Av734p20/ntl-v20-h19-av734p20.ipynb'))
    src = ''.join(nb['cells'][11]['source']); assert src.startswith('%%writefile pngy_residual.py')
    mod = types.ModuleType('pngy_residual'); exec(src.split('\n', 1)[1], mod.__dict__); return mod


def paired(y, old, new, groups, seed=0):
    rs = np.random.RandomState(seed)
    d = wba(y, new) - wba(y, old); fix = int(((new == y) & (old != y)).sum()); brk = int(((new != y) & (old == y)).sum())
    ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}; bs = []
    for _ in range(NBOOT):
        ix = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))]); bs.append(wba(y[ix], new[ix]) - wba(y[ix], old[ix]))
    n = len(y); f = (fix + brk) / n; sd = float(np.sqrt(f / n))
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    r = dict(ba_old=round(wba(y, old), 4), ba_new=round(wba(y, new), 4), delta=round(d, 4), ci95=[round(lo, 4), round(hi, 4)],
             fix=fix, brk=brk, f=round(f, 4), sd=round(sd, 4), two_sd=round(2 * sd, 4))
    r['p0'] = 'PASS' if (d >= 2 * sd and lo > 0 and fix + brk > 0) else 'FAIL'
    return r


# ---------- E1 ----------
def e1(R, tr, L, y, fold):
    texts = tr.text.fillna('').astype(str).values; lab = np.asarray(LABELS)
    ctrl = np.empty_like(y); cand = np.empty_like(y); info = {}
    P = np.exp(L); conf = P.max(1); pl = L.argmax(1)
    for k in range(5):
        trm, te = fold != k, np.flatnonzero(fold == k)
        m0 = R.Residual(LABELS).fit(texts[trm], lab[y[trm]])
        ctrl[te] = m0.predict_log_probability(L[te], texts[te]).argmax(1)
        cap = int(len(te) * 0.5 / 18); sel = []
        for c in range(18):
            rows = te[(pl[te] == c) & (conf[te] >= 0.7)]
            sel += list(rows[np.argsort(-conf[rows])][:cap])
        sel = np.array(sel, dtype=int)
        m1 = R.Residual(LABELS).fit(np.r_[texts[trm], texts[sel]], np.r_[lab[y[trm]], lab[pl[sel]]])
        cand[te] = m1.predict_log_probability(L[te], texts[te]).argmax(1)
        info[k] = dict(pseudo=int(len(sel)), pseudo_acc=round(float((pl[sel] == y[sel]).mean()), 3) if len(sel) else None)
    return ctrl, cand, info


# ---------- E2 ----------
def e2(L, y, pid, ms=(2, 3, 6, 18), reps=5):
    out = {}
    base = L.argmax(1)
    for m in ms:
        ds = []
        for r in range(reps):
            rs = np.random.RandomState(100 + r); pred = base.copy()
            for p in np.unique(pid):
                rows = rs.permutation(np.flatnonzero(pid == p))
                for s in range(0, len(rows), m):
                    g = rows[s:s + m]
                    if len(g) < 2: continue
                    ri, ci = linear_sum_assignment(-L[g]); pred[g[ri]] = ci
            ds.append(wba(y, pred) - wba(y, base))
        out[m] = dict(mean=round(float(np.mean(ds)), 4), min=round(float(np.min(ds)), 4), max=round(float(np.max(ds)), 4))
    return out


# ---------- 머리(E3 · F1 공통) ----------
CS, WS = (0.03, 0.1, 0.3), (0.1, 0.25, 0.5)


def head_oof(X, y, fold, pid):
    """fold k 확률 = fold ≠ k로 맞춘 LR(C는 그 안 4 fold logloss). 반환 (2699, 18) log p."""
    out = np.zeros((len(y), 18))
    for k in range(5):
        trm = np.flatnonzero(fold != k); te = np.flatnonzero(fold == k)
        best = None
        for C in CS:
            ll = 0.0
            for j in set(range(5)) - {k}:
                a = trm[fold[trm] != j]; b = trm[fold[trm] == j]
                sc = StandardScaler().fit(X[a]); m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[a]), y[a])
                p = np.clip(m.predict_proba(sc.transform(X[b])), 1e-9, 1); ll -= np.log(p[np.arange(len(b)), y[b]]).sum()
            if best is None or ll < best[0]: best = (ll, C)
        sc = StandardScaler().fit(X[trm]); m = LogisticRegression(C=best[1], max_iter=3000).fit(sc.transform(X[trm]), y[trm])
        out[te] = np.log(np.clip(m.predict_proba(sc.transform(X[te])), 1e-9, 1))
    return out


def mix_nested(L, H, y, fold):
    pred = np.empty_like(y); picks = {}
    cands = {w: (L + w * H).argmax(1) for w in WS}
    for k in range(5):
        trm = fold != k; w = max(WS, key=lambda w: wba(y[trm], cands[w][trm])); picks[k] = w
        pred[fold == k] = cands[w][fold == k]
    return pred, picks


def main(yuna, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tr, L, y, fold = load_base(); pid = tr.prompt_id.values; base = L.argmax(1)
    res = dict(n=len(y), ba_base=round(wba(y, base), 4))
    R = load_residual()

    c0, c1, info = e1(R, tr, L, y, fold)
    res['E1'] = dict(ctrl_vs_base=paired(y, base, c0, pid), cand_vs_ctrl=paired(y, c0, c1, pid), folds=info)
    print('E1', json.dumps(res['E1']), flush=True)

    res['E2_oracle_hungarian'] = e2(L, y, pid); print('E2', res['E2_oracle_hungarian'], flush=True)

    S = R.features(tr.text.fillna('').astype(str).values)
    Hc = head_oof(L.copy(), y, fold, pid); pc, wc = mix_nested(L, Hc, y, fold)
    res['ctrl_head'] = dict(vs_base=paired(y, base, pc, pid), w=wc); print('ctrl_head', res['ctrl_head'], flush=True)
    He = head_oof(np.c_[S, L], y, fold, pid); pe, we = mix_nested(L, He, y, fold)
    res['E3'] = dict(vs_base=paired(y, base, pe, pid), vs_ctrl=paired(y, pc, pe, pid), w=we); print('E3', res['E3'], flush=True)

    res['F1'] = {}
    for tag in ('gemma12b', 'q3_8b', 'q3_4b', 'q35_2b', 'llama8b'):
        F = pd.read_csv(Path(yuna) / f'{tag}_features.csv', dtype={'id': str}).set_index('id').reindex(tr.id.astype(str).values)
        assert F.notna().all().all(), tag
        X = F.values.astype(np.float64)
        H = head_oof(np.c_[X, L], y, fold, pid); p, w = mix_nested(L, H, y, fold)
        # 무리별 고침/망침(어디서 움직였나)
        fam = np.array([l.split('-')[0] for l in LABELS])
        mv = {f: dict(fix=int(((p == y) & (pc != y) & (fam[y] == f)).sum()), brk=int(((p != y) & (pc == y) & (fam[y] == f)).sum())) for f in np.unique(fam)}
        res['F1'][tag] = dict(vs_base=paired(y, base, p, pid), vs_ctrl=paired(y, pc, p, pid), w=w, by_family_vs_ctrl=mv)
        print('F1', tag, json.dumps(res['F1'][tag]['vs_ctrl']), mv, flush=True)

    (out / 'measure_h9.json').write_text(json.dumps(res, indent=1, default=str))
    print('판정 입력:', dict(E1=res['E1']['cand_vs_ctrl']['p0'], E2_m3=res['E2_oracle_hungarian'][3]['mean'], E3=res['E3']['vs_ctrl']['p0'],
                          **{f'F1_{t}': v['vs_ctrl']['p0'] for t, v in res['F1'].items()}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
