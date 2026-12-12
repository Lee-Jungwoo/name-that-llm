"""v21-H27 CPU 대리(design.md ff4d581). 같은 prompt 묶음 안 상대 생성 점수 + 결합 디코딩.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H27_grprel/measure_h27.py [selftest|main|ref]
"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'analysis_v21/H17_resid'))
import judge_h20 as J  # noqa: E402
from judge_h20 import load_base, paired, fit_head  # noqa: E402
from ntl_eval import LABELS  # noqa: E402

OUT = ROOT / 'out/v21/H27'; OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
FAMS = {f: [i for i, l in enumerate(LABELS) if l.startswith(f)] for f in ('gpt', 'claude', 'gemini', 'glm')}


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def split_groups(pid, m, seed):
    rs = np.random.RandomState(1000 + seed); g = np.full(len(pid), -1); nxt = 0
    for p in np.unique(pid):
        ix = rs.permutation(np.flatnonzero(pid == p))
        for s in range(0, len(ix), m):
            g[ix[s:s + m]] = nxt; nxt += 1
    return g


def prep(X):
    X = np.asarray(X, np.float64).copy(); X[~np.isfinite(X)] = 0.0
    neg = (X < 0).any(0); X[:, ~neg] = np.log1p(X[:, ~neg])
    keep = X.std(0) > 1e-9; return X[:, keep]


class RelGen:
    """f_i = p_g + e_l + eps, eps ~ N(0, S). 맞춤 행은 train 완전 묶음(prompt)."""
    def __init__(self, X, y, pid):
        mu, sd = X.mean(0), X.std(0) + 1e-9; self.mu, self.sd = mu, sd; Z = (X - mu) / sd
        C = Z.copy()
        for p in np.unique(pid):
            mm = pid == p; C[mm] -= Z[mm].mean(0)
        self.E = np.stack([C[y == c].mean(0) for c in range(len(LABELS))])
        R = C - self.E[y]; self.P = LedoitWolf().fit(R).precision_

    def score(self, Zg, Ls):
        """Zg (m, d) 표준화 특징, Ls (n, m) 라벨 조합 → (n,) 로그 우도(상수 뺌)."""
        dev = Zg - Zg.mean(0)                          # (m, d)
        e = self.E[Ls]; e = e - e.mean(1, keepdims=True)  # (n, m, d)
        r = dev[None] - e
        return -0.5 * np.einsum('nmd,de,nme->n', r, self.P, r)


def decode(logA, g, rows_score, lam, K, assign):
    """rows_score(gi, idx, Ls)->(n,) 추가 점수(없으면 None). 반환 예측."""
    pred = logA.argmax(1).copy()
    for gi in np.unique(g):
        idx = np.flatnonzero(g == gi); m = len(idx)
        if m == 1 or (lam == 0 and not assign): continue
        cand = np.argsort(-logA[idx], 1)[:, :K]
        Ls = np.array(list(itertools.product(*cand)))
        if assign:
            ok = np.array([len(set(r)) == m for r in Ls]); Ls = Ls[ok]
            if len(Ls) == 0: continue
        sc = logA[idx[None, :], Ls].sum(1) if False else logA[idx, Ls].sum(1)
        if lam != 0: sc = sc + lam * rows_score(gi, idx, Ls)
        pred[idx] = Ls[sc.argmax()]
    return pred


def fam_br(y, a, b):
    return {f: dict(fix=int(((b == y) & (a != y) & np.isin(y, c)).sum()), brk=int(((b != y) & (a == y) & np.isin(y, c)).sum())) for f, c in FAMS.items()}


def run_card(tr, logA, y, fold, pid, g, feats, kind, lam, K, assign=True, shuffle=None, W=0.5):
    """kind: 'gen' 상대 생성 | 'disc' 묶음 중심화 18-way head. 5 fold 교차 맞춤."""
    X = feats.copy()
    if shuffle is not None:
        rs = np.random.RandomState(shuffle)
        for k in range(5):
            ix = np.flatnonzero(fold == k); X[ix] = X[rs.permutation(ix)]
    pred = logA.argmax(1).copy(); Cs = []
    for k in range(5):
        fit, app = fold != k, fold == k
        gk = np.where(app, g, -1)
        if kind == 'lda':   # G4: fold 맞춤 행 prompt 중심화 특징으로 LDA 8축 → 같은 RelGen
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
            mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-9; Zs = (X - mu) / sd; Cc = Zs.copy()
            for p in np.unique(pid[fit]):
                mm = fit & (pid == p); Cc[mm] -= Zs[mm].mean(0)
            L = LDA(n_components=8, solver='eigen', shrinkage='auto').fit(Cc[fit], y[fit]); Xl = Zs @ L.scalings_[:, :8]
            M = RelGen(Xl[fit], y[fit], pid[fit]); Z = (Xl - M.mu) / M.sd
            fn = lambda gi, idx, Ls: M.score(Z[idx], Ls)
        elif kind == 'gen':
            M = RelGen(X[fit], y[fit], pid[fit]); Z = (X - M.mu) / M.sd
            fn = lambda gi, idx, Ls: M.score(Z[idx], Ls)
        else:   # disc: 맞춤은 train 시뮬 묶음 중심화, 적용도 시뮬 묶음 중심화
            Xc = X.copy()
            for gi in np.unique(g):
                mm = g == gi; Xc[mm] -= X[mm].mean(0)
            hp, C = fit_head(Xc[fit], y[fit], pid[fit]); Cs.append(C)
            LP = np.log(np.clip(hp(Xc), 1e-9, 1))
            fn = lambda gi, idx, Ls: W * LP[idx, Ls].sum(1)
        sub = np.flatnonzero(app)
        pk = decode(logA, np.where(app, g, -1 - np.arange(len(g))), fn, lam if kind in ('gen', 'lda') else 1.0, K, assign)
        pred[sub] = pk[sub]
    return pred, Cs


def compare(y, old, new, pid, rs_seed=0):
    r = paired(y, old, new, pid, np.random.RandomState(rs_seed)); r['fam'] = fam_br(y, old, new)
    r['changed'] = int((old != new).sum()); return r


def verdict(r, rshuf):
    ok = r['delta'] >= r['two_sd'] and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'] and (r['delta'] - rshuf['delta']) >= r['two_sd']
    return 'PASS' if ok else ('FAIL' if r['delta'] <= 0 else '묶음')


def load_feats(tr):
    ids = tr.id.astype(str).values
    s = np.load(ROOT / 'out/v21/H17/sty_feats.npz', allow_pickle=True); assert (s['ids'].astype(str) == ids).all()
    t = np.load(ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True); assert (t['ids'].astype(str) == ids).all()
    q = np.load(ROOT / 'out/v21/H10/lik_qwen3_8b_train.npz', allow_pickle=True); assert (q['ids'].astype(str) == ids).all()
    sty, tok, lik = prep(s['S']), prep(t['X']), prep(q['F'])
    return {'G1': np.c_[sty, tok], 'G2': lik, 'G3': np.c_[sty, tok, lik]}


def main(mode):
    tr, logA, y, fold = load_base(); pid = tr.prompt_id.values; predA = logA.argmax(1)
    F = load_feats(tr); log('feats', {k: v.shape for k, v in F.items()}, 'BA A', round(J.wba(y, predA), 4))
    res = {}
    if mode == 'selftest':
        g = split_groups(pid, 3, 0)
        e2 = decode(logA, g, None, 0, 6, True)
        p0 = run_card(tr, logA, y, fold, pid, g, F['G1'], 'gen', 0.0, 6)[0]
        assert (p0 == e2).all(), 'λ 0 ≠ E2'
        log('selftest ok: λ0 == E2, E2 vs A', compare(y, predA, e2, pid)); return
    if mode == 'g4':
        for m, seeds in ((3, [0, 1, 2]), (2, [0]), (6, [0])):
            K = 6 if m <= 3 else 4
            for seed in seeds:
                g = split_groups(pid, m, seed); e2 = decode(logA, g, None, 0, K, True); key = f'm{m}_s{seed}'
                p = run_card(tr, logA, y, fold, pid, g, F['G1'], 'lda', 1.0, K)[0]; r = compare(y, e2, p, pid)
                ps = run_card(tr, logA, y, fold, pid, g, F['G1'], 'lda', 1.0, K, shuffle=7)[0]; rs_ = compare(y, e2, ps, pid)
                r['shuffle_delta'] = rs_['delta']; r['verdict'] = verdict(r, rs_); r['vs_A'] = compare(y, predA, p, pid)['delta']
                r['E2_vs_A'] = compare(y, predA, e2, pid)['delta']; res[key] = {'G4': r}
                log(key, 'G4 Δ', r['delta'], r['ci95'], '2SD', r['two_sd'], f"fix/brk {r['fix']}/{r['brk']}", 'shuf', r['shuffle_delta'], r['verdict'], 'vsA', r['vs_A'], 'E2vsA', r['E2_vs_A'], r['fam'])
                if key == 'm3_s0':
                    for lam in (0.5,):
                        p = run_card(tr, logA, y, fold, pid, g, F['G1'], 'lda', lam, K)[0]; r = compare(y, e2, p, pid)
                        res[key][f'G4_lam{lam}'] = r; log(key, 'G4 λ', lam, 'Δ', r['delta'], r['ci95'], r['two_sd'], f"{r['fix']}/{r['brk']}")
                json.dump(res, open(OUT / 'res_g4.json', 'w'), ensure_ascii=False, indent=1, default=str)
        log('done'); return
    ms = [3] if mode == 'main' else [2, 6]
    for m in ms:
        K = 6 if m <= 3 else 4
        for seed in ([0, 1, 2] if mode == 'main' else [0]):
            g = split_groups(pid, m, seed); e2 = decode(logA, g, None, 0, K, True)
            key = f'm{m}_s{seed}'; res[key] = {'E2_vs_A': compare(y, predA, e2, pid)}
            log(key, 'E2 vs A', res[key]['E2_vs_A']['delta'], res[key]['E2_vs_A']['two_sd'])
            cards = ['G1', 'G2', 'G3', 'D1'] if (mode == 'main' and seed == 0) else ['G1', 'G2', 'G3']
            for c in cards:
                if c == 'D1':
                    p, Cs = run_card(tr, logA, y, fold, pid, g, F['G1'], 'disc', 1.0, K, W=0.5)
                    r = compare(y, e2, p, pid); r['C'] = Cs
                    ps = run_card(tr, logA, y, fold, pid, g, F['G1'], 'disc', 1.0, K, W=0.5, shuffle=7)[0]
                else:
                    p = run_card(tr, logA, y, fold, pid, g, F[c], 'gen', 1.0, K)[0]; r = compare(y, e2, p, pid)
                    ps = run_card(tr, logA, y, fold, pid, g, F[c], 'gen', 1.0, K, shuffle=7)[0]
                rs_ = compare(y, e2, ps, pid); r['shuffle_delta'] = rs_['delta']; r['verdict'] = verdict(r, rs_)
                r['vs_A'] = compare(y, predA, p, pid)['delta']
                res[key][c] = r
                log(key, c, 'Δ', r['delta'], r['ci95'], '2SD', r['two_sd'], f"fix/brk {r['fix']}/{r['brk']}", 'shuf', r['shuffle_delta'], r['verdict'], 'vsA', r['vs_A'], r['fam'])
            if seed == 0:   # 참고 λ, 할당 없는 판
                for c in ['G1', 'G3']:
                    for lam in (0.25, 0.5):
                        p = run_card(tr, logA, y, fold, pid, g, F[c], 'gen', lam, K)[0]; r = compare(y, e2, p, pid)
                        res[key][f'{c}_lam{lam}'] = r; log(key, c, 'λ', lam, 'Δ', r['delta'], r['ci95'], r['two_sd'], f"{r['fix']}/{r['brk']}")
                    p = run_card(tr, logA, y, fold, pid, g, F[c], 'gen', 1.0, K, assign=False)[0]; r = compare(y, predA, p, pid)
                    res[key][f'{c}n_vsA'] = r; log(key, c + 'n (할당 없음) vs A', 'Δ', r['delta'], r['ci95'], r['two_sd'], f"{r['fix']}/{r['brk']}")
            json.dump(res, open(OUT / f'res_{mode}.json', 'w'), ensure_ascii=False, indent=1, default=str)
    log('done')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'main')
