"""v21-H33 R2-01 gauss v2 (design 62f5dce + 2c677e4): Av734p20 gauss.py(셀 13) 위에
Tukey sign|x|^β + 행 L2 → 해석적 비선형 축소(LW 2020) Se · Sp → Student-t ν(singleton · exact · EM 모두).
fit/scores 꼴은 gauss.py와 같음. 기존 gauss.py는 고치지 않음."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'analysis_v21/H11_s10pre/src'))
import gauss as ga  # noqa: E402

BETA, NU = 0.5, 10.0


def pre(X, beta=BETA):
    X = np.asarray(X, dtype=np.float64); X = np.sign(X) * np.abs(X) ** beta
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def nl_shrink(X, n):
    """Ledoit & Wolf (2020) analytical nonlinear shrinkage of the covariance of centred rows X (n effective samples)."""
    p = X.shape[1]; S = X.T @ X / n; S = 0.5 * (S + S.T)
    lam, u = np.linalg.eigh(S); o = np.argsort(lam); lam, u = np.clip(lam[o], 0, None), u[:, o]
    m = min(p, n); lam_t = lam[max(0, p - n):]; lam_t = np.clip(lam_t, 1e-12, None)
    L = np.tile(lam_t, (m, 1)).T; h = n ** (-1 / 3); H = h * L.T; x = (L - L.T) / H
    ft = (3 / 4 / np.sqrt(5)) * np.mean(np.maximum(1 - x ** 2 / 5, 0) / H, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        Hf = (-3 / 10 / np.pi) * x + (3 / 4 / np.sqrt(5) / np.pi) * (1 - x ** 2 / 5) * np.log(np.abs((np.sqrt(5) - x) / (np.sqrt(5) + x)))
    edge = np.isclose(np.abs(x), np.sqrt(5)); Hf[edge] = (-3 / 10 / np.pi) * x[edge]
    Hft = np.mean(Hf / H, axis=1)
    if p <= n:
        c = p / n; d = lam_t / ((np.pi * c * lam_t * ft) ** 2 + (1 - c - np.pi * c * lam_t * Hft) ** 2)
    else:
        Hf0 = (1 / np.pi) * (3 / 10 / h ** 2 + 3 / 4 / np.sqrt(5) / h * (1 - 1 / 5 / h ** 2) * np.log((1 + np.sqrt(5) * h) / (1 - np.sqrt(5) * h))) * np.mean(1 / lam_t)
        d0 = 1 / (np.pi * (p - n) / n * Hf0); d1 = lam_t / (np.pi ** 2 * lam_t ** 2 * (ft ** 2 + Hft ** 2))
        d = np.r_[np.full(p - n, d0), d1]
    return (u * d) @ u.T


def fit(X, y, prompts, cfg=None, nl=True, beta=BETA):
    """gauss.fit 그대로에 (1) pre(X) (2) Se · Sp를 NL 축소로. nl=False면 축소는 LW(gauss.fit과 같음)."""
    c = dict(ga.DEFAULT); c.update(cfg or {})
    X = pre(X, beta) if beta is not None else np.asarray(X, dtype=np.float64); y = np.asarray(y); N, D = X.shape
    pu, pinv = np.unique(np.asarray(prompts), return_inverse=True); G = len(pu)
    mx = X.mean(0); sx = X.std(0); sx = np.where(sx > 1e-8, sx, 1.0); Xs = (X - mx) / sx
    Pm = np.zeros((G, D)); np.add.at(Pm, pinv, Xs); Pm /= np.bincount(pinv)[:, None]; R = Xs - Pm[pinv]
    d = int(min(c["d"], N - G - 1, D))
    if N < D:
        w, U = np.linalg.eigh(R @ R.T); o = np.argsort(w)[::-1][:d]; w, U = np.clip(w[o], 1e-12, None), U[:, o]; V = (R.T @ U) / np.sqrt(w)
    else:
        _, _, Vt = np.linalg.svd(R, full_matrices=False); V = Vt[:d].T
    Z = Xs @ V; d = Z.shape[1]
    mu, P, ng = ga._two_way(Z, y, pinv, G)
    E = Z - mu[y] - P[pinv]; dof = max(N - G - len(np.unique(y)) + 1, 1); Pc = P - P.mean(0)
    if nl:
        Se = nl_shrink(E, dof); Sp = nl_shrink(Pc, max(G - 1, 1)) - np.mean(1.0 / ng) * Se; ae = ap = -1.0
    else:
        Se_raw = E.T @ E / dof; ae = ga._lw_shrinkage(E); Se = ga._shrunk(Se_raw, ae)
        Sp_raw = Pc.T @ Pc / max(G - 1, 1) - np.mean(1.0 / ng) * Se_raw; ap = ga._lw_shrinkage(Pc)
        tr = max(np.trace(Sp_raw), 1e-8 * np.trace(Se)); Sp = (1 - ap) * Sp_raw + ap * (tr / d) * np.eye(d)
    Sp = Sp * c["sp_scale"]
    L = np.linalg.cholesky(Se); Li = np.linalg.inv(L); M = Li @ Sp @ Li.T; M = 0.5 * (M + M.T)
    lam, Q = np.linalg.eigh(M); lam = np.clip(lam, c["lam_floor"], None); A = Q.T @ Li
    return {"mx": mx, "sx": sx, "W": V @ A.T, "m": mu @ A.T, "lam": lam, "T1": 1.0, "Tg": 1.0, "beta": beta,
            "info": {"d": int(d), "nl": nl, "a_e": round(float(ae), 4), "a_p": round(float(ap), 4),
                     "lam_pct": np.round(np.percentile(lam, [5, 50, 95, 100]), 3).tolist()}, "cfg": c}


def transform(X, prm):
    X = pre(X, prm["beta"]) if prm.get("beta") is not None else np.asarray(X, dtype=np.float64)
    return ((X - prm["mx"]) / prm["sx"]) @ prm["W"]


def _t(q, dim, nu):
    """가우시안 −½q 대신 다변량 t 로그 핵."""
    return -0.5 * q if nu is None else -(nu + dim) / 2 * np.log1p(q / nu)


def singleton_ll(U, m, lam, nu):
    R = U[:, None, :] - m[None]; return _t((R ** 2 / (1 + lam)).sum(-1), U.shape[1], nu)


def exact_table(U, m, lam, nu):
    Q = ga.joint_table(*ga.joint_terms(U, m, lam))   # = −½ q(c)
    return Q if nu is None else _t(-2.0 * Q, len(U) * U.shape[1], nu)


def em_marginals(U, m, lam, nu, T=1.0, iters=5, repel=False):
    n = len(U); v = lam / (1 + (n - 1) * lam); L = singleton_ll(U, m, lam, nu) / T; q = np.exp(ga.log_softmax(L))
    for _ in range(iters):
        s = U - q @ m; S = s.sum(0); Pm = (S[None] - s) * v
        R = U[:, None, :] - Pm[:, None, :] - m[None]; L = _t((R ** 2 / (1 + v)).sum(-1), U.shape[1], nu) / T
        if repel:
            lo = np.log(np.clip(1 - q, 1e-6, None)); L = L + (lo.sum(0)[None] - lo)
        q = np.exp(ga.log_softmax(L))
    return ga.log_softmax(L)


def scores(X_pool, lab, prm, nu=NU, U=None):
    c = prm["cfg"]; U = transform(X_pool, prm) if U is None else U; lab = np.asarray(lab); out = np.empty((len(U), prm["m"].shape[0]))
    sizes = np.bincount(lab); s1 = sizes[lab] == 1
    if s1.any(): out[s1] = ga.log_softmax(singleton_ll(U[s1], prm["m"], prm["lam"], nu) / prm["T1"])
    for g in np.where(sizes >= 2)[0]:
        ii = np.where(lab == g)[0]; Ug = U[ii]; n = len(ii)
        if n <= c["n_exact"]:
            out[ii] = ga.exact_marginals(exact_table(Ug, prm["m"], prm["lam"], nu), prm["Tg"], c["inj"])
        else:
            out[ii] = em_marginals(Ug, prm["m"], prm["lam"], nu, prm["Tg"], c["iters"], c["repel"])
    return out


def selftest():
    """nu=None · beta=None · nl=False이면 gauss.py와 같은 점수여야 함(코드 일치)."""
    rs = np.random.RandomState(0); N, D = 600, 40
    y = rs.randint(0, 18, N); pr = rs.randint(0, 60, N); X = rs.randn(N, D) + 0.3 * np.eye(18, D)[y] + 0.2 * rs.randn(60, D)[pr]
    cfg = dict(red='wpca', d=16, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)
    a = dict(ga.fit(X, y, pr, cfg), T1=3.0, Tg=3.0); b = dict(fit(X, y, pr, cfg, nl=False, beta=None), T1=3.0, Tg=3.0)
    lab = np.repeat(np.arange(100), 3)[:300] if False else np.r_[np.repeat(np.arange(90), 3), np.arange(90, 92), np.repeat(92, 7)][:279]
    Xt = X[:len(lab)]
    sa = ga.scores(Xt, lab, a); sb = scores(Xt, lab, b, nu=None)
    v = dict(fit(X, y, pr, cfg), T1=3.0, Tg=3.0); sv = scores(Xt, lab, v)
    return float(np.abs(sa - sb).max()), bool(np.isfinite(sv).all()), v["info"]


if __name__ == '__main__':
    print('gauss_v2 selftest (max|Δ| vs gauss.py, v2 finite, v2 info):', selftest())
