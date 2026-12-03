"""실험 14-H24 공통 (design.md 3장). h24_fit.py, h24_p0.py, sim_h24.py가 import합니다. CPU만.

- 입력(load_all): v11 게이트 뒤 점수 G(h1lib Blend, DeBERTa H4, common._lsm; sim_h1se.py와 같은 식),
  D4P G′(h19lib nested_lists(…, pairs=C4_LIST)·redistribute_nested, β 0.5, 같은 _lsm G로 고르기), y, fold, prompt_id, text.
- 보정(3.1): p_j = softmax(G_j), S_i = Σ_{j∈cl(i), j≠i} p_j, Ĝ_i = G_i − S_i·A.
- 학습(3.3): z_i = H_i − U_i·A, H_i = G_i − γ_i·Ḡ_c, U_i = S_i − γ_i·S̄_c, γ_i = G2(n_c) (2 ≤ n_c ≤ 18) 또는 0.
  가중 CE + λ‖Δ‖²_F, A = a·I + Δ(판 S·B·F), 해석적 기울기, L-BFGS-B(시작점 0, gtol 1e-9, maxiter 5000).
- nested 선택(3.5): 후보 16개(ZERO, S, B × λ 7, F × λ 7), 안쪽 NLL 최소(동률이면 앞 = 파라미터 적은 쪽).
참고 코드(h1lib, common, gamma_cell, h19lib)는 import·exec만 하고 고치지 않습니다.
"""
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "analysis_v12/H1_blend_w", ROOT / "analysis_v11/H1_assign", ROOT / "analysis_v14/H19_pair_wide"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from common import (CLUSTER_DISTANCE, K, SINKHORN, SINKHORN_MIN_ROWS, _lsm, bas, fast_clusters,  # noqa: E402
                    load_oof, sinkhorn_balance)
from h1lib import DEB_PATHS, LABELS, W_BASE, Blend, load_base, load_deb  # noqa: E402

_ns = dict(np=np)
exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
GAMMA_FNS, center_by_cluster_gamma = _ns["GAMMA_FNS"], _ns["center_by_cluster_gamma"]
G2 = GAMMA_FNS["G2"]

OUT = ROOT / "out/v14/H24"
LAMS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)                      # 3.2 λ 격자
CANDS = [("ZERO", None), ("S", None)] + [("B", l) for l in LAMS] + [("F", l) for l in LAMS]   # 후보 16개 (파라미터 적은 순)
TRAIN_SCEN = ("m18", "m12", "m9", "m6", "m3", "m2", "mvar", "merge_m9_f0.1")             # 3.4
TRAIN_SEEDS = 5
COMPANIES = ("gpt", "gemini", "claude", "glm", "기타")
COMP_OF = np.array([0 if l.startswith("gpt") else 1 if l.startswith("gemini") else 2 if l.startswith("claude")
                    else 3 if l.startswith("glm") else 4 for l in LABELS])
OPT = dict(gtol=1e-9, maxiter=5000)


def cname(c):
    return c[0] if c[1] is None else f"{c[0]} λ {c[1]:g}"


# ---------------------------------------------------------------- 입력
def load_all(log=print):
    """반환 dict: G(v11 _lsm 게이트 뒤), GC4(D4P G′), BL(v11 블렌드), y, fold, PROMPT, TEXT, D, bh, G_v10, train, c4_lists."""
    from h19lib import C4_LIST, Selector, nested_lists, redistribute_nested
    G_v10, y, train = load_oof()
    D = load_base()
    assert (D["y"] == y).all() and (D["ids"] == train.id.values).all()
    bh = Blend(D["ng"], D["lora"], load_deb(DEB_PATHS["H4"], D), y, D["folds"], lsm_fn=_lsm)
    BL = bh.blend(W_BASE)
    G = bh.gate(BL)
    fold = D["fold"]
    v4f = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4f["y"] == y).all() and (v4f["fold"] == fold).all()
    v4 = v4f["lora_oof"]
    sel = Selector(G, sinkhorn_balance(G, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"]).argmax(1), v4, y)
    c4_lists = nested_lists(sel, fold, pairs=C4_LIST)
    GC4 = redistribute_nested(G, v4, fold, c4_lists, 0.5)
    return dict(G=G, GC4=GC4, BL=BL, y=y, fold=fold, PROMPT=train.prompt_id.values, TEXT=train.text.values, D=D, bh=bh,
                G_v10=G_v10, train=train, c4_lists=c4_lists)


# ---------------------------------------------------------------- 3.1 이웃 합 S, 3.3 H·U
def softmax(G):
    z = G - G.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def neighbor_sum(G, cl):
    """S_i = Σ_{j ∈ cl(i), j ≠ i} softmax(G_j). 묶음 크기 1이면 0, 크기 제한 없음."""
    P = softmax(G)
    _, inv = np.unique(np.asarray(cl), return_inverse=True)
    tot = np.zeros((inv.max() + 1, G.shape[1]))
    np.add.at(tot, inv, P)
    return tot[inv] - P


def gamma_rows(cl):
    """γ_i = G2(n_c) if 2 ≤ n_c ≤ 18 else 0 (center_by_cluster_gamma와 같은 범위)."""
    _, inv, cnt = np.unique(np.asarray(cl), return_inverse=True, return_counts=True)
    g = np.array([G2(n) if 2 <= n <= 18 else 0.0 for n in cnt])
    return g[inv], inv


def feats(G, cl, gamma=True):
    """학습 입력 H, U (n × 18). gamma=False면 H = G, U = S (H24n)."""
    S = neighbor_sum(G, cl)
    if not gamma:
        return G.copy(), S
    g, inv = gamma_rows(cl)
    n = np.bincount(inv).astype(float)[:, None]
    gs = np.zeros((inv.max() + 1, G.shape[1]))
    ss = np.zeros_like(gs)
    np.add.at(gs, inv, G)
    np.add.at(ss, inv, S)
    return G - g[:, None] * (gs / n)[inv], S - g[:, None] * (ss / n)[inv]


def apply(G_rows, cl, fold_rows, A_by_fold):
    """Ĝ = G − S·A_{fold(행)}. A_by_fold: (5, 18, 18). 지문 i에는 A_{fold_rows[i]}."""
    S = neighbor_sum(G_rows, cl)
    out = G_rows.copy()
    for k in range(len(A_by_fold)):
        m = fold_rows == k
        if m.any():
            out[m] = G_rows[m] - S[m] @ A_by_fold[k]
    return out


def path_lp(Gh, cl, g2=True):
    """Ĝ → (G2 중심화) → 지문 200개 이상이면 Sinkhorn. 반환: 최종 lp."""
    lp = center_by_cluster_gamma(Gh, cl, G2) if g2 else Gh
    if len(Gh) >= SINKHORN_MIN_ROWS:
        lp = sinkhorn_balance(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
    return lp


# ---------------------------------------------------------------- 3.2 판 매개화
class Plate:
    """vec(A) = M θ (행 우선, A[l, k]), θ[0] = a(벌점 없음). 벌점 = λ Σ cnt_p θ_p² (= ‖Δ‖²_F, 원소마다 계수 1인 칸 분할)."""

    def __init__(self, name):
        self.name = name
        cols = [np.eye(K).ravel()]
        if name == "B":
            for c in range(5):
                m = np.zeros((K, K))
                for k in range(K):
                    if COMP_OF[k] == c:
                        m[k, k] = 1.0
                cols.append(m.ravel())
            for c1 in range(5):
                for c2 in range(5):
                    m = np.zeros((K, K))
                    for l in range(K):
                        for k in range(K):
                            if l != k and COMP_OF[l] == c1 and COMP_OF[k] == c2:
                                m[l, k] = 1.0
                    cols.append(m.ravel())
        elif name == "F":
            cols += list(np.eye(K * K))
        else:
            assert name == "S", name
        self.M = np.stack(cols, 1)                     # (324, p)
        self.p = self.M.shape[1]
        self.cnt = np.r_[0.0, self.M[:, 1:].sum(0)]    # 벌점 계수 (a는 0)
        assert (self.M[:, 1:].sum(1) <= 1).all()        # Δ 칸이 겹치지 않음

    def A(self, th):
        return (self.M @ th).reshape(K, K)


PLATES = {n: Plate(n) for n in ("S", "B", "F")}


# ---------------------------------------------------------------- 3.3 학습
class Trainer:
    """학습 표본을 이어 붙인 것. H, U (n × 18), y, scen(시나리오 번호), samp(표본 번호), fold(src 지문의 fold)."""

    def __init__(self, H, U, y, scen, samp, fold):
        self.H, self.U, self.y = H, U, np.asarray(y)
        self.scen, self.samp, self.fold = np.asarray(scen), np.asarray(samp), np.asarray(fold)
        self.samp_scen = np.zeros(self.samp.max() + 1, int)
        self.samp_scen[self.samp] = self.scen

    def weights(self, mask):
        """3.3 w: 시나리오 8개 동일 가중, 시나리오 안에서 표본 동일, 표본 안에서 (mask 안) 지문 동일. 합 1."""
        cnt = np.bincount(self.samp[mask], minlength=len(self.samp_scen)).astype(float)
        has = cnt > 0
        n_samp_in_scen = np.bincount(self.samp_scen[has], minlength=self.scen.max() + 1).astype(float)
        n_scen = int((n_samp_in_scen > 0).sum())
        w_samp = np.zeros(len(cnt))
        w_samp[has] = 1.0 / (n_scen * n_samp_in_scen[self.samp_scen[has]] * cnt[has])
        w = np.where(mask, w_samp[self.samp], 0.0)
        return w

    def subset(self, mask):
        w = self.weights(mask)
        idx = np.where(mask)[0]
        return self.H[idx], self.U[idx], self.y[idx], w[idx]

    @staticmethod
    def nll(A, H, U, y, w):
        Z = H - U @ A
        return float(w @ (logsumexp(Z, 1) - Z[np.arange(len(y)), y]))

    @staticmethod
    def fg(th, plate, lam, H, U, y, w):
        A = plate.A(th)
        Z = H - U @ A
        lse = logsumexp(Z, 1)
        ar = np.arange(len(y))
        f = float(w @ (lse - Z[ar, y])) + lam * float(plate.cnt @ (th * th))
        dZ = np.exp(Z - lse[:, None])
        dZ[ar, y] -= 1.0
        dZ *= w[:, None]
        dA = -(U.T @ dZ)
        g = plate.M.T @ dA.ravel() + 2.0 * lam * plate.cnt * th
        return f, g

    def fit(self, cand, mask):
        """후보 cand = (판, λ)를 mask 지문(손실을 거는 지문)으로 학습. 반환: A, 정보 dict."""
        if cand[0] == "ZERO":
            return np.zeros((K, K)), dict(ok=True, nit=0, msg="ZERO", gnorm=0.0, a=0.0)
        plate = PLATES[cand[0]]
        lam = 0.0 if cand[1] is None else cand[1]
        H, U, y, w = self.subset(mask)
        r = minimize(self.fg, np.zeros(plate.p), args=(plate, lam, H, U, y, w), jac=True, method="L-BFGS-B", options=OPT)
        _, g = self.fg(r.x, plate, lam, H, U, y, w)
        return plate.A(r.x), dict(ok=bool(r.success), nit=int(r.nit), msg=str(r.message), gnorm=float(np.abs(g).max()),
                                  a=float(r.x[0]), f=float(r.fun))

    def eval_nll(self, A, mask):
        H, U, y, w = self.subset(mask)
        return self.nll(A, H, U, y, w)


# ---------------------------------------------------------------- 3.5 nested 선택
class Nested:
    """한 학습 설정(입력 점수·γ 유무·draw)에 대한 nested 선택. 학습 결과는 (후보, 뺀 fold 집합)으로 캐시."""

    def __init__(self, tr, log=print, tag=""):
        self.tr, self.log, self.tag = tr, log, tag
        self.cache, self.info = {}, {}

    def fitx(self, cand, excl):
        key = (cand, frozenset(excl))
        if key not in self.cache:
            A, inf = self.tr.fit(cand, ~np.isin(self.tr.fold, list(excl)))
            self.cache[key], self.info[key] = A, inf
        return self.cache[key]

    def inner_table(self, ks_out):
        """안쪽 NLL: ks_out(바깥으로 뺀 fold, 없으면 []) 밖의 fold j마다 fold ∉ ks_out ∪ {j}로 학습해 fold j NLL. 반환 (16,) 평균과 (16, 4|5)."""
        js = [j for j in range(5) if j not in ks_out]
        tab = np.zeros((len(CANDS), len(js)))
        for ci, c in enumerate(CANDS):
            for jj, j in enumerate(js):
                A = self.fitx(c, set(ks_out) | {j})
                tab[ci, jj] = self.tr.eval_nll(A, self.tr.fold == j)
        return tab.mean(1), tab

    @staticmethod
    def pick(mean, allowed):
        """allowed 후보 번호 중 안쪽 NLL 최소 (동률이면 앞 = 파라미터 적은 쪽)."""
        best = None
        for i in allowed:
            if best is None or mean[i] < mean[best]:
                best = i
        return best

    GROUPS = {"SEL": list(range(len(CANDS))), "S": [1], "B": [i for i, c in enumerate(CANDS) if c[0] == "B"],
              "F": [i for i, c in enumerate(CANDS) if c[0] == "F"]}

    def outer(self, groups=("SEL", "S", "B", "F")):
        """반환: {군: (A (5, 18, 18), [고른 후보 번호 × 5])}, 안쪽 NLL 표 [fold별 (16,)]."""
        res = {g: (np.zeros((5, K, K)), []) for g in groups}
        tabs = []
        for k in range(5):
            mean, _ = self.inner_table([k])
            tabs.append(mean)
            for g in groups:
                i = self.pick(mean, self.GROUPS[g])
                res[g][0][k] = self.fitx(CANDS[i], {k})
                res[g][1].append(i)
        return res, tabs

    def full(self, groups=("SEL",)):
        """커널용 A_full: 5 fold 안쪽 CV로 고르고 전체 행으로 학습."""
        mean, _ = self.inner_table([])
        out = {}
        for g in groups:
            i = self.pick(mean, self.GROUPS[g])
            out[g] = (self.fitx(CANDS[i], set()), i)
        return out, mean


# ---------------------------------------------------------------- 3.4 학습 표본 (sim_h1se.py sub_m·plain·with_merge와 같은 만드는 법)
class Sampler:
    def __init__(self, y, PROMPT, TEXT):
        self.y, self.PROMPT, self.TEXT = y, PROMPT, TEXT
        self.N = len(y)
        self.PROMPTS = np.unique(PROMPT)
        self.P_ROWS = {p: np.where(PROMPT == p)[0] for p in self.PROMPTS}
        self._cache = {}

    def sub_m(self, rng, m):
        keep = []
        for p in self.PROMPTS:
            mm = m(rng) if callable(m) else m
            r = self.P_ROWS[p]
            keep.append(rng.choice(r, min(mm, len(r)), replace=False))
        return np.sort(np.concatenate(keep))

    @staticmethod
    def with_merge(rows, PROMPT, rng, f):
        pr = np.unique(PROMPT[rows])
        n_pairs = int(f * len(pr) / 2 + 0.5)
        ch = rng.choice(pr, 2 * n_pairs, replace=False)
        return list(zip(ch[0::2], ch[1::2]))

    def make_train(self, name, rng):
        """반환: rows, merge (학습 시나리오 8개만)."""
        if name == "m18":
            return np.arange(self.N), None
        if name == "mvar":
            return self.sub_m(rng, lambda r: int(r.integers(2, 19))), None
        if name == "merge_m9_f0.1":
            rows = self.sub_m(rng, 9)
            return rows, self.with_merge(rows, self.PROMPT, rng, 0.1)
        return self.sub_m(rng, int(name[1:])), None

    def clusters(self, rows):
        key = (zlib.crc32(rows.astype(np.int64).tobytes()), len(rows))
        if key not in self._cache:
            self._cache[key] = fast_clusters(self.TEXT[rows].tolist(), CLUSTER_DISTANCE)
        return self._cache[key]

    def apply_merge(self, cl, rows, merge):
        import pandas as pd
        cl = cl.copy()
        if merge:
            pr = self.PROMPT[rows]
            for p1, p2 in merge:
                c1 = pd.Series(cl[pr == p1]).mode().iloc[0]
                cl[pr == p2] = c1
        return cl

    def train_samples(self, draw):
        """3.4: 시나리오 8개, seed 0~4 (m18은 1개), 난수 default_rng([crc32("tr_" + 이름), seed + 1000·draw])."""
        out = []
        for si, name in enumerate(TRAIN_SCEN):
            for seed in range(1 if name == "m18" else TRAIN_SEEDS):
                rng = np.random.default_rng([zlib.crc32(("tr_" + name).encode()), seed + 1000 * draw])
                rows, merge = self.make_train(name, rng)
                cl = self.apply_merge(self.clusters(rows), rows, merge)
                out.append(dict(scen=si, name=name, seed=seed, rows=rows, cl=cl))
        return out


def build_trainer(samples, Gx, y, fold, gamma=True, y_override=None):
    Hs, Us, ys, sc, sp, fd = [], [], [], [], [], []
    yy = y if y_override is None else y_override
    for t, s in enumerate(samples):
        H, U = feats(Gx[s["rows"]], s["cl"], gamma)
        Hs.append(H)
        Us.append(U)
        ys.append(yy[s["rows"]])
        sc.append(np.full(len(s["rows"]), s["scen"]))
        sp.append(np.full(len(s["rows"]), t))
        fd.append(fold[s["rows"]])
    return Trainer(np.vstack(Hs), np.vstack(Us), np.concatenate(ys), np.concatenate(sc), np.concatenate(sp), np.concatenate(fd))


# ---------------------------------------------------------------- 4장 군 (h24_p0.py, sim_h24.py가 함께 씀)
ARMS_ALL = ["BASE", "SEL", "S", "B", "F", "H24n", "SEL_d1", "SEL_d2", "SEL_or", "V1", "HUNG_or", "C4", "C4+SEL"]
FIT_ARMS = {"SEL": "SEL", "S": "S", "B": "B", "F": "F", "H24n": "H24n", "SEL_d1": "SEL_d1", "SEL_d2": "SEL_d2",
            "SEL_or": "SEL", "C4+SEL": "C4SEL"}     # 군 -> 보정 A 이름
REF_OF = {"SEL": "BASE", "S": "BASE", "B": "BASE", "F": "BASE", "SEL_d1": "BASE", "SEL_d2": "BASE", "C4+SEL": "C4"}  # A = 0이면 같아야 하는 짝


def load_fits(selftest=False):
    """{A 이름: (5, 18, 18)}. selftest면 모두 0 (R2)."""
    names = ["SEL", "S", "B", "F", "H24n", "C4SEL", "SEL_d1", "SEL_d2"]
    if selftest:
        return {n: np.zeros((5, K, K)) for n in names}, None
    z0 = np.load(OUT / "fits_d0.npz")
    F = {n: z0[f"A_{n}"] for n in ("SEL", "S", "B", "F", "H24n", "C4SEL")}
    for d in (1, 2):
        F[f"SEL_d{d}"] = np.load(OUT / f"fits_d{d}.npz")["A_SEL"]
    return F, z0


def arm_preds(arms, Gs, GC4s, fs, cl, cl_or, texts, FITS):
    """한 표본의 군별 예측. Gs·GC4s = 표본 행의 v11 G·D4P G′(src 지문), fs = src 지문의 fold, cl = 추정 묶음(merge 뒤),
    cl_or = 참 prompt_id. 반환: preds {군: argmax}, dev {군: max|Ĝ − 입력 점수|} (selftest R2용)."""
    from common import s1_hungarian, variant_pred
    preds, dev = {}, {}
    base = path_lp(Gs, cl)
    for a in arms:
        if a == "BASE":
            preds[a] = base.argmax(1)
            continue
        if a == "V1":
            preds[a] = variant_pred("V1", base, Gs, cl, texts)
            continue
        if a == "HUNG_or":
            preds[a] = s1_hungarian(Gs, cl_or)
            continue
        if a == "C4":
            preds[a] = path_lp(GC4s, cl).argmax(1)
            continue
        src = GC4s if a == "C4+SEL" else Gs
        cc = cl_or if a == "SEL_or" else cl
        Gh = apply(src, cc, fs, FITS[FIT_ARMS[a]])
        dev[a] = float(np.abs(Gh - src).max())
        preds[a] = path_lp(Gh, cc, g2=(a != "H24n")).argmax(1)
    return preds, dev
