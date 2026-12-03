"""실험 14-H29 공통 (design.md 3·4장). h29_p0.py, sim_h29.py가 import합니다. CPU만.

- 보정(3.1): p_j = softmax(G_j), S_i = Σ_{j∈cl(i), j≠i} p_j (h24lib.neighbor_sum), n_i = i의 추정 묶음 크기(i 포함).
  Ĝ_i = G_i − a·S_i (n_i ≤ k일 때), 아니면 G_i. 지문 i에는 (k, a)_{fold(src_i)}. 한 번만(S는 보정 전 G로).
- 후보(3.2): ZERO + (k, a), k ∈ {3, 6, 9}, a ∈ {0.5, …, 3.0}, 순서 = a 작은 것 먼저, 같은 a에서 k 작은 것 먼저 (19개).
  ZERO는 (k, a) = (0, 0.0)으로 둡니다(n_i ≥ 1이라 아무 지문도 바뀌지 않음). k = ∞(ALLK)는 np.inf.
- 학습 표본(3.4): 시나리오 8개, seed 0~9 (m18은 1개), default_rng([crc32("tr29_" + 이름), seed + 1000·draw]).
- nested 선택(3.3): 후보마다 학습 표본 전체에 같은 (k, a)를 적용한 test 경로 예측(Ĝ → G2 → Sinkhorn → argmax),
  J_f(c) = 학습 시나리오 8개 BA(그 시나리오 표본들의 fold ≠ f 지문을 이어 붙인 BA)의 단순 평균, 최대(동률이면 순서 앞).
- 군(4장): SEL(19개), K3·K6·K9(ZERO + 그 k의 a 6개), ALLK(ZERO + (∞, a) 6개), S24k(ZERO + (k, a_f), k ∈ {3, 6, 9}, a_f = H24 A_S[f, 0, 0]).
h24lib(load_all·neighbor_sum·path_lp·apply·Sampler)는 import만 하고 고치지 않습니다.
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H24 = ROOT / "analysis_v14/H24_group_push"
if str(H24) not in sys.path:
    sys.path.insert(0, str(H24))
from h24lib import (CLUSTER_DISTANCE, K, LABELS, SINKHORN, Sampler, _lsm, apply, bas, fast_clusters,  # noqa: E402,F401
                    load_all, neighbor_sum, path_lp, sinkhorn_balance)

OUT = ROOT / "out/v14/H29"
KS = (3, 6, 9)
AS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
ZERO = (0, 0.0)
CANDS = [ZERO] + [(k, a) for a in AS for k in KS]                       # 3.2, 19개
assert len(CANDS) == 19
TRAIN_SCEN = ("m18", "m12", "m9", "m6", "m3", "m2", "mvar", "merge_m9_f0.1")   # 3.4
TRAIN_SEEDS = 10
EVAL_R = 40
S24_FITS = ROOT / "out/v14/H24/fits_d0.npz"
GROUPS = ("SEL", "K3", "K6", "K9", "ALLK", "S24k")


def cname(c):
    k, a = c
    if a == 0.0 and k == 0:
        return "ZERO"
    return f"k{'∞' if np.isinf(k) else int(k)} a{a:g}"


def load_a24():
    """S24k의 fold별 a = H24 fits_d0.npz A_S[f, 0, 0] (A_S = a·I인지 확인)."""
    A = np.load(S24_FITS)["A_S"]
    a = A[:, 0, 0].astype(float)
    for f in range(5):
        assert np.abs(A[f] - a[f] * np.eye(K)).max() == 0.0, f
    return a


def group_cands(g, f, a24):
    """군 g의 fold f 후보 (순서 = 동률 우선순위)."""
    if g == "SEL":
        return list(CANDS)
    if g in ("K3", "K6", "K9"):
        kk = int(g[1:])
        return [ZERO] + [(kk, a) for a in AS]
    if g == "ALLK":
        return [ZERO] + [(np.inf, a) for a in AS]
    if g == "S24k":
        return [ZERO] + [(kk, float(a24[f])) for kk in KS]
    raise KeyError(g)


# ---------------------------------------------------------------- 3.1 보정
def sizes(cl):
    """n_i = i가 속한 묶음의 크기 (i 포함)."""
    _, inv, cnt = np.unique(np.asarray(cl), return_inverse=True, return_counts=True)
    return cnt[inv]


def correct(G_rows, cl, fold_rows, ka_by_fold, S=None, n=None, zero_a=False):
    """Ĝ_i = G_i − a_f·S_i (n_i ≤ k_f), f = fold_rows[i]. ka_by_fold: 5개 (k, a). zero_a면 모든 a를 0으로(selftest R2)."""
    if S is None:
        S = neighbor_sum(G_rows, cl)
    if n is None:
        n = sizes(cl)
    kk = np.array([float(ka_by_fold[f][0]) for f in range(5)])[fold_rows]
    aa = np.array([0.0 if zero_a else float(ka_by_fold[f][1]) for f in range(5)])[fold_rows]
    w = np.where(n <= kk, aa, 0.0)
    return G_rows - w[:, None] * S


# ---------------------------------------------------------------- 3.4 표본
def train_samples(sm, draw):
    out = []
    for si, name in enumerate(TRAIN_SCEN):
        for seed in range(1 if name == "m18" else TRAIN_SEEDS):
            rng = np.random.default_rng([zlib.crc32(("tr29_" + name).encode()), seed + 1000 * draw])
            rows, merge = sm.make_train(name, rng)
            cl = sm.apply_merge(sm.clusters(rows), rows, merge)
            out.append(dict(scen=si, name=name, seed=seed, rows=rows, cl=cl))
    return out


def eval_rng(name, seed, old=False):
    """평가 표본 난수: 새(3.4) default_rng([crc32("h29_" + 이름), seed]), 옛(5.2·R3) default_rng([crc32(이름), seed])."""
    return np.random.default_rng([zlib.crc32((name if old else "h29_" + name).encode()), seed])


# ---------------------------------------------------------------- 3.3 nested 선택
class Selector29:
    """한 draw의 학습 표본에서 후보별 test 경로 예측을 캐시하고, fold별 J로 고릅니다."""

    def __init__(self, G, y, fold, sm, draw, a24, selftest=False):
        self.G, self.y, self.fold, self.draw, self.a24, self.self = G, y, fold, draw, a24, selftest
        self.samples = train_samples(sm, draw)
        for s in self.samples:
            Gs = G[s["rows"]]
            s["S"] = neighbor_sum(Gs, s["cl"])
            s["n"] = sizes(s["cl"])
            s["fold"] = fold[s["rows"]]
            s["pred"] = {}
        self.scen_idx = [[t for t, s in enumerate(self.samples) if s["scen"] == si] for si in range(len(TRAIN_SCEN))]

    def all_cands(self):
        cs = []
        for g in GROUPS:
            for f in range(5):
                for c in group_cands(g, f, self.a24):
                    if c not in cs:
                        cs.append(c)
        return cs

    def pred(self, t, c):
        s = self.samples[t]
        if c not in s["pred"]:
            Gs = self.G[s["rows"]]
            Gh = correct(Gs, s["cl"], s["fold"], [c] * 5, S=s["S"], n=s["n"], zero_a=self.self)
            s["pred"][c] = path_lp(Gh, s["cl"]).argmax(1)
        return s["pred"][c]

    def precompute(self):
        for c in self.all_cands():
            for t in range(len(self.samples)):
                self.pred(t, c)

    def J(self, c, f, yv=None):
        """f = None이면 모든 지문(full). 반환: J, 시나리오별 BA 8개."""
        yv = self.y if yv is None else yv
        bs = []
        for idx in self.scen_idx:
            ys, ps = [], []
            for t in idx:
                s = self.samples[t]
                m = np.ones(len(s["rows"]), bool) if f is None else s["fold"] != f
                ys.append(yv[s["rows"]][m])
                ps.append(self.pred(t, c)[m])
            bs.append(bas(np.concatenate(ys), np.concatenate(ps)))
        return float(np.mean(bs)), bs

    def pick(self, g, f, yv=None):
        """군 g, fold f(None = full). full의 S24k는 정의하지 않습니다. 반환: 고른 후보, [(후보, J, 시나리오 BA)]."""
        tab = []
        best = None
        for c in group_cands(g, 0 if f is None else f, self.a24):
            j, bs = self.J(c, f, yv)
            tab.append((c, j, bs))
            if best is None or j > best[1]:
                best = (c, j)
        return best[0], tab

    def select(self, groups=GROUPS):
        """반환: {군: [(k, a) × 5]}, {"full": (k, a)_full (SEL)}, J 표."""
        picks, tabs = {}, {}
        for g in groups:
            picks[g] = []
            for f in range(5):
                c, tab = self.pick(g, f)
                picks[g].append(c)
                tabs[(g, f)] = tab
        full, tabs[("SEL", None)] = self.pick("SEL", None)
        return picks, full, tabs


def ka_json(c):
    return [None if np.isinf(c[0]) else float(c[0]), float(c[1])]


def ka_from_json(v):
    return (np.inf if v[0] is None else (int(v[0]) if float(v[0]).is_integer() else v[0]), float(v[1]))


def save_sel(path, draw, picks, full, tabs, a24, selftest):
    js = dict(draw=draw, selftest=selftest, cands=[ka_json(c) for c in CANDS], a24=[float(x) for x in a24],
              picks={g: [ka_json(c) for c in v] for g, v in picks.items()}, full_SEL=ka_json(full),
              J={f"{g}|{'full' if f is None else f}": [[ka_json(c), j, bs] for c, j, bs in tab] for (g, f), tab in tabs.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")


def load_picks(selftest=False, base=OUT):
    """군 이름 -> 5개 (k, a). selftest면 모두 ZERO (R2)."""
    arms = ["SEL", "K3", "K6", "K9", "ALLK", "S24k", "SEL_d1", "SEL_d2"]
    if selftest:
        return {a: [ZERO] * 5 for a in arms}
    P = {}
    d0 = json.loads((base / "sel_d0.json").read_text(encoding="utf-8"))
    for g in GROUPS:
        P[g] = [ka_from_json(v) for v in d0["picks"][g]]
    for d in (1, 2):
        dd = json.loads((base / f"sel_d{d}.json").read_text(encoding="utf-8"))
        P[f"SEL_d{d}"] = [ka_from_json(v) for v in dd["picks"]["SEL"]]
    return P


# ---------------------------------------------------------------- 4장 군 (h29_p0.py, sim_h29.py가 함께 씀)
ARMS_ALL = ["BASE", "SEL", "K3", "K6", "K9", "ALLK", "S24k", "SEL_d1", "SEL_d2", "SEL_or", "BASE_or"]
PICK_OF = {"SEL": "SEL", "K3": "K3", "K6": "K6", "K9": "K9", "ALLK": "ALLK", "S24k": "S24k", "SEL_d1": "SEL_d1",
           "SEL_d2": "SEL_d2", "SEL_or": "SEL"}
REF_OF = {"SEL": "BASE", "K3": "BASE", "K6": "BASE", "K9": "BASE", "ALLK": "BASE", "S24k": "BASE", "SEL_d1": "BASE",
          "SEL_d2": "BASE", "SEL_or": "BASE_or"}    # (k, a) = ZERO이면 같아야 하는 짝 (R2)


def arm_preds(arms, Gs, fs, cl, cl_or, PICKS):
    """한 표본의 군별 예측. Gs = 표본 행의 v11 G(src 지문), fs = src 지문의 fold, cl = 추정 묶음(merge 뒤),
    cl_or = 참 prompt_id. 반환: preds {군: argmax}, dev {군: max|Ĝ − G|} (selftest R2용)."""
    preds, dev = {}, {}
    S, n = neighbor_sum(Gs, cl), sizes(cl)
    S_or, n_or = None, None
    for a in arms:
        if a == "BASE":
            preds[a] = path_lp(Gs, cl).argmax(1)
            continue
        if a == "BASE_or":
            preds[a] = path_lp(Gs, cl_or).argmax(1)
            continue
        if a == "SEL_or":
            if S_or is None:
                S_or, n_or = neighbor_sum(Gs, cl_or), sizes(cl_or)
            Gh = correct(Gs, cl_or, fs, PICKS[PICK_OF[a]], S=S_or, n=n_or)
            cc = cl_or
        else:
            Gh = correct(Gs, cl, fs, PICKS[PICK_OF[a]], S=S, n=n)
            cc = cl
        dev[a] = float(np.abs(Gh - Gs).max())
        preds[a] = path_lp(Gh, cc).argmax(1)
    return preds, dev
