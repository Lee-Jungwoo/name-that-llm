"""실험 14-H34 공통 (design.md 3·4장). h34_p0.py, sim_h34.py, check34_cell.py가 import합니다. CPU만.

- 할당(3.1): L = h24lib.path_lp(G, cl) (G2 중심화 → 지문 200개 이상이면 Sinkhorn). BASE = argmax L.
  추정 묶음 c(merge 뒤)의 크기 n_c ≥ k_big인 묶음만 할당, cap_c = ⌈n_c / 18⌉.
    SOFT (k_big, τ): argmax capped_sinkhorn(L_c / τ, cap_c, 50)
    HARD k_big    : hungarian_capped(L_c, cap_c)
  (capped_sinkhorn·hungarian_capped = analysis_v11/H1_assign/assign_cell.py 함수 그대로, common.py를 거쳐 import)
  fold별 매개변수: 서로 다른 매개변수마다 표본 전체에 할당을 한 번씩 계산하고 지문 i는 자기 fold 매개변수의 예측을 가져갑니다.
- 후보(3.2): 후보 = (판, k_big, τ). ZERO = ("Z", 0, 0.0).
    SOFT 10개: ZERO, τ 2 → 1 → 0.5, 같은 τ에서 k_big 18 → 15 → 12.  HARD 4개: ZERO, 18, 15, 12.  SOFT_ALL 4개: ZERO, (2, τ 2 → 1 → 0.5).
- 학습 표본(3.4): 시나리오 11개, seed 0~9 (m18은 1개), default_rng([crc32("tr34_" + 이름), seed + 1000·draw]).
- 선택(3.3): Δ_s(c) = BA_s(c) − BA_s(ZERO) (시나리오 s 표본들의 fold ≠ f 지문을 이어 붙인 BA). 가능 = min_s Δ_s ≥ −0.002 (ZERO는 늘 가능),
  그중 mean_s Δ_s 최대(동률이면 순서 앞). SEL_nc는 SOFT 후보에서 제약 없이 mean 최대.
h24lib·h29lib·common·assign_cell은 import만 하고 고치지 않습니다.
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "analysis_v14/H24_group_push", ROOT / "analysis_v14/H29_small_push"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from h24lib import (CLUSTER_DISTANCE, K, LABELS, SINKHORN, Sampler, _lsm, bas, fast_clusters,  # noqa: E402,F401
                    load_all, neighbor_sum, path_lp, sinkhorn_balance)
from h29lib import correct, eval_rng, sizes  # noqa: E402,F401
from h29lib import load_picks as h29_load_picks  # noqa: E402
from common import capped_sinkhorn, hungarian_capped, variant_pred  # noqa: E402,F401  (analysis_v11/H1_assign/common.py)

OUT = ROOT / "out/v14/H34"
H29_OUT = ROOT / "out/v14/H29"
SOFT_ITERS = 50
FEAS = -0.002                                                         # 3.3 가능 문턱
ZERO = ("Z", 0, 0.0)
TAUS = (2.0, 1.0, 0.5)
KBIGS = (18, 15, 12)
SOFT_CANDS = [ZERO] + [("S", k, t) for t in TAUS for k in KBIGS]     # 10개
HARD_CANDS = [ZERO] + [("H", k, 0.0) for k in KBIGS]                 # 4개
SOFTALL_CANDS = [ZERO] + [("S", 2, t) for t in TAUS]                 # 4개
assert len(SOFT_CANDS) == 10 and len(HARD_CANDS) == 4 and len(SOFTALL_CANDS) == 4
GROUP_CANDS = {"SEL": SOFT_CANDS, "HARD": HARD_CANDS, "SOFT_ALL": SOFTALL_CANDS, "SEL_nc": SOFT_CANDS}
GROUP_CONSTR = {"SEL": True, "HARD": True, "SOFT_ALL": True, "SEL_nc": False}
GROUPS = ("SEL", "HARD", "SOFT_ALL", "SEL_nc")
ALL_CANDS = list(dict.fromkeys(SOFT_CANDS + HARD_CANDS + SOFTALL_CANDS))
V1_CAND = ("H", 2, 0.0)
TRAIN_SCEN = ("m18", "m12", "m9", "m6", "m3", "m2", "mvar", "merge_m9_f0.1", "merge_m6_f0.3", "merge_m9_f0.3", "merge_m12_f0.3")
TRAIN_SEEDS = 10
EVAL_R = 40


def cname(c):
    if c[0] == "Z":
        return "ZERO"
    if c[0] == "S":
        return f"S k{c[1]} τ{c[2]:g}"
    return f"H k{c[1]}"


def c_json(c):
    return [c[0], int(c[1]), float(c[2])]


def c_from_json(v):
    return (str(v[0]), int(v[1]), float(v[2]))


# ---------------------------------------------------------------- 3.1 할당
def cluster_groups(cl):
    """반환: [(행 번호 배열, n_c)] (np.unique 순서), 지문별 n_c."""
    cl = np.asarray(cl)
    u, inv, cnt = np.unique(cl, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(cnt)]
    groups = [(order[bounds[j]:bounds[j + 1]], int(cnt[j])) for j in range(len(u))]
    return groups, cnt[inv]


def capped_sinkhorn_batch(lp3, cap, n_iter):
    """capped_sinkhorn과 같은 연산을 크기가 같은 묶음 B개에 한꺼번에 (lp3: (B, n, 18)). 축만 하나 늘린 것이라
    결과가 비트 단위로 같습니다(h34_p0.py R5b가 m18·merge_m12_f0.3에서 확인)."""
    logp = lp3 - logsumexp(lp3, axis=2, keepdims=True)
    for _ in range(n_iter):
        logp = logp - logsumexp(logp, axis=2, keepdims=True)
        logp = logp - np.maximum(logsumexp(logp, axis=1, keepdims=True) - np.log(cap), 0.0)
    return logp - logsumexp(logp, axis=2, keepdims=True)


def assign_one(L, groups, cand, batch=True):
    """후보 하나를 모든 지문에 적용한 예측. 할당하지 않는 묶음은 argmax L. batch=False면 묶음마다 capped_sinkhorn 원함수."""
    pred = L.argmax(1)
    if cand[0] == "Z":
        return pred
    mode, kb, tau = cand
    big = [(idx, n) for idx, n in groups if n >= kb]
    if mode == "H":
        for idx, n in big:
            pred[idx] = hungarian_capped(L[idx], -(-n // K))
        return pred
    if not batch:
        for idx, n in big:
            pred[idx] = capped_sinkhorn(L[idx] / tau, -(-n // K), SOFT_ITERS).argmax(1)
        return pred
    bysz = {}
    for idx, n in big:
        bysz.setdefault(n, []).append(idx)
    for n, ids in bysz.items():
        Q = capped_sinkhorn_batch(np.stack([L[i] / tau for i in ids]), -(-n // K), SOFT_ITERS)
        for i, q in zip(ids, Q):
            pred[i] = q.argmax(1)
    return pred


class Assigner:
    """한 표본(L, cl)에 대한 후보별 예측 캐시. zero=True면 모든 후보를 ZERO로 둡니다(selftest R2)."""

    def __init__(self, L, cl, zero=False):
        self.L, self.zero = L, zero
        self.groups, self.n = cluster_groups(cl)
        self.cache = {}

    def pred(self, cand):
        c = ZERO if self.zero else cand
        if c not in self.cache:
            self.cache[c] = assign_one(self.L, self.groups, c)
        return self.cache[c]

    def pred_fold(self, fold_rows, cands5):
        """지문 i에는 cands5[fold_rows[i]]로 계산한 예측."""
        out = np.empty(len(fold_rows), dtype=np.int64)
        for f in range(5):
            m = fold_rows == f
            if m.any():
                out[m] = self.pred(cands5[f])[m]
        return out

    def on_mask(self, fold_rows, cands5):
        """켜진 지문: n_c ≥ k_big_{fold(i)} (ZERO는 꺼짐)."""
        kb = np.array([np.inf if (c[0] == "Z" or self.zero) else c[1] for c in cands5])[fold_rows]
        return self.n >= kb


# ---------------------------------------------------------------- 3.4 학습 표본
def make_train(sm, name, rng):
    """h24lib.Sampler.make_train과 같은 만드는 법, merge_m{m}_f{f} 일반화 (merge_m9_f0.1은 같은 난수 순서)."""
    if name == "m18":
        return np.arange(sm.N), None
    if name == "mvar":
        return sm.sub_m(rng, lambda r: int(r.integers(2, 19))), None
    if name.startswith("merge_m"):
        m, f = name[len("merge_m"):].split("_f")
        rows = sm.sub_m(rng, int(m))
        return rows, Sampler.with_merge(rows, sm.PROMPT, rng, float(f))
    return sm.sub_m(rng, int(name[1:])), None


def train_samples(sm, draw):
    out = []
    for si, name in enumerate(TRAIN_SCEN):
        for seed in range(1 if name == "m18" else TRAIN_SEEDS):
            rng = np.random.default_rng([zlib.crc32(("tr34_" + name).encode()), seed + 1000 * draw])
            rows, merge = make_train(sm, name, rng)
            cl = sm.apply_merge(sm.clusters(rows), rows, merge)
            out.append(dict(scen=si, name=name, seed=seed, rows=rows, cl=cl))
    return out


def eval_plain_sample(sm, name, rng):
    """P0(6장) 평가 표본: sim_h29.py/sim_h34.py의 m*, mvar, merge_m*_f* 시나리오와 같은 만드는 법·난수 순서.
    반환: rows, merge."""
    if name.startswith("merge_m"):
        m, f = name[len("merge_m"):].split("_f")
        rows = np.arange(sm.N) if m == "18" else sm.sub_m(rng, int(m))
        return rows, Sampler.with_merge(rows, sm.PROMPT, rng, float(f))
    if name == "m18":
        return np.arange(sm.N), None
    if name == "mvar":
        return sm.sub_m(rng, lambda r: int(r.integers(2, 19))), None
    return sm.sub_m(rng, int(name[1:])), None


# ---------------------------------------------------------------- 3.3 nested 선택
class Selector34:
    def __init__(self, G, y, fold, sm, draw, selftest=False):
        self.y, self.fold, self.draw = y, fold, draw
        self.samples = train_samples(sm, draw)
        for s in self.samples:
            s["fold"] = fold[s["rows"]]
            s["A"] = Assigner(path_lp(G[s["rows"]], s["cl"]), s["cl"], zero=selftest)
        self.scen_idx = [[t for t, s in enumerate(self.samples) if s["scen"] == si] for si in range(len(TRAIN_SCEN))]
        self._ba = {}

    def precompute(self):
        for s in self.samples:
            for c in ALL_CANDS:
                s["A"].pred(c)

    def ba_s(self, c, f, yv=None):
        """시나리오별 BA (11개). f = None이면 모든 지문."""
        key = (c, f)
        if yv is None and key in self._ba:
            return self._ba[key]
        yy = self.y if yv is None else yv
        bs = []
        for idx in self.scen_idx:
            ys, ps = [], []
            for t in idx:
                s = self.samples[t]
                m = np.ones(len(s["rows"]), bool) if f is None else s["fold"] != f
                ys.append(yy[s["rows"]][m])
                ps.append(s["A"].pred(c)[m])
            bs.append(bas(np.concatenate(ys), np.concatenate(ps)))
        bs = np.array(bs)
        if yv is None:
            self._ba[key] = bs
        return bs

    def pick(self, g, f, yv=None):
        """반환: 고른 후보, 표 [(후보, Δ_s (11,), mean, min, 가능)]."""
        b0 = self.ba_s(ZERO, f, yv)
        tab, best = [], None
        for c in GROUP_CANDS[g]:
            d = self.ba_s(c, f, yv) - b0
            mean, mn = float(d.mean()), float(d.min())
            ok = c == ZERO or (not GROUP_CONSTR[g]) or mn >= FEAS
            tab.append((c, d, mean, mn, ok))
            if ok and (best is None or mean > best[1]):
                best = (c, mean)
        return best[0], tab

    def select(self, groups=GROUPS):
        picks, tabs, full = {}, {}, {}
        for g in groups:
            picks[g] = []
            for f in range(5):
                c, tab = self.pick(g, f)
                picks[g].append(c)
                tabs[(g, f)] = tab
            full[g], tabs[(g, None)] = self.pick(g, None)
        return picks, full, tabs


def save_sel(path, draw, picks, full, tabs, selftest):
    js = dict(draw=draw, selftest=selftest, scen=list(TRAIN_SCEN), feas=FEAS,
              picks={g: [c_json(c) for c in v] for g, v in picks.items()}, full={g: c_json(c) for g, c in full.items()},
              table={f"{g}|{'full' if f is None else f}": [dict(cand=c_json(c), d=[float(x) for x in d], mean=m, min=mn, ok=bool(ok))
                                                           for c, d, m, mn, ok in tab] for (g, f), tab in tabs.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")


def load_h29_sel():
    """H29 SEL fold별 (k, a) (out/v14/H29/sel_d0.json picks.SEL, design 2장)."""
    return h29_load_picks(False, base=H29_OUT)["SEL"]


def load_picks(selftest=False, base=None):
    """군 이름 -> 5개 후보. selftest면 할당 군 모두 ZERO (R2)."""
    base = OUT if base is None else base
    arms = ["SEL", "HARD", "SOFT_ALL", "SEL_nc", "SEL_d1", "SEL_d2"]
    if selftest:
        return {a: [ZERO] * 5 for a in arms}
    d0 = json.loads((base / "sel_d0.json").read_text(encoding="utf-8"))
    P = {g: [c_from_json(v) for v in d0["picks"][g]] for g in GROUPS}
    for d in (1, 2):
        dd = json.loads((base / f"sel_d{d}.json").read_text(encoding="utf-8"))
        P[f"SEL_d{d}"] = [c_from_json(v) for v in dd["picks"]["SEL"]]
    return P


def load_full(base=None):
    base = OUT if base is None else base
    d0 = json.loads((base / "sel_d0.json").read_text(encoding="utf-8"))
    return c_from_json(d0["full"]["SEL"])


# ---------------------------------------------------------------- 4장 군
ARMS_ALL = ["BASE", "SEL", "HARD", "SOFT_ALL", "V1", "SEL_nc", "SEL_d1", "SEL_d2", "SEL_or", "BASE_or", "H29", "H29+SEL"]
PICK_OF = {"SEL": "SEL", "HARD": "HARD", "SOFT_ALL": "SOFT_ALL", "SEL_nc": "SEL_nc", "SEL_d1": "SEL_d1", "SEL_d2": "SEL_d2",
           "SEL_or": "SEL", "H29+SEL": "SEL"}
REF_OF = {"SEL": "BASE", "HARD": "BASE", "SOFT_ALL": "BASE", "SEL_nc": "BASE", "SEL_d1": "BASE", "SEL_d2": "BASE",
          "SEL_or": "BASE_or", "H29+SEL": "H29"}    # 모든 후보 ZERO이면 같아야 하는 짝 (R2)


def arm_preds(arms, Gs, fs, cl, cl_or, PICKS, H29KA, selftest=False):
    """한 표본의 군별 예측. Gs = 표본 행의 v11 G(src 지문), fs = src 지문의 fold, cl = 추정 묶음(merge 뒤), cl_or = 참 prompt_id,
    H29KA = H29 SEL fold별 (k, a). 반환: preds {군: 예측}, info {군: dict(on=켜진 지문 mask, n=지문별 n_c)} (할당 군만)."""
    preds, info = {}, {}
    A = Assigner(path_lp(Gs, cl), cl, zero=selftest)
    A_or = A29 = None
    for a in arms:
        if a == "BASE":
            preds[a] = A.pred(ZERO)
        elif a == "V1":
            preds[a] = A.pred(V1_CAND) if not selftest else assign_one(A.L, A.groups, V1_CAND)
        elif a in ("BASE_or", "SEL_or"):
            if A_or is None:
                A_or = Assigner(path_lp(Gs, cl_or), cl_or, zero=selftest)
            preds[a] = A_or.pred(ZERO) if a == "BASE_or" else A_or.pred_fold(fs, PICKS["SEL"])
            if a == "SEL_or":
                info[a] = dict(on=A_or.on_mask(fs, PICKS["SEL"]), n=A_or.n)
        elif a in ("H29", "H29+SEL"):
            if A29 is None:
                A29 = Assigner(path_lp(correct(Gs, cl, fs, H29KA), cl), cl, zero=selftest)
            preds[a] = A29.pred(ZERO) if a == "H29" else A29.pred_fold(fs, PICKS["SEL"])
            if a == "H29+SEL":
                info[a] = dict(on=A29.on_mask(fs, PICKS["SEL"]), n=A29.n)
        else:
            P5 = PICKS[PICK_OF[a]]
            preds[a] = A.pred_fold(fs, P5)
            info[a] = dict(on=A.on_mask(fs, P5), n=A.n)
    return preds, info
