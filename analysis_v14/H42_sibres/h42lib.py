"""실험 14-H42 공통 (design.md 2~4장). h42_p0.py, sim_h42.py, check_cell.py가 import합니다. CPU만.

- 형제 잔차 모델(2장): pngy_residual.py(공개 셀 9 원문)의 features·family_columns·refine을 그대로 씁니다.
  ResModel = 공개 Residual.fit 본문과 같은 LR(회사마다 정답이 그 회사인 행, StandardScaler → LR(C 0.03, 500, balanced, 166))을
  미리 계산한 특징 행렬로 적합합니다(R5b에서 공개 클래스 그대로와 비교). q = 회사 안 예측 확률(회사 밖 열 1), 열 이름으로 LABELS 순서.
  M_f = fold ≠ f 행, M_{f,g} = fold ∉ {f, g} 행, M_full = 2,699행 전체.
  q_oof[i] = M_{fold(i)}의 q. 안쪽 q_in[f]: fold g ≠ f 행은 M_{f,g}, fold f 행은 M_f.
- 단계(3.1·3.2): RES(s, F⊂) = 공개 refine(z, q, 켠 회사 열, strength=s) (s = 0 또는 F⊂ 없음이면 z 그대로).
  SO(k, F⊂) 부드러운 판: adjusted_F = z′_F + k·clip(δ_F − mean(δ_F), −3, 3) (켠 회사마다), win = argmax z′, other = argmax adjusted,
  keep ⇔ family(win) = family(other) (공개 l.split('-')[0]) 그리고 z′ 18라벨 1·2순위 차 < 0.8 그리고 other ≠ win.
  keep 행은 회사 F(other) 열을 adjusted로 바꾸고 그 회사 logsumexp를 z′ 값으로 되돌림. δ = log q (판정 후보), SOV4는 log_softmax(v4 lora_oof).
- 후보 211개(3.3): ZERO → A군 s (0.05, 0.10, 0.20, 0.30, 0.50) × 부분집합 15 → B군 s (0, 0.10, 0.30) × k (0.30, 0.55, 1.0) × 부분집합 15.
  부분집합: 크기 1 → 4, 같은 크기 안에서 (gpt, gemini, claude, glm) 사전식.
- nested 선택(3.4): 바깥 fold f마다 q_in[f]로 단계 → (게이트 위치) Sinkhorn(2,699행) → argmax, 안쪽 4 fold BA_in.
  Δ_in > 1e-12 중 최대, 동률(차 ≤ 1e-12)이면 순서 앞, 없으면 ZERO. 위치: gate(G), end(Sinkhorn(G) 뒤), gate_D(GC4).
- 쌍 켜기·끄기(3.5, SELP): 단계 전 argmax a, 단계 뒤 argmax b(둘 다 Sinkhorn 전)가 다르고 {a, b} ∉ E면 그 행을 단계 전으로 되돌림.
- 군(4장): BASE, SEL, RA, RB, SELP, END, PUB_a, PUB_b, SOV4, BASE_D, SEL_D (arm_lps, SK 경로·G2 경로가 함께 씀).
h24lib(load_all·path_lp)는 import만 하고 고치지 않습니다.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H24 = ROOT / "analysis_v14/H24_group_push"
for _p in (H24, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from h24lib import (CLUSTER_DISTANCE, K, LABELS, SINKHORN, SINKHORN_MIN_ROWS, _lsm, bas, fast_clusters,  # noqa: E402,F401
                    load_all, path_lp, sinkhorn_balance)
import pngy_residual as PR  # noqa: E402

OUT = ROOT / "out/v14/H42"
NB_R1 = ROOT / "out/v14/H39/pull/lightningv08__0-730-qwen3-8-27b-pb115-54-feature-glm-vote/0-730-qwen3-8-27b-pb115-54-feature-glm-vote.ipynb"
PULL = ROOT / "out/v14/H39/pull"
V4_NPZ = ROOT / "analysis_v4/oof_v4.npz"

LAB = np.asarray(LABELS)
COMPS = ("gpt", "gemini", "claude", "glm")
FAM = {c: np.array([i for i, l in enumerate(LABELS) if l.startswith(c + "-")]) for c in COMPS}
FAMNAME = np.asarray([l.split("-")[0] for l in LABELS])          # 공개 셀 33 family
COMP_OF = np.full(K, -1)
for _ci, _c in enumerate(COMPS):
    COMP_OF[FAM[_c]] = _ci
# 1.2 상수 (R5a에서 노트북 코드와 비교)
LR_KW = dict(C=0.03, max_iter=500, class_weight="balanced", random_state=166)
GATE_W, PUB_S = 0.65, 0.10
SO_K, SO_CLIP, SO_THR = 0.55, 3.0, 0.8
SO_PUB_COMPS = ("claude", "gpt", "gemini")
TARGET_PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("gpt-5.6-luna", "gpt-5.6-sol"),
                ("gemini-3.6-flash", "gemini-3.7-flash"), ("gpt-5.6-sol", "gpt-5.6-terra")]   # 5.4
L2I = {l: i for i, l in enumerate(LABELS)}
# 형제 쌍 27개 (gpt 10, gemini 6, claude 10, glm 1)
PAIRS = [(int(a), int(b)) for c in COMPS for a, b in itertools.combinations(FAM[c], 2)]
assert len(PAIRS) == 27
PAIR_IX = {p: i for i, p in enumerate(PAIRS)}


def pair_name(p):
    return f"{LABELS[p[0]]}·{LABELS[p[1]]}"


def SK(z):
    return sinkhorn_balance(z, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])


# ---------------------------------------------------------------- 2장 잔차 모델
def text_features(texts):
    return PR.features([("" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)) for t in texts])


class ResModel:
    """공개 Residual.fit 본문을 미리 계산한 특징 행렬로 (회사 열 = PR.family_columns(LABELS), 정답이 그 회사인 행만)."""

    def __init__(self, X, ylab, rows=None):
        self.rows = np.arange(len(ylab)) if rows is None else np.asarray(rows)
        X, ylab = X[self.rows], np.asarray(ylab)[self.rows]
        self.models = []
        for columns in PR.family_columns(LABELS):
            if len(columns) < 2:
                continue
            selected = np.isin(ylab, LAB[columns])
            model = make_pipeline(StandardScaler(), LogisticRegression(**LR_KW))
            model.fit(X[selected], ylab[selected])
            self.models.append((columns, model))

    def q(self, X):
        """회사 안 확률 (n, 18), 회사 밖 열 1 (공개 predict_log_probability의 evidence와 같은 식, 열 이름으로)."""
        ev = np.ones((len(X), K), dtype=float)
        if len(X) == 0:
            return ev
        for columns, model in self.models:
            p = model.predict_proba(X)
            for j, label in enumerate(model.classes_):
                ev[:, LABELS.index(label)] = p[:, j]
        return ev


class Models:
    """M_f, M_{f,g}, M_full과 q_oof, q_in[f], q_full. only_f를 주면 그 f의 M_f·M_{f,g}만(R4용)."""

    def __init__(self, X, y, fold, only_f=None, full=True):
        self.X, self.fold = X, np.asarray(fold)
        ylab = LAB[np.asarray(y)]
        fs = range(5) if only_f is None else [only_f]
        self.Mf = {f: ResModel(X, ylab, np.where(self.fold != f)[0]) for f in fs}
        self.Mfg = {(f, g): ResModel(X, ylab, np.where((self.fold != f) & (self.fold != g))[0]) for f in fs for g in range(5) if g != f}
        self.Mfull = ResModel(X, ylab) if full else None
        self.rows_f = {f: np.where(self.fold == f)[0] for f in range(5)}
        if only_f is None:
            self.q_oof = np.ones((len(X), K))
            for f in range(5):
                r = self.rows_f[f]
                self.q_oof[r] = self.Mf[f].q(X[r])
        self.q_in = {}
        for f in fs:
            q = np.ones((len(X), K))
            for g in range(5):
                r = self.rows_f[g]
                q[r] = (self.Mf[f] if g == f else self.Mfg[(f, g)]).q(X[r])
            self.q_in[f] = q
        self.q_full = self.Mfull.q(X) if full else None


# ---------------------------------------------------------------- 3.1·3.2 단계
def res(z, q, s, comps):
    """RES: 공개 refine을 켠 회사 열만으로. s = 0 또는 켠 회사 없음이면 z 그대로."""
    if s == 0 or not comps or len(z) == 0:
        return z.copy()
    return PR.refine(z, q, [FAM[c] for c in comps], strength=s)


def res_gate(z, s, comps):
    """refine 안의 g (회사마다 (n,)), 5.2 건드리는 행용."""
    from scipy.special import softmax
    out = {}
    for c in comps:
        p = softmax(z[:, FAM[c]], axis=1)
        top = np.partition(p, -2, axis=1)[:, -2:]
        out[c] = np.clip((GATE_W - (top[:, 1] - top[:, 0])) / GATE_W, 0, 1) * s
    return out


def so(z1, delta, k, comps, thr=SO_THR, info=None):
    """SO 부드러운 판 (회사 질량 보존). info가 있으면 keep 행 수."""
    if k == 0 or not comps or len(z1) == 0:
        if info is not None:
            info["keep"] = 0
        return z1.copy()
    adj = z1.copy()
    for c in comps:
        cols = FAM[c]
        w = delta[:, cols]
        adj[:, cols] += k * np.clip(w - w.mean(axis=1, keepdims=True), -SO_CLIP, SO_CLIP)
    win, oth = z1.argmax(1), adj.argmax(1)
    top = np.sort(z1, axis=1)
    keep = (FAMNAME[win] == FAMNAME[oth]) & ((top[:, -1] - top[:, -2]) < thr) & (oth != win)
    out = z1.copy()
    for c in comps:
        cols = FAM[c]
        m = np.where(keep & np.isin(oth, cols))[0]
        if len(m):
            a, b = adj[np.ix_(m, cols)], z1[np.ix_(m, cols)]
            out[np.ix_(m, cols)] = a - logsumexp(a, axis=1, keepdims=True) + logsumexp(b, axis=1, keepdims=True)
    if info is not None:
        info["keep"] = int(keep.sum())
    return out


# ---------------------------------------------------------------- 3.3 후보
SUBSETS = [tuple(c) for r in range(1, 5) for c in itertools.combinations(COMPS, r)]
assert len(SUBSETS) == 15
A_S = (0.05, 0.10, 0.20, 0.30, 0.50)
B_S, B_K = (0.0, 0.10, 0.30), (0.30, 0.55, 1.0)
ZERO = ("ZERO", 0.0, 0.0, ())
CANDS = [ZERO] + [("A", s, 0.0, F) for s in A_S for F in SUBSETS] + [("B", s, k, F) for s in B_S for k in B_K for F in SUBSETS]
assert len(CANDS) == 211
GROUPS = {"SEL": list(range(211)), "RA": [0] + list(range(1, 76)), "RB": [0] + list(range(76, 211))}
I_PUB_A = CANDS.index(("A", 0.10, 0.0, COMPS))
I_PUB_B4 = CANDS.index(("B", 0.10, 0.55, COMPS))
ABBR = dict(gpt="gpt", gemini="gem", claude="cla", glm="glm")


def cname(c):
    c = tuple(c)
    if c[0] == "ZERO":
        return "ZERO"
    F = "+".join(ABBR[x] for x in c[3])
    if c[0] == "A":
        return f"A s{c[1]:g} [{F}]"
    return f"B s{c[1]:g} k{c[2]:g} [{F}]"


def spec_of(c):
    """후보 → 단계 설정 dict(s, rc(RES 회사), k, sc(SO 회사), d(δ 출처))."""
    c = tuple(c)
    if c[0] == "ZERO":
        return dict(s=0.0, rc=(), k=0.0, sc=(), d="logq")
    if c[0] == "A":
        return dict(s=c[1], rc=c[3], k=0.0, sc=(), d="logq")
    return dict(s=c[1], rc=c[3], k=c[2], sc=c[3], d="logq")


SPEC_ZERO = spec_of(ZERO)
SPEC_PUB_A = dict(s=PUB_S, rc=COMPS, k=0.0, sc=(), d="logq")
SPEC_PUB_B = dict(s=PUB_S, rc=COMPS, k=SO_K, sc=SO_PUB_COMPS, d="logq")
SPEC_SOV4 = dict(s=0.0, rc=(), k=SO_K, sc=SO_PUB_COMPS, d="v4")


def stage(sp, z, q, v4=None, info=None):
    """설정 sp(dict) 또는 후보 튜플을 z에 적용. q: 행별 회사 안 확률, v4: 행별 v4 lora_oof (d = v4일 때)."""
    if not isinstance(sp, dict):
        sp = spec_of(sp)
    z1 = res(z, q, sp["s"], sp["rc"])
    if sp["k"] == 0 or not sp["sc"]:
        if info is not None:
            info["keep"] = 0
        return z1
    delta = np.log(q) if sp["d"] == "logq" else log_softmax(np.asarray(v4, dtype=float), axis=1)
    return so(z1, delta, sp["k"], sp["sc"], info=info)


def stage_rows(cands_by_fold, z, q, rowfold, v4=None):
    """행마다 c_{rowfold[i]} (단계는 행별 독립이라 fold별로 나눠 적용)."""
    out = z.copy()
    rowfold = np.asarray(rowfold)
    for f in np.unique(rowfold):
        m = rowfold == f
        out[m] = stage(cands_by_fold[f], z[m], q[m], None if v4 is None else v4[m])
    return out


def pair_of(a, b):
    """같은 회사(4개)면 (작은, 큰) 열 번호, 아니면 None."""
    if a == b or COMP_OF[a] < 0 or COMP_OF[a] != COMP_OF[b]:
        return None
    return (int(min(a, b)), int(max(a, b)))


def revert_pairs(z, zs, E_rows):
    """3.5: 단계 전 argmax a, 뒤 b가 다르고 {a, b} ∉ E(행별 집합)면 행을 단계 전 z로."""
    a, b = z.argmax(1), zs.argmax(1)
    out = zs.copy()
    for i in np.where(a != b)[0]:
        p = pair_of(a[i], b[i])
        if p is None or p not in E_rows[i]:
            out[i] = z[i]
    return out


# ---------------------------------------------------------------- 3.4 nested 선택
def pick(ba, group):
    """Δ = BA(c) − BA(ZERO) > 1e-12 중 최대, 동률(차 ≤ 1e-12)이면 순서 앞, 없으면 ZERO(0번)."""
    d = ba - ba[0]
    best = 0
    for i in GROUPS[group]:
        if d[i] > 1e-12 and (best == 0 or d[i] > d[best] + 1e-12):
            best = i
    return best


class Selector:
    """pos: gate(입력 Z에 단계 → Sinkhorn) 또는 end(Sinkhorn(Z)에 단계). M: Models."""

    def __init__(self, Z, y, fold, M, pos):
        self.Z, self.y, self.fold, self.M, self.pos = Z, np.asarray(y), np.asarray(fold), M, pos
        self.ZS = SK(Z) if pos == "end" else None

    def lp(self, c, q):
        if self.pos == "gate":
            return SK(stage(c, self.Z, q))
        return stage(c, self.ZS, q)

    def ba_in(self, f, yv=None, cands=None):
        yv = self.y if yv is None else yv
        inn = self.fold != f
        cs = range(len(CANDS)) if cands is None else cands
        return np.array([bas(yv[inn], self.lp(CANDS[i], self.M.q_in[f]).argmax(1)[inn]) for i in cs])

    def select(self, groups=("SEL", "RA", "RB")):
        tabs = {f: self.ba_in(f) for f in range(5)}
        picks = {g: [pick(tabs[f], g) for f in range(5)] for g in groups}
        ba_full = np.array([bas(self.y, self.lp(c, self.M.q_oof).argmax(1)) for c in CANDS])
        return picks, tabs, pick(ba_full, "SEL"), ba_full

    def final_lp(self, cands_by_fold):
        if self.pos == "gate":
            return SK(stage_rows(cands_by_fold, self.Z, self.M.q_oof, self.fold))
        return stage_rows(cands_by_fold, self.ZS, self.M.q_oof, self.fold)


def selp_inner(Z, y, fold, M, c_f, f, log=None):
    """3.5 안쪽 탐욕 제거 (게이트 위치, 입력 Z = G). 반환: 끈 쌍 목록(순서대로), 단계 (BA_in(E) 기록)."""
    if tuple(c_f)[0] == "ZERO":
        return [], []
    q = M.q_in[f]
    zs = stage(c_f, Z, q)
    a, b = Z.argmax(1), zs.argmax(1)
    inn = fold != f
    pr = [pair_of(a[i], b[i]) if a[i] != b[i] else None for i in range(len(Z))]

    def ba(E):
        out = revert_pairs(Z, zs, [E] * len(Z))
        return bas(y[inn], SK(out).argmax(1)[inn])

    E = set(PAIRS)
    cur = ba(E)
    off, hist = [], [(None, cur)]
    while True:
        cand = [p for p in PAIRS if p in E and any(pr[i] == p for i in np.where(inn & (a != b))[0])]
        if not cand:
            break
        vals = [(ba(E - {p}), p) for p in cand]
        bv, bp = vals[0]
        for v, p in vals[1:]:
            if v > bv + 1e-12:
                bv, bp = v, p
        if bv > cur + 1e-12:
            E = E - {bp}
            off.append(bp)
            cur = bv
            hist.append((bp, cur))
            if log:
                log(f"    SELP f{f}: 끔 {pair_name(bp)} → BA_in {cur:.6f}")
        else:
            break
    return off, hist


# ---------------------------------------------------------------- 4장 군 (SK 경로·G2 경로 공통)
ARMS = ["BASE", "SEL", "RA", "RB", "SELP", "END", "PUB_a", "PUB_b", "SOV4", "BASE_D", "SEL_D"]
REF = {a: ("BASE_D" if a == "SEL_D" else "BASE") for a in ARMS}
GATE_ARMS = ("SEL", "RA", "RB")
END_FIXED = {"PUB_a": SPEC_PUB_A, "PUB_b": SPEC_PUB_B, "SOV4": SPEC_SOV4}


def arm_lps(Gs, GC4s, qs, v4s, fs, cl, PICKS, selftest=False, info=None):
    """한 표본의 군별 최종 lp. Gs·GC4s·qs·v4s·fs = src 지문의 G·GC4·q_oof·v4·fold. cl = 묶음(SK 경로는 np.arange(n)).
    PICKS = {SEL·RA·RB·END·SEL_D: [후보 × 5], SELP_E: [끈 쌍 집합 × 5]}. selftest면 PUB_a·PUB_b·SOV4도 ZERO (R2).
    info가 있으면 {군: (단계 입력, 단계 출력)} (R6 질량 보존 점검용)."""
    out = {}
    base = path_lp(Gs, cl)
    out["BASE"] = base
    for a in GATE_ARMS:
        zs = stage_rows(PICKS[a], Gs, qs, fs)
        out[a] = path_lp(zs, cl)
        if info is not None:
            info[a] = (Gs, zs)
    zs = stage_rows(PICKS["SEL"], Gs, qs, fs)
    Ef = [set(PAIRS) - set(PICKS["SELP_E"][f]) for f in range(5)]
    E_rows = [Ef[f] for f in fs]
    zp = revert_pairs(Gs, zs, E_rows)
    out["SELP"] = path_lp(zp, cl)
    if info is not None:
        info["SELP"] = (Gs, zp)
    ze = stage_rows(PICKS["END"], base, qs, fs)
    out["END"] = ze
    if info is not None:
        info["END"] = (base, ze)
    for a, sp in END_FIXED.items():
        z = stage(SPEC_ZERO if selftest else sp, base, qs, v4s)
        out[a] = z
        if info is not None:
            info[a] = (base, z)
    out["BASE_D"] = path_lp(GC4s, cl)
    zd = stage_rows(PICKS["SEL_D"], GC4s, qs, fs)
    out["SEL_D"] = path_lp(zd, cl)
    if info is not None:
        info["SEL_D"] = (GC4s, zd)
    return out


def mass_dev(zin, zout):
    """R6: 회사별 logsumexp 차이 최대, qwen·kimi 열 차이 최대."""
    dm = max(float(np.abs(logsumexp(zout[:, FAM[c]], axis=1) - logsumexp(zin[:, FAM[c]], axis=1)).max()) if len(zin) else 0.0
             for c in COMPS)
    oth = np.where(COMP_OF < 0)[0]
    do = float(np.abs(zout[:, oth] - zin[:, oth]).max()) if len(zin) else 0.0
    return dm, do


def load_picks(sel_json, selftest=False):
    """{SEL·RA·RB·END·SEL_D: [후보 튜플 × 5], SELP_E: [끈 쌍 집합 × 5]}, c_full 튜플. selftest면 모두 ZERO·끈 쌍 없음 (R2)."""
    import json
    if selftest:
        P = {g: [ZERO] * 5 for g in ("SEL", "RA", "RB", "END", "SEL_D")}
        P["SELP_E"] = [set() for _ in range(5)]
        return P, ZERO
    js = json.loads(Path(sel_json).read_text(encoding="utf-8"))
    P = {g: [tuple(CANDS[i]) for i in js["picks"][g]] for g in ("SEL", "RA", "RB", "END", "SEL_D")}
    P["SELP_E"] = [set(tuple(p) for p in js["selp_off"][str(f)]) for f in range(5)]
    return P, tuple(CANDS[js["c_full"]])


def load_v4(y, fold):
    z = np.load(V4_NPZ, allow_pickle=True)
    assert (z["y"] == y).all() and (z["fold"] == fold).all() and list(z["labels"]) == LABELS
    return np.asarray(z["lora_oof"], dtype=float)
