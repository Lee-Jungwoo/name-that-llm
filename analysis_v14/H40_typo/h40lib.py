"""실험 14-H40 공통 (design.md 2·3장). h40_p0.py, sim_h40.py, check_cell.py가 import합니다. CPU만.

- 표지(2장): M_ALL 40개 = WA V31 37개 + curly(’‘“” 중 하나) + straight apostrophe ' + 붙인 em-dash(정규식 \\S—|—\\S).
  M_R1 = spaced ' — ', curly, em —.  M_G5 = ' — ', ’, ", “, –.  판정은 원문 그대로 부분 문자열(붙인 em-dash만 정규식), fillna('').
- 표(3.1): Table(X, y) = c(m, k)(표지 m이 있는 라벨 k 행 수), n(k), N. T_f = fold ≠ f 행, T_{f,g} = fold ∉ {f, g} 행, T_full = 전체.
  금지 칸: c = 0 그리고 r(m) > 0 그리고 r(m)·n(k) ≥ e_min, r(m) = Σ_k c(m, k) / N.
  (r(m) > 0: design 3.1 "e_min 0은 그 표지가 학습 fold에 한 번이라도 있으면 0인 칸 모두 금지"를 그대로 옮긴 조건. e_min 5에서는 E ≥ 5가 이미 r > 0.)
- 단계(3.2): 입력 lp(행마다 정규화 안 되어 있어도 됨) → lp′. 행마다 logsumexp 재정규화는 lp′ −= lse(lp′) − lse(lp)
  (행 상수만 바뀌므로 argmax·softmax·G2·Sinkhorn에 영향 없음. 바뀐 칸이 없으면 lp′ = lp 정확히).
  INV: F_i = ∪_{m ∈ M, x_im} {k: 금지(m, k)}; F_i가 18라벨 전부면 그대로; lp′[i, F_i] += log ε (ε = 0이면 −1e9).
  BAY_WA: 'Who am I?' infer.py V31 블록 그대로(dtype 포함), lp′ = lp + λ·게이트·증거. 표 = 학습 행, 표지 = 37개.
  BAY_L: p = (c + 1)/(n + 2), 증거 = Σ_m [x log p + (1 − x) log(1 − p)] (M_ALL 40개), 라벨 평균 빼기, lp′ = lp + λ·증거.
- 후보 22개(순서 = 동률 우선순위): ZERO → INV 12 (M_R1 → M_G5 → M_ALL, e_min 5 → 0, ε 0.01 → 0) → BAY_WA λ (0.5, 1, 2, 4) → BAY_L λ (0.01, 0.03, 0.1, 0.3, 1).
- 참고 군: INV_R1fix = R1 셀 33 규칙 그대로(라벨 집합 고정, 1순위 위반일 때만 걸린 규칙 모두, 모두 0이면 1순위를 위반시킨 규칙 하나), WA1 = BAY_WA λ 1.
- nested 선택(3.3): 바깥 fold f마다 안쪽 g ≠ f에 T_{f,g}로 후보를 적용한 SK 예측을 이어 붙인 BA_in, Δ_in = BA_in(c) − BA_in(ZERO) > 0 중 최대(동률이면 앞), 없으면 ZERO.
h24lib(load_all·path_lp), h1lib는 import만 하고 고치지 않습니다.
"""
import re
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.special import softmax as sp_softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H24 = ROOT / "analysis_v14/H24_group_push"
if str(H24) not in sys.path:
    sys.path.insert(0, str(H24))
from h24lib import (CLUSTER_DISTANCE, K, LABELS, SINKHORN, SINKHORN_MIN_ROWS, _lsm, bas, fast_clusters,  # noqa: E402,F401
                    load_all, path_lp, sinkhorn_balance)

OUT = ROOT / "out/v14/H40"
NB_R1 = ROOT / "out/v14/H39/pull/lightningv08__0-730-qwen3-8-27b-pb115-54-feature-glm-vote/0-730-qwen3-8-27b-pb115-54-feature-glm-vote.ipynb"
NB_WA = ROOT / "out/v14/H39/pull/romantamrazov__name-that-llm-who-am-i/name-that-llm-who-am-i.ipynb"

# ---------------------------------------------------------------- 2장 표지
MARKS_WA = [' — ', '—', '–', '’', '‘', '“', '”', '«', '»', '"', ';', ':', '(', ')', '[', ']', '**', '`', '…', '•', '\n', '\n\n',
            'e.g.', 'i.e.', 'However,', 'Overall,', 'In conclusion', 'Therefore,', 'Moreover,', '\t', ' - ', ' = ', '\n- ', '\n1.',
            '###', '```', '> ']                                   # WA V31 37개 (design 1.2)
assert len(MARKS_WA) == 37
CURLY = ('’', '‘', '“', '”')
EM_ATT_RE = re.compile(r"\S—|—\S")
MARK_NAMES = [repr(m) for m in MARKS_WA] + ["curly(’‘“”)", "'(straight)", "붙인 —(\\S—|—\\S)"]
NM = len(MARK_NAMES)                                              # 40
I_CURLY, I_APOS, I_EMATT = 37, 38, 39
I_SP, I_EM, I_EN, I_RSQ, I_LDQ, I_DQ = 0, 1, 2, 3, 5, 9          # ' — ', —, –, ’, “, "
M_SETS = {"M_R1": [I_SP, I_CURLY, I_EM], "M_G5": [I_SP, I_RSQ, I_DQ, I_LDQ, I_EN], "M_ALL": list(range(NM))}
M_CORE = sorted(set(M_SETS["M_R1"]) | set(M_SETS["M_G5"]))       # 4.4 r_core
PRECOUNT = [(' — ', 86), ('—', 1052), ('–', 11), ('’', 567), ('‘', 0), ('“', 93), ('”', 93), ('"', 109), ("'", 835), ('…', 0), ('•', 0)]  # 1.3
L2I = {l: i for i, l in enumerate(LABELS)}

# 1.2 R1 셀 33 규칙 (라벨 집합 고정)
R1_SPACED_OK = {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}
R1_RULES = [("spaced ' — '", I_SP, np.array([l not in R1_SPACED_OK for l in LABELS])),
            ("curly ’‘“”", I_CURLY, np.array([l.startswith('claude-') or l.startswith('glm-') for l in LABELS])),
            ("em —", I_EM, np.array([l.startswith('gemini-') for l in LABELS]))]
# 1.2 WA GUARDS (허용 집합)
G5_ALLOWED = [(' — ', set(R1_SPACED_OK)),
              ('’', {l for l in LABELS if not l.startswith(('claude', 'glm'))}),
              ('"', {'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview',
                     'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'kimi-k3'}),
              ('“', {'gemini-3.8-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max'}),
              ('–', {'claude-opus-5', 'gemini-3.1-pro-preview', 'glm-5.3-flash', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'kimi-k3'})]
# 1.2 V31 상수 (R5에서 노트북 코드와 비교)
V31_CONST = dict(kappa=24.0, rate_lo=0.01, rate_hi=0.99, fw_lo=0.25, fw_hi=2.0, ev_mult=1.5, ev_clip=0.30, conf=0.60, len_div=80.0,
                 len_lo=0.40, cov_div=4.0, cov_lo=0.45)
WC_RE = re.compile(r'\b\w+\b')


def marker_matrix(texts):
    """(n, 40) bool. 원문 그대로 부분 문자열, 붙인 em-dash만 정규식."""
    out = np.zeros((len(texts), NM), dtype=bool)
    for i, t in enumerate(texts):
        t = "" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)
        for j, m in enumerate(MARKS_WA):
            out[i, j] = m in t
        out[i, I_CURLY] = any(c in t for c in CURLY)
        out[i, I_APOS] = "'" in t
        out[i, I_EMATT] = EM_ATT_RE.search(t) is not None
    return out


def word_counts(texts):
    return np.array([len(WC_RE.findall(str(t))) for t in texts], dtype=np.float32)


# ---------------------------------------------------------------- 3.1 표
class Table:
    """c(m, k), n(k), N. key는 캐시용 이름."""

    def __init__(self, X, y, key):
        y = np.asarray(y)
        self.key = key
        oh = np.zeros((len(y), K), dtype=np.int64)
        oh[np.arange(len(y)), y] = 1
        self.c = X.astype(np.int64).T @ oh                  # (40, 18)
        self.n = oh.sum(0)                                   # (18,)
        self.N = int(len(y))
        self._forb = {}

    def forb(self, e_min):
        """(40, 18) bool 금지 칸."""
        if e_min not in self._forb:
            r = self.c.sum(1) / self.N
            E = r[:, None] * self.n[None, :]
            self._forb[e_min] = (self.c == 0) & (r[:, None] > 0) & (E >= e_min)
        return self._forb[e_min]

    def same(self, o):
        return self.N == o.N and np.array_equal(self.c, o.c) and np.array_equal(self.n, o.n)


def fold_tables(X, y, fold):
    """T_f (5), T_{f,g} (f ≠ g), T_full."""
    T = {f: Table(X[fold != f], y[fold != f], f"f{f}") for f in range(5)}
    TI = {(f, g): Table(X[(fold != f) & (fold != g)], y[(fold != f) & (fold != g)], f"f{f}g{g}") for f in range(5) for g in range(5) if g != f}
    return T, TI, Table(X, y, "full")


# ---------------------------------------------------------------- 단계용 행 정보 (한 텍스트 집합)
class Universe:
    """텍스트 집합 하나(행 번호 = 이 집합 안의 번호)의 표지·길이 게이트·표지 수 게이트. 표마다 증거를 캐시."""

    def __init__(self, texts, name="train"):
        self.name = name
        self.X = marker_matrix(texts)
        self.X37 = self.X[:, :37].astype(np.float32)          # V31 _Xte (float32)
        wc = word_counts(texts)
        c = V31_CONST
        self.len_gate = np.clip(np.sqrt(np.maximum(wc, 1.0) / c["len_div"]), c["len_lo"], 1.0)        # float32 (노트북과 같음)
        active = self.X37.sum(axis=1)
        self.cov_gate = np.clip(np.sqrt((active + 1.0) / c["cov_div"]), c["cov_lo"], 1.0)
        self._ev = {}

    def ev_wa(self, T):
        key = ("WA", T.key)
        if key not in self._ev:
            self._ev[key] = wa_evidence(T, self.X37)
        return self._ev[key]

    def ev_l(self, T):
        key = ("L", T.key)
        if key not in self._ev:
            p = (T.c + 1.0) / (T.n[None, :] + 2.0)          # (40, 18)
            Xf = self.X.astype(np.float64)
            ev = Xf @ np.log(p) + (1.0 - Xf) @ np.log1p(-p)
            self._ev[key] = ev - ev.mean(axis=1, keepdims=True)
        return self._ev[key]

    def F(self, T, M, e_min, rows):
        idx = M_SETS[M]
        fb = T.forb(e_min)[idx].astype(np.int64)
        return (self.X[rows][:, idx].astype(np.int64) @ fb) > 0


def wa_evidence(T, Xte):
    """infer.py V31 블록의 _evidence (표 T = 학습 행 표지 37개 수). dtype은 노트북 코드와 같게(_Xtr float32 합 → _global_rate float32)."""
    c = V31_CONST
    _freq = T.n.astype(np.float64)
    _hits = T.c[:37].T.astype(np.float32).astype(np.float64)              # = np.stack([_Xtr[y == k].sum(0)]).astype(float64)
    _xsum = T.c[:37].sum(1).astype(np.float32)                             # = _Xtr.sum(axis=0) (float32, 정수라 정확)
    _global_rate = (_xsum + 2.0) / (T.N + 4.0)
    _kappa = c["kappa"]
    _rate = (_hits + _kappa * _global_rate[None, :]) / (_freq[:, None] + _kappa)
    _rate = np.clip(_rate, c["rate_lo"], c["rate_hi"])
    _global_rate = np.clip(_global_rate, c["rate_lo"], c["rate_hi"])
    _log_rate = np.log(_rate)
    _log_not_rate = np.log1p(-_rate)
    _base_log_rate = np.log(_global_rate)
    _base_log_not_rate = np.log1p(-_global_rate)
    _signal = np.sqrt(np.mean((_rate - _global_rate[None, :]) ** 2, axis=0))
    _fw = _signal / max(float(np.median(_signal[_signal > 0])) if np.any(_signal > 0) else 1.0, 1e-6)
    _fw = np.clip(_fw, c["fw_lo"], c["fw_hi"])
    _evidence = (Xte * _fw[None, :]) @ _log_rate.T + ((1.0 - Xte) * _fw[None, :]) @ _log_not_rate.T
    _evidence -= (((Xte * _fw[None, :]) @ _base_log_rate) + (((1.0 - Xte) * _fw[None, :]) @ _base_log_not_rate))[:, None]
    _evidence -= _evidence.mean(axis=1, keepdims=True)
    _evidence = np.clip(c["ev_mult"] * _evidence / max(float(_fw.sum()), 1e-6), -c["ev_clip"], c["ev_clip"])
    return _evidence


def wa_gate(lp, len_gate, cov_gate):
    """V31 게이트: 확신 (0.60 − 1·2순위 차)/0.60 × 길이 × 표지 수."""
    c = V31_CONST
    _probs = sp_softmax(lp, axis=1)
    _sorted = np.sort(_probs, axis=1)
    _margin = _sorted[:, -1] - _sorted[:, -2]
    _confidence_gate = np.clip((c["conf"] - _margin) / c["conf"], 0.0, 1.0)
    return _confidence_gate * len_gate * cov_gate


# ---------------------------------------------------------------- 3.2 후보
ZERO = ("ZERO",)
INV_CANDS = [("INV", M, e, eps) for M in ("M_R1", "M_G5", "M_ALL") for e in (5, 0) for eps in (0.01, 0.0)]
WA_LAMS = (0.5, 1.0, 2.0, 4.0)
L_LAMS = (0.01, 0.03, 0.1, 0.3, 1.0)
CANDS = [ZERO] + INV_CANDS + [("BAY_WA", l) for l in WA_LAMS] + [("BAY_L", l) for l in L_LAMS]
assert len(CANDS) == 22
GROUPS = {"SEL": list(range(22)), "INV": [0] + list(range(1, 13)), "BAY": [0] + list(range(13, 22))}


def cname(c):
    c = tuple(c)
    if c[0] == "ZERO":
        return "ZERO"
    if c[0] == "INV":
        return f"INV {c[1]} e{c[2]:g} ε{c[3]:g}"
    return f"{c[0]} λ{c[1]:g}"


def cfam(c):
    return {"ZERO": "ZERO", "INV": "INV", "BAY_WA": "BAY", "BAY_L": "BAY"}[c[0]]


def renorm(lp_new, lp_old):
    return lp_new - (logsumexp(lp_new, axis=1) - logsumexp(lp_old, axis=1))[:, None]


def apply_one(c, lp, U, rows, T, info=None):
    """후보 c를 행 rows(U 안 번호)에 표 T 하나로 적용. lp: (len(rows), 18). info dict가 있으면 걸린 행·F·더한 값 기록."""
    c = tuple(c)
    if c[0] == "ZERO":
        if info is not None:
            info["F"] = np.zeros(lp.shape, bool)
            info["add"] = np.zeros(lp.shape)
        return lp.copy()
    if c[0] == "INV":
        _, M, e, eps = c
        F = U.F(T, M, e, rows)
        F[F.all(1)] = False
        add = np.where(F, -1e9 if eps == 0 else np.log(eps), 0.0)
        if info is not None:
            info["F"], info["add"] = F, add
        if not F.any():
            return lp.copy()
        out = lp + add
        return renorm(out, lp)
    if c[0] == "BAY_WA":
        ev = U.ev_wa(T)[rows]
        gate = wa_gate(lp, U.len_gate[rows], U.cov_gate[rows])
        add = c[1] * gate[:, None] * ev
    elif c[0] == "BAY_L":
        add = c[1] * U.ev_l(T)[rows]
    else:
        raise KeyError(c)
    if info is not None:
        info["F"] = np.zeros(lp.shape, bool)
        info["add"] = add
    return lp + add


def apply_rows(cands_by_t, lp, U, rows, tidx, tables, info=None):
    """행마다 다른 표/후보: tidx[i] = 행 i의 표 번호(→ tables[tidx], cands_by_t[tidx]). info가 있으면 행 순서대로 F·add를 모음."""
    rows, tidx = np.asarray(rows), np.asarray(tidx)
    out = lp.copy()
    if info is not None:
        info["F"] = np.zeros(lp.shape, bool)
        info["add"] = np.zeros(lp.shape)
    for t in np.unique(tidx):
        m = tidx == t
        inf = {} if info is not None else None
        out[m] = apply_one(cands_by_t[t], lp[m], U, rows[m], tables[t], inf)
        if info is not None:
            info["F"][m], info["add"][m] = inf["F"], inf["add"]
    return out


def apply_r1fix(lp, U, rows, eps=0.0, info=None):
    """INV_R1fix: R1 셀 33 규칙 그대로(라벨 집합 고정). 1순위가 위반일 때만 걸린 규칙 모두를 함께 적용(곱 ε, 0이면 −1e9),
    모두 금지가 되면 1순위를 위반시킨 첫 규칙(spaced → curly → em 순서, 노트북의 elif) 하나만. 행 상수 재정규화."""
    X = U.X[rows]
    pred = lp.argmax(1)
    F = np.zeros(lp.shape, bool)
    for i in range(len(lp)):
        trig = [(nm, forb) for nm, j, forb in R1_RULES if X[i, j]]
        viol = [(nm, forb) for nm, forb in trig if forb[pred[i]]]
        if not viol:
            continue
        f = np.zeros(K, bool)
        for _, forb in trig:
            f |= forb
        if f.all():
            f = viol[0][1].copy()
            if f.all():
                continue
        F[i] = f
    if info is not None:
        info["F"] = F
    if not F.any():
        return lp.copy()
    add = np.where(F, -1e9 if eps == 0 else np.log(eps), 0.0)
    if info is not None:
        info["add"] = add
    return renorm(lp + add, lp)


# ---------------------------------------------------------------- 3.3 nested 선택
class Selector:
    """SK lp(2,699행, 한 번 계산)에서 후보별 예측을 만들고 fold별로 고릅니다."""

    def __init__(self, SK, y, fold, U, T, TI):
        self.SK, self.y, self.fold, self.U, self.T, self.TI = SK, np.asarray(y), np.asarray(fold), U, T, TI
        self.rows_f = {f: np.where(self.fold == f)[0] for f in range(5)}
        self._pin = {}

    def pred_inner(self, c, f, g):
        key = (tuple(c), f, g)
        if key not in self._pin:
            r = self.rows_f[g]
            self._pin[key] = apply_one(c, self.SK[r], self.U, r, self.TI[(f, g)]).argmax(1)
        return self._pin[key]

    def pred_outer(self, c):
        """fold f 행에 T_f로 c (모든 행 같은 후보)."""
        out = np.zeros(len(self.y), int)
        for f in range(5):
            r = self.rows_f[f]
            out[r] = apply_one(c, self.SK[r], self.U, r, self.T[f]).argmax(1)
        return out

    def ba_in(self, f, yv=None):
        yv = self.y if yv is None else yv
        gs = [g for g in range(5) if g != f]
        yy = np.concatenate([yv[self.rows_f[g]] for g in gs])
        return np.array([bas(yy, np.concatenate([self.pred_inner(c, f, g) for g in gs])) for c in CANDS])

    @staticmethod
    def pick(ba, group):
        """Δ = BA(c) − BA(ZERO) > 0 중 최대(동률이면 순서 앞), 없으면 ZERO(0번).
        |Δ| ≤ 1e-12는 부동소수 합산 순서 차이(같은 BA)라 0으로 봄 (1차 실행에서 f1 Δ_in 1.1e-16으로 INV가 골라진 것을 고침)."""
        d = ba - ba[0]
        d = np.where(np.abs(d) <= 1e-12, 0.0, d)
        best = 0
        for i in GROUPS[group]:
            if d[i] > 0 and (best == 0 or d[i] > d[best]):
                best = i
        return best

    def select(self):
        """반환: picks {군: [후보 번호 × 5]}, BA_in 표 {f: (22,)}, c_full 번호, BA_full (22,)."""
        tabs = {f: self.ba_in(f) for f in range(5)}
        picks = {g: [self.pick(tabs[f], g) for f in range(5)] for g in GROUPS}
        ba_full = np.array([bas(self.y, self.pred_outer(c)) for c in CANDS])
        return picks, tabs, self.pick(ba_full, "SEL"), ba_full


# ---------------------------------------------------------------- 군 (h40_p0.py SK 표, sim_h40.py G2 경로가 함께 씀)
ARMS = ["BASE", "SEL", "INV", "BAY", "SEL_pre", "INV_R1fix", "WA1"]


def arm_lps(lp_final, G_rows, cl, U, src, fsrc, tables, PICKS, selftest=False, info=None):
    """한 표본의 군별 최종 lp. lp_final = path_lp(G[src], cl) (BASE), G_rows = G[src], fsrc = fold[src], tables = [T_0..T_4].
    PICKS = {군: [후보 튜플 × 5]} (SEL, INV, BAY). selftest면 WA1 λ 0, INV_R1fix ε 1 (R2).
    SEL_pre: 단계를 G[src]에 먼저(SEL과 같은 c_f) → G2 → Sinkhorn. info dict가 있으면 군별 F·add."""
    out = {"BASE": lp_final}
    for a in ("SEL", "INV", "BAY"):
        inf = {} if info is not None else None
        out[a] = apply_rows(PICKS[a], lp_final, U, src, fsrc, tables, inf)
        if info is not None:
            info[a] = inf
    inf = {} if info is not None else None
    out["SEL_pre"] = path_lp(apply_rows(PICKS["SEL"], G_rows, U, src, fsrc, tables, inf), cl)
    if info is not None:
        info["SEL_pre"] = inf
    inf = {} if info is not None else None
    out["INV_R1fix"] = apply_r1fix(lp_final, U, src, eps=1.0 if selftest else 0.0, info=inf)
    if info is not None:
        info["INV_R1fix"] = inf
    wa = ("BAY_WA", 0.0 if selftest else 1.0)
    inf = {} if info is not None else None
    out["WA1"] = apply_rows([wa] * 5, lp_final, U, src, fsrc, tables, inf)
    if info is not None:
        info["WA1"] = inf
    return out


def load_picks(sel_json, selftest=False):
    """{SEL·INV·BAY: [후보 튜플 × 5]}, c_full 튜플. selftest면 모두 ZERO (R2)."""
    import json
    if selftest:
        return {g: [ZERO] * 5 for g in GROUPS}, ZERO
    js = json.loads(Path(sel_json).read_text(encoding="utf-8"))
    return {g: [tuple(CANDS[i]) for i in js["picks"][g]] for g in GROUPS}, tuple(CANDS[js["c_full"]])
