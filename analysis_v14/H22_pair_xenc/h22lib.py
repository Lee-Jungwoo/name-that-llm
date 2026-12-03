"""실험 14-H22 평가 공통 (p0_eval.py, h22_eval.py, sim_h22.py가 import). CPU만, 학습 없음.

- top2·pair_T·redistribute: analysis_v14/H10_pair_ngram/h10lib.py의 같은 이름 함수를 복사했습니다(원본은 고치지 않음).
  pair_T만 격자를 인자로 받게 바꿨습니다(H22 격자 = H10 격자 + 5, 8, 설계 4.3절).
- D4P(nested T)는 analysis_v14/H19_pair_wide/h19lib.py(Selector·nested_lists·redistribute_nested, C4_LIST)를 import만 해서 씁니다(H19 C4와 같은 군).
- 짝 점수 표(설계 4.1절): 교차 인코더 산출 xenc_scores_s<seed>.parquet(열 i, j, pair, s, s_s1h)을 읽어
  c_p(i, j) = (s_p(i, j) − s_p(j, i)) / 2 사전으로 만듭니다. 두 순서가 다 있어야 합니다(R6).
- 행의 z(설계 4.2절, 표본마다): 슬롯 i의 원본 행 src_i, 묶음 cl_i, 게이트 뒤 G[src]의 1·2순위가 쌍 p인 슬롯 A_p에서
  짝 상대 P_i = { j ∈ A_p : cl_j = cl_i, j ≠ i, src_j ≠ src_i }, X_p = P_i가 비지 않은 슬롯, z_i = P_i의 c_p(src_i, src_j) 평균.
  짝 상대 구조(partner_struct)는 군과 무관하므로 표본마다 한 번 만들고, 군마다 점수 사전만 바꿔 z를 냅니다(zvals).
- 재분배(설계 4.3절): X_p 슬롯만 d′ = (1 − β)·d + β·z/T, 쌍 질량 M 보존. T는 슬롯 src의 fold로 고른 T_{p,k}(nested) 또는 하나의 T(fullT).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v14/H19_pair_wide"))
from h19lib import C4_LIST, Selector, nested_lists, redistribute_nested  # noqa: E402,F401

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L = {l: i for i, l in enumerate(LABELS)}
# 설계 2.1절 (실험 전 고정). 짧은 이름 -> (a, b). s_p(X, Y) = "X가 a, Y가 b"의 log-odds
PAIRS = {"gem": ("gemini-3.7-flash", "gemini-3.8-flash"), "glm": ("glm-5.3", "glm-5.3-flash"),
         "fg53": ("claude-fable-5", "glm-5.3"), "fgfl": ("claude-fable-5", "glm-5.3-flash")}
NAMES = list(PAIRS)
BETA = 0.5  # 설계 4.3절
TARGET5 = ["gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5"]  # 설계 5.3절 목표 밖 recall
TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)          # H10·H19 격자 (D4P)
TGRID22 = TGRID + (5, 8)                                          # 설계 4.3절 H22 격자
OUT = ROOT / "out/v14/H22"
SCORES = {42: OUT / "s42/xenc_scores_s42.parquet", 142: OUT / "s142/xenc_scores_s142.parquet"}
VAL_SCORES = {42: OUT / "s42/val_scores_s42.parquet", 142: OUT / "s142/val_scores_s142.parquet"}
TIMES = {42: OUT / "s42/times_s42.json", 142: OUT / "s142/times_s142.json"}
NEEDED = OUT / "s2/needed_pairs.parquet"


def ab(name):
    a, b = PAIRS[name]
    return L[a], L[b]


# ---------------------------------------------------------------- h10lib.py에서 복사 (pair_T는 격자 인자만 더함)
def top2(S):
    o = np.argsort(-S, 1)[:, :2]
    return np.sort(o, 1)


def pair_T(z, m, ya, grid=TGRID):
    """이진 log-odds z의 온도: 행 m에서 이진 NLL 최소 (격자)."""
    nll = [-np.mean(np.where(ya[m], np.log(expit(z[m] / t) + 1e-12), np.log(expit(-z[m] / t) + 1e-12))) for t in grid]
    return grid[int(np.argmin(nll))]


def redistribute(G, zmap, beta):
    """design 3.3절(H10): 행의 G 1·2순위가 목표 쌍이면 그 쌍 질량 M은 두고 log-odds만 (1−β)·d + β·z/T로."""
    out = G.copy()
    t2 = top2(G)
    for (a, bb), (z, T) in zmap.items():
        A = (t2 == np.sort([a, bb])).all(1)
        M = np.logaddexp(G[A, a], G[A, bb])
        d = (1 - beta) * (G[A, a] - G[A, bb]) + beta * z[A] / T
        out[A, a] = M + np.log(expit(d))
        out[A, bb] = M + np.log(expit(-d))
    return out
# ---------------------------------------------------------------- 복사 끝


def true_pairs(prompt, y):
    """진짜 짝(s2_ref.py 2장과 같음): 쌍마다 프롬프트의 a 지문 첫 행 i, b 지문 첫 행 j. DataFrame(pair, i(a), j(b), prompt)."""
    rows = []
    for n in NAMES:
        a, bb = ab(n)
        for p in np.unique(prompt):
            ia = np.where((prompt == p) & (y == a))[0]
            ib = np.where((prompt == p) & (y == bb))[0]
            if len(ia) and len(ib):
                rows.append((n, int(ia[0]), int(ib[0]), p))
    return pd.DataFrame(rows, columns=["pair", "i", "j", "prompt"])


class XScores:
    """짝 점수 표. col = "s"(학습 후) 또는 "s_s1h"(학습 전). c[p][(i, j)] = (s_p(i, j) − s_p(j, i)) / 2."""

    def __init__(self, df, col="s", name=""):
        self.name, self.col = name, col
        df = df[["i", "j", "pair", col]].copy()
        self.n = len(df)
        key = {(int(i), int(j), p): float(v) for i, j, p, v in zip(df.i, df.j, df.pair, df[col])}
        self.missing_rev = [k for k in key if (k[1], k[0], k[2]) not in key]
        self.c = {n: {} for n in NAMES}
        for (i, j, p), v in key.items():
            r = key.get((j, i, p))
            if r is not None:
                self.c[p][(i, j)] = (v - r) / 2
        self.s = key

    @classmethod
    def read(cls, path, col="s", name=""):
        return cls(pd.read_parquet(path), col, name)

    def antisym_max(self):
        """R6: max |c(i, j) + c(j, i)|."""
        return max((abs(v + self.c[p][(j, i)]) for p in NAMES for (i, j), v in self.c[p].items()), default=0.0)

    def order_consistency(self):
        """sign(s(i, j)) = −sign(s(j, i)) 비율."""
        k = [(v, self.s[(j, i, p)]) for (i, j, p), v in self.s.items() if (j, i, p) in self.s]
        return float(np.mean([np.sign(a) == -np.sign(b) for a, b in k])) if k else float("nan")


def sign_scores(xs):
    """참고 군: c 대신 부호(±1)만 쓰는 점수 사전 (z = 짝 상대 sign(c) 평균)."""
    out = XScores.__new__(XScores)
    out.name, out.col, out.n, out.missing_rev, out.s = xs.name + "_sign", xs.col, xs.n, [], xs.s
    out.c = {p: {k: float(np.sign(v)) for k, v in d.items()} for p, d in xs.c.items()}
    return out


def fake_scores(lora, pairs_df):
    """selftest(설계 5.5절): s_p(i, j) = d_i − d_j, d = v9 4B 로짓 a − b. pairs_df 열 i, j, pair -> 같은 형식의 DataFrame(s, s_s1h)."""
    d = {n: (lora[:, ab(n)[0]] - lora[:, ab(n)[1]]).astype(np.float64) for n in NAMES}
    s = np.array([d[p][i] - d[p][j] for i, j, p in zip(pairs_df.i, pairs_df.j, pairs_df.pair)], dtype=np.float32)
    out = pairs_df[["i", "j", "pair"]].copy()
    out["s"] = s
    out["s_s1h"] = s
    return out


def inference_pairs(prompt, y, needed=NEEDED):
    """노트북 T7과 같은 순서쌍 목록: needed_pairs ∪ 진짜 짝 두 순서 (열 i, j, pair)."""
    npd = pd.read_parquet(needed)[["i", "j", "pair"]]
    tp = true_pairs(prompt, y)
    tp2 = pd.concat([tp[["i", "j", "pair"]], tp[["j", "i", "pair"]].rename(columns={"j": "i", "i": "j"})])
    return pd.concat([npd, tp2]).drop_duplicates().sort_values(["pair", "i", "j"]).reset_index(drop=True)


def partner_struct(Gs, cl, src):
    """표본 하나의 짝 상대 구조. Gs = 슬롯의 게이트 뒤 G (= G[src]), cl = 슬롯 묶음, src = 슬롯 원본 행.
    돌려주는 값: {쌍: (X 슬롯 번호 배열, 원본 행 배열, [짝 상대 원본 행 목록])}, A 슬롯 수 {쌍: 개수}."""
    t2 = top2(Gs)
    out, nA = {}, {}
    for n in NAMES:
        a, bb = ab(n)
        A = np.where((t2 == np.sort([a, bb])).all(1))[0]
        nA[n] = len(A)
        by = {}
        for i in A:
            by.setdefault(cl[i], []).append(i)
        xs, ss, ps = [], [], []
        for i in A:
            js = [int(src[j]) for j in by[cl[i]] if j != i and src[j] != src[i]]
            if js:
                xs.append(i)
                ss.append(int(src[i]))
                ps.append(js)
        out[n] = (np.array(xs, dtype=int), np.array(ss, dtype=int), ps)
    return out, nA


def zvals(struct, xs):
    """군의 z: {쌍: (X 슬롯, z 배열)}. 필요한 c가 없으면 KeyError(R6)."""
    out = {}
    for n, (slots, srcs, ps) in struct.items():
        cp = xs.c[n]
        out[n] = (slots, np.array([np.mean([cp[(si, sj)] for sj in js]) for si, js in zip(srcs, ps)], dtype=np.float64))
    return out


def need_keys(struct):
    """표본에 필요한 (src_i, src_j, 쌍) 집합 (R5 needed_pairs 재생성)."""
    return {(int(si), int(sj), n) for n, (_, srcs, ps) in struct.items() for si, js in zip(srcs, ps) for sj in js}


def nested_T(zx, src_fold, y_src, grid=TGRID22, nfold=5):
    """T_{p,k} (설계 4.3절): OOF m18 X_p ∩ (정답 쌍 안) ∩ (fold ≠ k) 행에서 z로 이진 NLL 최소. zx = zvals(OOF m18)
    (OOF m18은 슬롯 = 원본 행). src_fold, y_src = 원본 행의 fold, 정답. 돌려주는 값: {쌍: [T_0, ..., T_4]}, {쌍: T 전체}."""
    Tn, Tf = {}, {}
    for n, (slots, z) in zx.items():
        a, bb = ab(n)
        yy, ff = y_src[slots], src_fold[slots]
        inp = np.isin(yy, [a, bb])
        Tn[n] = [pair_T(z, inp & (ff != k), yy == a, grid) for k in range(nfold)]
        Tf[n] = pair_T(z, inp, yy == a, grid)
    return Tn, Tf


def redistribute_slots(Gs, zx, Tsel, beta, slot_fold=None):
    """X 슬롯만 재분배. zx = {쌍: (슬롯, z)}. Tsel = {쌍: [T_k]}(nested, slot_fold = 슬롯 원본 행의 fold 필요) 또는 {쌍: T}.
    돌려주는 값: G′ (슬롯 × 18) 사본."""
    out = Gs.copy()
    for n, (slots, z) in zx.items():
        if not len(slots):
            continue
        a, bb = ab(n)
        T = Tsel[n]
        Tv = np.asarray(T, dtype=np.float64)[slot_fold[slots]] if np.ndim(T) else float(T)
        M = np.logaddexp(Gs[slots, a], Gs[slots, bb])
        d = (1 - beta) * (Gs[slots, a] - Gs[slots, bb]) + beta * z / Tv
        out[slots, a] = M + np.log(expit(d))
        out[slots, bb] = M + np.log(expit(-d))
    return out


def d4p_lists(G, v4, y, fold, sk_fn):
    """D4P(H19 C4와 같음): 4쌍 고정, fold k마다 fold 밖 정답 쌍 안 행으로 T(H10 격자). 돌려주는 값: nested 목록 5개."""
    sel = Selector(G, sk_fn(G).argmax(1), v4, y)
    return nested_lists(sel, fold, pairs=C4_LIST)


def d4p_T_table(lists):
    """D4P nested 목록 -> {쌍 이름: [T_k]} (X 슬롯에만 넣는 참고 군 D4P_X용)."""
    inv = {tuple(sorted(ab(n))): n for n in NAMES}
    out = {n: [None] * len(lists) for n in NAMES}
    for k, lst in enumerate(lists):
        for p, T in lst:
            out[inv[tuple(p)]][k] = T
    return out


def v4_zx(struct, v4):
    """참고 군 D4P_X: X 슬롯에 v4 4B 로짓 a − b (자기 행)."""
    out = {}
    for n, (slots, srcs, _) in struct.items():
        a, bb = ab(n)
        out[n] = (slots, (v4[srcs, a] - v4[srcs, bb]).astype(np.float64))
    return out
