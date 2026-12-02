"""실험 14-H19 공통 (h19_eval.py, sim_h19.py가 import). CPU만, 학습 없음.

- top2·pair_T·redistribute: analysis_v14/H10_pair_ngram/h10lib.py의 같은 이름 함수를 그대로 복사했습니다(원본은 고치지 않음).
- nested 쌍 고르기(design.md 3.2절, 규칙 A·B·C): S2 기준 계산 s2_ref.py(규칙 A), s2_ref_alt.py(규칙 B·C)의 고르기 계산을 그대로 옮겼습니다.
  z는 s2_ref*.py처럼 v4 로짓(float32)의 차 v4[:, a] − v4[:, b]를 그대로 씁니다(고르기와 T). 재분배에는 h10lib.branch_z처럼
  float64로 바꾼 z를 쓰고 T는 고르기에서 정한 값을 씁니다.
- fold별 재분배(design.md 3.1절): fold k 행에는 fold k의 (쌍 목록, T)를 씁니다. 행별 계산이라 fold마다 redistribute를 부르고
  fold k 행만 가져옵니다.
"""
import itertools
from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
N_MUT = 8      # design 3.2절 (i)
BETA = 0.5     # design 3.1절
TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
# C4 = D4P 4쌍 고정 (design 3.3절, h10lib.PAIRS와 같음)
C4_PAIRS = {"gem": ("gemini-3.7-flash", "gemini-3.8-flash"), "glm": ("glm-5.3", "glm-5.3-flash"),
            "fg53": ("claude-fable-5", "glm-5.3"), "fgfl": ("claude-fable-5", "glm-5.3-flash")}
C4_LIST = [tuple(sorted((L[a], L[b]))) for a, b in C4_PAIRS.values()]
OUT = ROOT / "out/v14/H19"


# ---------------------------------------------------------------- h10lib.py에서 그대로 복사
def top2(S):
    o = np.argsort(-S, 1)[:, :2]
    return np.sort(o, 1)


def pair_T(z, m, ya):
    """이진 log-odds z의 온도: 정답 쌍 안 행 m에서 이진 NLL 최소 (best_t 격자)."""
    nll = [-np.mean(np.where(ya[m], np.log(expit(z[m] / t) + 1e-12), np.log(expit(-z[m] / t) + 1e-12))) for t in TGRID]
    return TGRID[int(np.argmin(nll))]


def redistribute(G, zmap, beta):
    """design 3.3절: 행의 G 1·2순위가 목표 쌍이면 그 쌍 질량 M은 두고 log-odds만 (1−β)·d + β·z/T로."""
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


def pname(p):
    return f"{LABELS[p[0]]}·{LABELS[p[1]]}"


class Selector:
    """design 3.2절 고르기. G = V11 게이트 뒤 log 확률, pk = sinkhorn_balance(G).argmax(1)(라벨 안 씀, 2,699행 한 번),
    v4 = analysis_v4/oof_v4.npz lora_oof (float32, s2_ref*.py와 같은 dtype), y = 정답."""

    def __init__(self, G, pk, v4, y):
        self.G, self.pk, self.v4, self.y = G, pk, v4, y
        self.t2 = top2(G)

    def stats(self, a, bb, out):
        """한 쌍의 고르기 통계 (out = 고르기에 쓰는 행 마스크). s2_ref.py·s2_ref_alt.py와 같은 계산."""
        G, y, pk, v4 = self.G, self.y, self.pk, self.v4
        mut = int(((((y == a) & (pk == bb)) | ((y == bb) & (pk == a))) & out).sum())
        S = (self.t2 == [a, bb]).all(1) & np.isin(y, [a, bb]) & out
        ya = y == a
        z = v4[:, a] - v4[:, bb]          # float32 (s2_ref*.py와 같음)
        d = G[:, a] - G[:, bb]
        T = pair_T(z, np.isin(y, [a, bb]) & out, ya)
        r = dict(mut=mut, nS=int(S.sum()), T=T)
        if S.sum() > 0:
            r["accG"] = float(((d[S] > 0) == ya[S]).mean())                              # sign(d)
            r["acc4"] = float(((z[S] > 0) == ya[S]).mean())                              # sign(z) (규칙 A)
            r["accM"] = float((((0.5 * d + 0.5 * z / T)[S] > 0) == ya[S]).mean())       # sign(0.5·d + 0.5·z/T) (규칙 B)
        return r

    def select(self, out, rule):
        """돌려주는 값: [((a, b), T), ...] (a < b, itertools.combinations 순서)."""
        sel = []
        for a, bb in itertools.combinations(range(K), 2):
            r = self.stats(a, bb, out)
            if r["mut"] < N_MUT or r["nS"] == 0:
                continue
            if rule == "C" or (rule == "B" and r["accM"] > r["accG"]) or (rule == "A" and r["acc4"] > r["accG"]):
                sel.append(((a, bb), r["T"]))
        return sel

    def fixed(self, pairs, out):
        """쌍 목록 고정(C4), T만 out 행에서."""
        return [(p, self.stats(p[0], p[1], out)["T"]) for p in pairs]


def z64(v4, p):
    """재분배용 z (h10lib.branch_z와 같음: 로짓 a − b를 float64로)."""
    return (v4[:, p[0]] - v4[:, p[1]]).astype(np.float64)


def nested_lists(sel, fold, rule=None, pairs=None):
    """fold k마다 fold 밖으로 고른 [(쌍, T)] 목록 5개."""
    out = []
    for k in range(5):
        o = fold != k
        out.append(sel.fixed(pairs, o) if pairs is not None else sel.select(o, rule))
    return out


def redistribute_nested(G, v4, fold, lists, beta):
    """fold k 행에는 lists[k]의 (쌍, T)로 재분배한 G′를 씁니다 (2,699행 전체)."""
    out = G.copy()
    for k in range(5):
        zmap = {p: (z64(v4, p), T) for p, T in lists[k]}
        Gk = redistribute(G, zmap, beta)
        m = fold == k
        out[m] = Gk[m]
    return out


def redistribute_full(G, v4, lst, beta):
    """전체 OOF로 고른 하나의 목록(M_full, D4P_fullT)을 모든 행에."""
    return redistribute(G, {p: (z64(v4, p), T) for p, T in lst}, beta)


def applied_mask(G, fold, lists):
    """fold k 행 중 G 1·2순위가 fold k 목록의 쌍인 행 (nested 적용 행)과 그 쌍 (없으면 −1)."""
    t2 = top2(G)
    cover = np.zeros(len(G), bool)
    which = np.full((len(G), 2), -1)
    for k in range(5):
        for p, _ in lists[k]:
            A = (t2 == list(p)).all(1) & (fold == k)
            cover |= A
            which[A] = p
    return cover, which
