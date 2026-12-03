"""실험 14-H16 공통 (p0_eval.py, h16_eval.py, sim_h16.py가 import). CPU만, 학습 없음.

- top2·redistribute: analysis_v14/H19_pair_wide/h19lib.py(= H10 h10lib.py)의 같은 이름 함수를 그대로 복사(원본은 고치지 않음).
- pair_T·nested_cal: S2 기준 계산 analysis_v14/H16_lm_ratio/s2_ref.py의 같은 이름 함수를 그대로 복사하고 격자만 인자로 받게 함.
  H16 z̃(design 3.4절): 격자 TGRID_H16 (0.05 ~ 50), 치우침 b_k 빼기 + T_k. C4: 격자 TGRID_C4(H19, 0.05 ~ 3), 치우침 없음. C4b: TGRID_C4 + 치우침.
- 재분배는 z̃(fold k 행에 fold k의 b_k·T_k를 이미 적용)를 T = 1로 넘겨 redistribute를 한 번 부릅니다(s2_ref.py와 같음).
- 점수 npz (커널 출력 h16_scores_<묶음>_s<seed>.npz): s_e2·s_e1 [2,699 × 묶음 라벨 수], labels, ids, y, fold. z = 100·(s_a − s_b).
"""
from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v14/H16"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
PAIRS = {"gem": ("gemini-3.7-flash", "gemini-3.8-flash"), "glm": ("glm-5.3", "glm-5.3-flash"),
         "fg53": ("claude-fable-5", "glm-5.3"), "fgfl": ("claude-fable-5", "glm-5.3-flash")}
BUNDLE_OF_PAIR = {"gem": "G", "glm": "F", "fg53": "F", "fgfl": "F"}
TARGET_LABELS = ["gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5", "glm-5.3", "glm-5.3-flash"]
BETA = 0.5
TGRID_C4 = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)                                   # h19lib.TGRID
TGRID_H16 = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 50)     # design 3.4절


# ---------------------------------------------------------------- h19lib.py에서 그대로 복사
def top2(S):
    o = np.argsort(-S, 1)[:, :2]
    return np.sort(o, 1)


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


# ---------------------------------------------------------------- s2_ref.py에서 복사 (격자만 인자)
def pair_T(z, m, ya, tgrid):
    nll = [-np.mean(np.where(ya[m], np.log(expit(z[m] / t) + 1e-12), np.log(expit(-z[m] / t) + 1e-12))) for t in tgrid]
    return tgrid[int(np.argmin(nll))]


def nested_cal(z, y, fold, a, b, bias, tgrid):
    """fold k 행에 쓸 (z − b_k) / T_k. b_k·T_k는 fold ≠ k이고 정답이 쌍 안인 행만으로 정함."""
    zc = np.zeros_like(z)
    Ts, bs = [], []
    for k in range(5):
        o = (fold != k) & np.isin(y, [a, b])
        bk = 0.5 * (z[o & (y == a)].mean() + z[o & (y == b)].mean()) if bias else 0.0
        Tk = pair_T(z - bk, o, y == a, tgrid)
        m = fold == k
        zc[m] = (z[m] - bk) / Tk
        Ts.append(Tk)
        bs.append(round(float(bk), 4))
    return zc, Ts, bs
# ---------------------------------------------------------------- 복사 끝


def load_scores(path, D):
    """커널 점수 npz를 읽고 ids·y·fold가 기준(oof_v10 ids, oof_v4 y·fold)과 같은지, 값이 유한한지 확인(R8)."""
    z = np.load(path, allow_pickle=True)
    assert (z["ids"].astype(str) == D["ids"].astype(str)).all(), f"{path}: ids가 oof_v10과 다릅니다"
    assert (z["y"] == D["y"]).all() and (z["fold"] == D["fold"]).all(), f"{path}: y·fold가 oof_v4와 다릅니다"
    for k in ("s_e2", "s_e1"):
        assert np.isfinite(z[k]).all(), f"{path}: {k}에 유한하지 않은 값"
    return dict(labels=list(z["labels"]), s_e2=z["s_e2"].astype(np.float64), s_e1=z["s_e1"].astype(np.float64),
                ntok=z["ntok"], path=str(path))


def lm_z(sc, la, lb, key="s_e2"):
    """z = 100 · (s_a − s_b) (100토큰당 로그 우도비)."""
    ia, ib = sc["labels"].index(la), sc["labels"].index(lb)
    return 100.0 * (sc[key][:, ia] - sc[key][:, ib])


def zmap_lm(scores, y, fold, key="s_e2", tgrid=TGRID_H16, pairs=PAIRS):
    """scores = {"G": 점수 dict, "F": 점수 dict}. 돌려줌: zmap {(a, b): (z̃, 1.0)}, 쌍별 (b_k 목록, T_k 목록), 쌍별 z̃."""
    zm, cal, zt = {}, {}, {}
    for nm, (la, lb) in pairs.items():
        a, b = L[la], L[lb]
        z = lm_z(scores[BUNDLE_OF_PAIR[nm]], la, lb, key)
        zc, Ts, bs = nested_cal(z, y, fold, a, b, True, tgrid)
        zm[(a, b)] = (zc, 1.0)
        cal[nm] = (bs, Ts)
        zt[nm] = zc
    return zm, cal, zt


def zmap_v4(v4, y, fold, bias, pairs=PAIRS):
    """C4(bias False) / C4b(bias True): v4 4B 로짓 a − b, 격자 TGRID_C4 (s2_ref.py와 같음)."""
    zm, cal, zt = {}, {}, {}
    for nm, (la, lb) in pairs.items():
        a, b = L[la], L[lb]
        zc, Ts, bs = nested_cal(v4[:, a] - v4[:, b], y, fold, a, b, bias, TGRID_C4)
        zm[(a, b)] = (zc, 1.0)
        cal[nm] = (bs, Ts)
        zt[nm] = zc
    return zm, cal, zt


def pair_sets(G, y, la, lb):
    """A (G 1·2순위 = 쌍), S (A 중 정답 쌍 안), P (정답 쌍 안), ya (정답 a)."""
    a, b = L[la], L[lb]
    t2 = top2(G)
    A = (t2 == np.sort([a, b])).all(1)
    P = np.isin(y, [a, b])
    return A, A & P, P, y == a


def fake_scores(logits, D, scale=100.0):
    """selftest용 가짜 점수: s_c = 로짓_c / 100 → z = 로짓_a − 로짓_b. 묶음별 dict (s_e1은 s_e2와 같게)."""
    out = {}
    for bnd, labs in (("G", ["gemini-3.7-flash", "gemini-3.8-flash"]), ("F", ["claude-fable-5", "glm-5.3", "glm-5.3-flash"])):
        s = np.stack([logits[:, L[l]].astype(np.float64) / scale for l in labs], 1)
        out[bnd] = dict(labels=labs, s_e2=s, s_e1=s.copy(), ntok=np.full(len(D["y"]), 100), path="(가짜)")
    return out


def save_fake_npz(scores, D, path_by_bundle):
    for bnd, p in path_by_bundle.items():
        sc = scores[bnd]
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, s_e2=sc["s_e2"], s_e1=sc["s_e1"], sum_e2=sc["s_e2"] * 100, sum_e1=sc["s_e1"] * 100, ntok=sc["ntok"],
                 labels=np.array(sc["labels"]), ids=D["ids"], y=D["y"], fold=D["fold"])
