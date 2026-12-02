"""실험 14-H9 평가 공통 (p0_eval.py, h9_eval.py, sim_h9.py가 import). CPU만.

top2·pair_T·redistribute는 S2 기준 계산 analysis_v14/H9_pair_expert/s2_p0_ref.py의 같은 이름 함수를 그대로 옮겼습니다
(s2_p0_ref.py는 import하면 계산을 돌리므로 복사. 같은 계산인지는 h9_eval.py의 R4(D4P 숫자 재현)로 확인합니다).
설계 3.2절: 게이트 뒤 G의 1·2순위가 목표 쌍 {a, b}면 쌍 질량 M = logaddexp(G_a, G_b)는 두고 log-odds만
d′ = (1 − β)·(G_a − G_b) + β·z/T_e 로 바꿉니다. T_e = 정답이 쌍 안인 지문에서 이진 NLL 최소(best_t 격자).
"""
from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L = {l: i for i, l in enumerate(LABELS)}
# 설계 2.1절 (실험 전 고정). 짧은 이름 -> (a, b). z = 로짓(a) − 로짓(b)
PAIRS = {"gem": ("gemini-3.7-flash", "gemini-3.8-flash"), "glm": ("glm-5.3", "glm-5.3-flash"),
         "fg53": ("claude-fable-5", "glm-5.3"), "fgfl": ("claude-fable-5", "glm-5.3-flash")}
BETA = 0.5  # 설계 3.2절
TARGET5 = ["gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5"]  # 설계 6.2절 목표 밖 recall
TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
OOF_P0 = ROOT / "out/v14/H9/p0/ntl_pairexp_v14h9_{}_oof.npz"
OOF_MAIN = ROOT / "out/v14/H9/ntl_pairexp_v14h9_{}_oof.npz"


# ---------------------------------------------------------------- s2_p0_ref.py에서 그대로 옮김
def top2(S):
    o = np.argsort(-S, 1)[:, :2]
    return np.sort(o, 1)


def pair_T(z, m, ya):
    """이진 log-odds z의 온도: 정답 쌍 안 행 m에서 이진 NLL 최소 (best_t 격자)."""
    nll = [-np.mean(np.where(ya[m], np.log(expit(z[m] / t) + 1e-12), np.log(expit(-z[m] / t) + 1e-12))) for t in TGRID]
    return TGRID[int(np.argmin(nll))]


def redistribute(G, zmap, beta):
    """design 3.2절: 행의 G 1·2순위가 목표 쌍이면 그 쌍 질량 M은 두고 log-odds만 (1−β)·d + β·z/T로."""
    out = G.copy()
    t2 = top2(G)
    for (a, bb), (z, T) in zmap.items():
        A = (t2 == np.sort([a, bb])).all(1)
        M = np.logaddexp(G[A, a], G[A, bb])
        d = (1 - beta) * (G[A, a] - G[A, bb]) + beta * z[A] / T
        out[A, a] = M + np.log(expit(d))
        out[A, bb] = M + np.log(expit(-d))
    return out
# ---------------------------------------------------------------- 옮긴 부분 끝


def redistribute_prob(G, zmap, beta):
    """참고(설계 8장, 판정 안 함): 확률 공간 섞기. 쌍 안 비율 r = σ(G_a − G_b), q = σ(z/T), p′ = (1 − β)·r + β·q."""
    out = G.copy()
    t2 = top2(G)
    for (a, bb), (z, T) in zmap.items():
        A = (t2 == np.sort([a, bb])).all(1)
        M = np.logaddexp(G[A, a], G[A, bb])
        p = (1 - beta) * expit(G[A, a] - G[A, bb]) + beta * expit(z[A] / T)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        out[A, a] = M + np.log(p)
        out[A, bb] = M + np.log1p(-p)
    return out


def ab(name):
    a, b = PAIRS[name]
    return L[a], L[b]


def make_zmap(zs, y, names=None):
    """zs: {짧은 이름: z [N]} -> redistribute용 {(a, b): (z, T_e)}. T_e는 정답 쌍 안 행에서 pair_T."""
    out = {}
    for name in (names or list(zs)):
        a, b = ab(name)
        z = np.asarray(zs[name], dtype=np.float64)
        inpair = np.isin(y, [a, b])
        out[(a, b)] = (z, pair_T(z, inpair, y == a))
    return out


def branch_z(logits, name):
    """다른 분기(18칸 로짓)의 쌍 로짓 차 a − b (D4P, selftest)."""
    a, b = ab(name)
    return (logits[:, a] - logits[:, b]).astype(np.float64)


def load_expert(path, ids, y, fold, keys=("z", "zs", "z_e1", "z_s1h")):
    """전문가 OOF npz를 읽고 ids·y·fold가 기준과 같은지 확인합니다. 돌려주는 값: {키: z}, 파일 정보 문자열."""
    zf = np.load(path, allow_pickle=False)
    assert all(k in zf.files for k in keys), (path, zf.files)
    same = dict(ids=bool((zf["ids"].astype(str) == np.asarray(ids).astype(str)).all()), y=bool((zf["y"] == y).all()),
                fold=bool((zf["fold"] == fold).all()))
    assert all(same.values()), f"{path}: ids·y·fold가 기준(oof_v10·oof_v4)과 다릅니다 {same}"
    out = {k: zf[k].astype(np.float64) for k in keys}
    for k in ("z", "zs"):
        assert np.isfinite(out[k]).all(), f"{path} {k}에 NaN이 있습니다(학습이 덜 끝남)."
    import time
    info = (f"{path} | 쌍 {list(zf['pair'])} | 키 {sorted(zf.files)} | ids·y·fold 기준과 같음 {same} | "
            f"수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(path).stat().st_mtime))}")
    return out, info
