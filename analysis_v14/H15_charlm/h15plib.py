"""실험 14-H15 부 셀(쌍 우도비 재분배) 공통 (p0_eval.py, h15p_eval.py, sim_h15p.py가 import). CPU만.
(analysis_v14/H10_pair_ngram/h10lib.py를 복사해 OUT 경로를 바꾸고, 전문가 OOF 읽기(load_expert) 대신 LM 우도비 lm_z를 넣었습니다.
 원본은 고치지 않았습니다. H10 전문가 산출 out/v14/H10/은 읽지 않습니다.)
설계 3.6절: 쌍 점수 z_ab = 100 · (s_a − s_b) (n = 6 LM 원점수, 100문자당 로그 우도비). 보정 LR을 거치지 않습니다.

top2·pair_T·redistribute는 S2 기준 계산 analysis_v14/H9_pair_expert/s2_p0_ref.py(= H10 s2_ref.py)의 같은 이름 함수를 그대로 옮겼습니다
(s2_ref.py는 import하면 계산을 돌리므로 복사. 같은 계산인지는 h15p_eval.py·p0_eval.py의 R5(D4P·NGP) 숫자 재현으로 확인합니다).
설계 3.3절: 게이트 뒤 G의 1·2순위가 목표 쌍 {a, b}면 쌍 질량 M = logaddexp(G_a, G_b)는 두고 log-odds만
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
BETA = 0.5  # 설계 3.3절
TARGET5 = ["gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5"]  # 설계 5.2절 목표 밖 recall
TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
OUT = ROOT / "out/v14/H15"
SCORES_PATH = OUT / "lm_scores.npz"


# ---------------------------------------------------------------- s2_p0_ref.py에서 그대로 옮김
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
# ---------------------------------------------------------------- 옮긴 부분 끝


def redistribute_prob(G, zmap, beta):
    """참고(판정 안 함): 확률 공간 섞기. 쌍 안 비율 r = σ(G_a − G_b), q = σ(z/T), p′ = (1 − β)·r + β·q."""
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


def lm_z(S, name):
    """설계 3.6절: 원점수 S [N × 18] (문자당 평균 ln p) -> 쌍 점수 100 · (s_a − s_b)."""
    a, b = ab(name)
    return 100.0 * (np.asarray(S, dtype=np.float64)[:, a] - np.asarray(S, dtype=np.float64)[:, b])


def load_scores(path, ids, y, fold, keys=("S_n6", "S_n6_s")):
    """lm_scores.npz를 읽고 ids·y·fold가 기준과 같은지 확인합니다. 돌려주는 값: {키: S}, 파일 정보 문자열."""
    import time
    zf = np.load(path, allow_pickle=False)
    assert all(k in zf.files for k in keys), (path, zf.files)
    same = dict(ids=bool((zf["ids"].astype(str) == np.asarray(ids).astype(str)).all()), y=bool((zf["y"] == y).all()),
                fold=bool((zf["fold"] == fold).all()))
    assert all(same.values()), f"{path}: ids·y·fold가 기준(oof_v10·oof_v4)과 다릅니다 {same}"
    out = {k: zf[k].astype(np.float64) for k in keys}
    for k in keys:
        assert np.isfinite(out[k]).all(), f"{path} {k}에 NaN이 있습니다."
    info = (f"{path} | 키 {sorted(zf.files)} | ids·y·fold 기준과 같음 {same} | "
            f"수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(path).stat().st_mtime))}")
    return out, info
