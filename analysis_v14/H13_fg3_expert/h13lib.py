"""실험 14-H13 평가 공통 (p0_eval.py, h13_eval.py, sim_h13.py가 import). CPU만.
(analysis_v14/H9_pair_expert/h9lib.py를 복사해 쌍 재분배를 세 라벨 재분배로 바꿨습니다. 원본은 고치지 않았습니다.)

temp3·redistribute3는 S2 기준 계산 analysis_v14/H13_fg3_expert/s2_p0_ref.py의 같은 이름 함수를 그대로 옮겼습니다
(s2_p0_ref.py는 import하면 계산을 돌리므로 복사. 같은 계산인지는 R4(D4T 숫자 재현)로 확인합니다).
설계 3.2절: 적용 집합 A1 = 게이트 뒤 G의 1순위가 세 라벨 T3 = [claude-fable-5, glm-5.3, glm-5.3-flash] 중 하나인 지문.
세 라벨 질량 M = logsumexp(G[T3])은 두고 세 라벨 안 분포만 mix = (1 − β)·(G[T3] − M) + β·log_softmax(z / T_e)로 바꿔
G′[T3] = M + log_softmax(mix). β = 0.5. T_e = 정답이 세 라벨인 지문에서 3칸 NLL 최소(best_t 격자).
"""
import time
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L = {l: i for i, l in enumerate(LABELS)}
LABELS3 = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]  # 설계 1장 (머리 3칸 순서)
T3 = np.array([L[l] for l in LABELS3])
BETA = 0.5  # 설계 3.2절 (실험 전 고정)
TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
OOF_H13 = ROOT / "out/v14/H13/ntl_fg3_v14h13_oof.npz"
OOF_H13S = ROOT / "out/v14/H13/h13s/ntl_fg3_v14h13s_oof.npz"
# 판정 평가는 서버에서 합니다(설계 6.3절). 이 PC(WSL)는 게이트 LR의 BLAS 차이로 R1 M2·R3이 어긋나는 것이 알려져 있어 표시만 합니다.
SITE = "wsl" if Path("/home/linux/jw/venv-ntl").exists() else "server"


def y3_of(y):
    """18칸 정답 -> 세 라벨 안 번호(0, 1, 2), 세 라벨 밖은 -1."""
    return np.array([list(T3).index(v) if v in T3 else -1 for v in y])


# ---------------------------------------------------------------- s2_p0_ref.py에서 그대로 옮김 (Z3 = 세 칸 로짓 [N, 3])
def temp3(Z3, m, y3):
    nll = [-np.mean(log_softmax(Z3[m] / t, 1)[np.arange(m.sum()), y3[m]]) for t in TGRID]
    return TGRID[int(np.argmin(nll))]


def redistribute3(G, Z3, T, beta, A):
    """세 라벨 질량 M = logsumexp(G_T3)은 두고 세 라벨 안 분포만 log 공간에서 (1−β)·r + β·log softmax(z/T)로 섞어 다시 정규화."""
    out = G.copy()
    g = G[A][:, T3]
    M = logsumexp(g, 1, keepdims=True)
    mix = (1 - beta) * (g - M) + beta * log_softmax(Z3[A] / T, 1)
    out[np.ix_(np.where(A)[0], T3)] = M + log_softmax(mix, 1)
    return out
# ---------------------------------------------------------------- 옮긴 부분 끝


def redistribute3_prob(G, Z3, T, beta, A):
    """참고(설계 8장, 판정 안 함): 확률 공간 섞기. 세 라벨 안 확률 r = softmax(G_T3), q = softmax(z/T), p′ = (1 − β)·r + β·q."""
    out = G.copy()
    g = G[A][:, T3]
    M = logsumexp(g, 1, keepdims=True)
    p = (1 - beta) * np.exp(g - M) + beta * np.exp(log_softmax(Z3[A] / T, 1))
    out[np.ix_(np.where(A)[0], T3)] = M + np.log(np.clip(p, 1e-300, None))
    return out


def apply_A1(G):
    """A1: G의 1순위가 세 라벨 중 하나 (s2_p0_ref.py와 같은 argsort)."""
    return np.isin(np.argsort(-G, 1)[:, 0], T3)


def apply_A2(G):
    """A2(참고): G의 1·2순위가 모두 세 라벨."""
    top = np.argsort(-G, 1)
    return np.isin(top[:, 0], T3) & np.isin(top[:, 1], T3)


def acc3(S, m, y3):
    """세 칸만 놓고 argmax가 정답인 비율 (3라벨 안 정확도)."""
    return float((S[m][:, T3].argmax(1) == y3[m]).mean())


def n_right3(S, m, y3):
    return int((S[m][:, T3].argmax(1) == y3[m]).sum())


def z_alone_right(Z3, m, y3):
    return int((Z3[m].argmax(1) == y3[m]).sum())


def branch_z3(logits):
    """다른 분기(18칸 로짓)의 세 칸 로짓 (D4T, selftest)."""
    return np.asarray(logits, dtype=np.float64)[:, T3]


def load_expert(path, ids, y, fold, keys=("z", "z_e1")):
    """전문가 OOF npz를 읽고 ids·y·fold·labels3가 기준과 같은지 확인합니다. 돌려주는 값: {키: z [N, 3]}, 파일 정보 문자열."""
    zf = np.load(path, allow_pickle=False)
    assert all(k in zf.files for k in keys), (path, zf.files)
    same = dict(ids=bool((zf["ids"].astype(str) == np.asarray(ids).astype(str)).all()), y=bool((zf["y"] == y).all()),
                fold=bool((zf["fold"] == fold).all()), labels3=list(zf["labels3"]) == LABELS3)
    assert all(same.values()), f"{path}: ids·y·fold·labels3가 기준(oof_v10·oof_v4)과 다릅니다 {same}"
    out = {k: zf[k].astype(np.float64) for k in keys}
    for k in keys:
        assert out[k].shape == (len(y), 3) and np.isfinite(out[k]).all(), f"{path} {k}: 모양 {out[k].shape} 또는 NaN (학습이 덜 끝남)"
    import hashlib
    md5 = hashlib.md5(Path(path).read_bytes()).hexdigest()
    info = (f"{path} | md5 {md5} | 키 {sorted(zf.files)} | ids·y·fold·labels3 기준과 같음 {same} | "
            f"수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(path).stat().st_mtime))}")
    return out, info


def site_line():
    return (f"실행 위치 {SITE}. " +
            ("이 PC는 R1 M2·R3이 서버와 어긋나는 것이 알려져 있어 표시만 하고 계속합니다(판정은 서버 값)." if SITE == "wsl"
             else "서버: 모든 재현 점검이 맞아야 계속합니다."))
