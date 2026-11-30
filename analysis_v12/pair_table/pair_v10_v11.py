"""v12 가설 설정용: docs/08의 헷갈리는 쌍을 v10 → v11이 얼마나 고쳤는지 (CPU, 학습 없음).

비교 네 칸 (모두 train OOF 2,699행):
  v10 게이트 뒤   = v10 블렌드(lora 0.6 / deb 0.2 / ng 0.2) + 회사 게이트           (DeBERTa = v10)
  v11 게이트 뒤   = 같은 블렌드·게이트, DeBERTa만 H4                                 (v11 OOF 판정 지표)
  v10 test 경로   = v10 게이트 뒤 → 군집 중심화 γ 0.5(크기 2~18) → Sinkhorn           (군집 = train TF-IDF 거리 0.9, m18)
  v11 test 경로   = v11 게이트 뒤 → 군집 중심화 G2 γ(n) = 0.5 + 0.5(n−2)/16 → Sinkhorn
계산은 analysis_v11/H4_deb_stage1_ep2/h4_eval.py와 같은 식(온도·게이트·Sinkhorn)을 옮겨 씀. 군집은 out/v11/H2/clusters.npy(읽기만).
쌍 지표: 상호 오답(A→B + B→A), A·B recall, 쌍 AUC(A·B 정답 행에서 log p(A) − log p(B)).
사용: .venv/bin/python -I analysis_v12/pair_table/pair_v10_v11.py > analysis_v12/pair_table/logs/pair_v10_v11.log
"""
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {l: i for i, l in enumerate(LABELS)}
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]

v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold = v4["y"], v4["fold"]
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
h4 = np.load(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz")
assert (h4["ids"] == v10["ids"]).all() and (v10["y"] == y).all()
CL = np.load(ROOT / "out/v11/H2/clusters.npy")


def lsm(x, t=1.0):
    x = x / t
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def best_t(s, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)):
    return grid[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in grid]))]


def sinkhorn_balance(lp, rho=0.35, n_iter=10, damping=0.5):
    sm = lambda v: np.exp(v - logsumexp(v, axis=1, keepdims=True))
    target = (1 - rho) * sm(lp).mean(0) + rho / lp.shape[1]
    bias = np.zeros(lp.shape[1])
    for _ in range(n_iter):
        bias += damping * (np.log(target) - np.log(sm(lp + bias).mean(0)))
    return lp + bias


def gate(lps, blend_lp):
    out = blend_lp.copy()
    for name, cols in FAMILIES.items():
        feat = np.hstack([lp[:, cols] for lp in lps])
        spec = np.zeros((len(y), len(cols)))
        for a, b in folds:
            rows = a[np.isin(y[a], cols)]
            spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(feat[rows], np.searchsorted(cols, y[rows])).predict_log_proba(feat[b])
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        al = GATE_ALPHA[name]
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], log_softmax((1 - al) * (sub - mass) + al * spec, axis=1) + mass, sub)
    return out


def center(lp, gamma_of_n):
    out = lp.copy()
    for c in np.unique(CL):
        idx = np.where(CL == c)[0]
        if 2 <= len(idx) <= 18:
            out[idx] = lp[idx] - gamma_of_n(len(idx)) * lp[idx].mean(0)
    return out


def run(deb):
    L = [lsm(v10["ng_logits"], best_t(v10["ng_logits"])), lsm(v10["lora_logits"], best_t(v10["lora_logits"])), lsm(deb, best_t(deb))]
    return gate(L, 0.2 * L[0] + 0.6 * L[1] + 0.2 * L[2])


g10, g11 = run(v10["deb_logits"]), run(h4["oof"])
LP = {"v10 게이트 뒤": g10, "v11 게이트 뒤": g11,
      "v10 test 경로": sinkhorn_balance(center(g10, lambda n: 0.5)),
      "v11 test 경로": sinkhorn_balance(center(g11, lambda n: 0.5 + 0.5 * (n - 2) / 16))}
P = {k: v.argmax(1) for k, v in LP.items()}
print("전체 BA: " + " | ".join(f"{k} {bas(y, p):.4f}" for k, p in P.items()))


def pair_stats(k, a, b):
    p, lp = P[k], LP[k]
    ia, ib = L2I[a], L2I[b]
    ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
    ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
    m = np.isin(y, [ia, ib])
    auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
    return ab + ba_, ab, ba_, ra, rb, auc


for pair_kind in (("v10 게이트 뒤", "v11 게이트 뒤"), ("v10 test 경로", "v11 test 경로")):
    print(f"\n== {pair_kind[0]} → {pair_kind[1]}")
    print("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
    print("|---|---|---|---|---|---|")
    for a, b in PAIRS:
        s0, s1 = pair_stats(pair_kind[0], a, b), pair_stats(pair_kind[1], a, b)
        print(f"| {a} · {b} | {s0[0]} → {s1[0]} ({s1[0] - s0[0]:+d}) | {s0[1]}/{s0[2]} → {s1[1]}/{s1[2]} | {s0[3]:.3f} → {s1[3]:.3f} | "
              f"{s0[4]:.3f} → {s1[4]:.3f} | {s0[5]:.3f} → {s1[5]:.3f} ({s1[5] - s0[5]:+.3f}) |")
    tot0 = sum(pair_stats(pair_kind[0], a, b)[0] for a, b in PAIRS)
    tot1 = sum(pair_stats(pair_kind[1], a, b)[0] for a, b in PAIRS)
    wrong0, wrong1 = int((P[pair_kind[0]] != y).sum()), int((P[pair_kind[1]] != y).sum())
    print(f"쌍 8개 상호 오답 합 {tot0} → {tot1} | 전체 오답 {wrong0} → {wrong1}")

print("\n== 라벨별 recall (v10 게이트 뒤 → v11 게이트 뒤 → v11 test 경로)")
for i, l in enumerate(LABELS):
    r = [(P[k][y == i] == i).mean() for k in ("v10 게이트 뒤", "v11 게이트 뒤", "v11 test 경로")]
    print(f"  {l:24s} {r[0]:.3f} → {r[1]:.3f} → {r[2]:.3f}")
