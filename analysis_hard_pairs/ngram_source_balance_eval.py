"""08_hard_pairs.md 5.5절 실험의 평가: n-gram 분기의 풀 표본에서 claude-fable-5 · glm-5.3 · glm-5.3-flash만
출처 균형 표본으로 바꾸면(pool_oof.py의 n5000src_bal) 기준선(n5000_bal = v8 n-gram)보다 나아지는가.

입력
  - out/pool/ngram_oof_n5000_bal.npz, out/pool/ngram_oof_n5000src_bal.npz (pool_oof.py fit 결과, 키 oof_ng)
  - analysis_v10/oof_v10.npz (v10 커널의 세 분기 OOF. LoRA v9 + DeBERTa v10 + 커널의 n-gram)
  - analysis_v4/oof_v4.npz (fold, prompt_id)
계산
  1. n-gram 단독: OOF BA, 세 라벨 recall과 예측 수, 세 라벨끼리의 쌍 AUC
  2. v10 블렌드(lora 0.6 / deb 0.2 / ng 0.2, 온도는 분기마다 OOF NLL로) + 회사 게이트에서 n-gram OOF만 바꿨을 때의 BA,
     세 라벨 recall, 세 라벨 안 BA 손실
  3. 차이는 프롬프트 150개 단위 paired bootstrap 1,000회 [95% 구간]

사용: python -I -W ignore analysis_hard_pairs/ngram_source_balance_eval.py > analysis_hard_pairs/logs/ngram_source_balance_eval.log
"""
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
IX = {l: i for i, l in enumerate(LABELS)}
SRC = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]
CL = [IX[l] for l in SRC]
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)

v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold, prompt = v4["y"], v4["fold"], v4["prompt_id"]
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
N = np.bincount(y)
z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert (z["y"] == y).all()
OOF = {"커널 n-gram (v8)": z["ng_logits"]}
for name in ("n5000_bal", "n5000src_bal"):
    p = ROOT / "out/pool" / f"ngram_oof_{name}.npz"
    assert p.exists(), f"{p}가 없습니다. pool_oof.py fit {name}을 먼저 돌립니다."
    OOF[name] = np.load(p)["oof_ng"]
    assert OOF[name].shape == (len(y), 18)


def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s):
    return GRID[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in GRID]))]


def gated(ng):
    """v10 커널과 같은 블렌드 + 회사 게이트에서 n-gram 로짓만 바꿉니다."""
    L = {"ng": lsm(ng, best_t(ng))}
    for k in ("lora", "deb"):
        L[k] = lsm(z[f"{k}_logits"], best_t(z[f"{k}_logits"]))
    blend = sum(FIXED[k] * L[k] for k in FIXED)
    out = blend.copy()
    for name, cols in FAMILIES.items():
        feat = np.hstack([L[k][:, cols] for k in ("ng", "lora", "deb")])
        spec = np.zeros((len(y), len(cols)))
        for a, b in folds:
            r = a[np.isin(y[a], cols)]
            spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(
                feat[r], np.searchsorted(cols, y[r])).predict_log_proba(feat[b])
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
    return blend, out


def cluster_loss(p):
    C = np.zeros((18, 18), int)
    np.add.at(C, (y, p), 1)
    return sum(C[i, j] / N[i] for i in CL for j in CL if i != j) / 18


def pair_aucs(S):
    res = []
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = CL[i], CL[j]
            m = np.isin(y, [a, b])
            res.append(roc_auc_score((y[m] == a).astype(int), S[m][:, a] - S[m][:, b]))
    return res


def boot(pa, pb, n=1000, seed=0):
    """프롬프트 단위 paired bootstrap: BA(pb) − BA(pa)"""
    rng = np.random.default_rng(seed)
    ups = np.unique(prompt)
    rows = {u: np.where(prompt == u)[0] for u in ups}
    d = []
    for _ in range(n):
        idx = np.concatenate([rows[u] for u in rng.choice(ups, len(ups))])
        d.append(bas(y[idx], pb[idx]) - bas(y[idx], pa[idx]))
    d = np.array(d)
    return f"{bas(y, pb) - bas(y, pa):+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] P>0 {np.mean(d > 0):.2f}"


pair_names = [f"{SRC[i]} · {SRC[j]}" for i in range(3) for j in range(i + 1, 3)]
print("== 1. n-gram 단독 (argmax)")
print(f"  {'':22s} {'OOF BA':>7s} | " + " | ".join(f"{l} recall/예측 수" for l in SRC) + " | 쌍 AUC " + ", ".join(pair_names))
P_ng = {}
for name, S in OOF.items():
    p = S.argmax(1)
    P_ng[name] = p
    rec = " | ".join(f"{(p[y == c] == c).mean():.3f} / {(p == c).sum():3d}" for c in CL)
    print(f"  {name:22s} {bas(y, p):7.4f} | {rec} | " + ", ".join(f"{a:.3f}" for a in pair_aucs(S)))
print(f"  로컬 기준선과 커널 n-gram의 argmax가 다른 지문: {(P_ng['n5000_bal'] != P_ng['커널 n-gram (v8)']).sum()}개")
print(f"  출처 균형 − 기준선 (n-gram 단독 BA): {boot(P_ng['n5000_bal'], P_ng['n5000src_bal'])}")
print(f"  출처 균형 − 기준선 (세 라벨 평균 recall): "
      f"{np.mean([(P_ng['n5000src_bal'][y == c] == c).mean() - (P_ng['n5000_bal'][y == c] == c).mean() for c in CL]):+.4f}")

print("\n== 2. v10 블렌드 + 회사 게이트에서 n-gram OOF만 바꿈")
print(f"  {'':22s} {'블렌드':>7s} {'게이트 뒤':>8s} | 세 라벨 recall (게이트 뒤) | 세 라벨 안 BA 손실 | 최종 쌍 AUC " + ", ".join(pair_names))
P_fin = {}
for name, S in OOF.items():
    blend, out = gated(S)
    p = out.argmax(1)
    P_fin[name] = p
    rec = " / ".join(f"{(p[y == c] == c).mean():.3f}" for c in CL)
    print(f"  {name:22s} {bas(y, blend.argmax(1)):7.4f} {bas(y, p):8.4f} | {rec} | {cluster_loss(p):.4f} | "
          + ", ".join(f"{a:.3f}" for a in pair_aucs(out)), flush=True)
print(f"  출처 균형 − 기준선 (게이트 뒤 BA): {boot(P_fin['n5000_bal'], P_fin['n5000src_bal'])}")
changed = P_fin["n5000_bal"] != P_fin["n5000src_bal"]
print(f"  게이트 뒤 예측이 바뀐 지문 {changed.sum()}개 | 고침 {(changed & (P_fin['n5000src_bal'] == y)).sum()}, "
      f"망침 {(changed & (P_fin['n5000_bal'] == y)).sum()} | 바뀐 지문 중 정답이 세 라벨인 것 {np.isin(y[changed], CL).sum()}개")
print("  라벨별 recall 변화 (게이트 뒤, |변화| ≥ 0.01):")
for i in range(18):
    d = (P_fin["n5000src_bal"][y == i] == i).mean() - (P_fin["n5000_bal"][y == i] == i).mean()
    if abs(d) >= 0.01:
        print(f"    {LABELS[i]:24s} {d:+.3f}")
