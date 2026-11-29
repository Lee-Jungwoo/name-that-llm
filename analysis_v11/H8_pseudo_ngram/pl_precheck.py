"""H8 설계 전 예비 확인 (S2): v10 OOF 게이트 뒤 확률로 가짜 라벨을 고르면 몇 행·몇 라벨·얼마나 맞는가.

판정에 쓰지 않습니다. τ·상한을 실험 전에 정하려고 가짜 라벨 쪽 숫자만 봅니다(n-gram 재학습 결과는 보지 않음).
게이트 뒤 점수는 ngram_source_balance_eval.py의 gated()와 같은 계산입니다(v10 커널 n-gram OOF = oof_v10.npz ng_logits).

사용: .venv/bin/python -I -W ignore analysis_v11/H8_pseudo_ngram/pl_precheck.py > analysis_v11/H8_pseudo_ngram/logs/pl_precheck.log
"""
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)

v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold, prompt = v4["y"], v4["fold"], v4["prompt_id"]
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert (z["y"] == y).all()


def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s):
    return GRID[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in GRID]))]


def gated(ng):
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


def select(conf, pred, idx, tau, cap_frac):
    """idx 행 중 conf >= tau, 예측 라벨마다 최대 floor(cap_frac * len(idx) / 18)개(conf 높은 순)."""
    cand = idx[conf[idx] >= tau]
    if cap_frac is None:
        return cand
    cap = int(np.floor(cap_frac * len(idx) / 18))
    keep = []
    for c in range(18):
        r = cand[pred[cand] == c]
        keep.append(r[np.argsort(-conf[r], kind="stable")][:cap])
    return np.sort(np.concatenate(keep))


blend, G = gated(z["ng_logits"])
pred = G.argmax(1)
conf = softmax(G, axis=1).max(1)  # 게이트 뒤 점수를 다시 정규화한 1순위 확률
print(f"v10 게이트 뒤 OOF BA {bas(y, pred):.4f}, 정확도 {(pred == y).mean():.4f}")
print(f"conf 분포: 평균 {conf.mean():.3f}, 분위 25/50/75/90% {np.percentile(conf, [25, 50, 75, 90]).round(3).tolist()}")
print()
print("τ    상한     | 행 수(비율)   정확도  | 덮인 라벨 | 라벨별 행 수 최소/최대 | fold별 행 수 | fold별 정확도 | 같은 프롬프트에서 같은 라벨 중복 행")
for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
    for cap in (None, 0.5):
        sel = np.concatenate([select(conf, pred, b, tau, cap) for _, b in folds])
        cnt = np.bincount(pred[sel], minlength=18)
        dup = 0
        for p in np.unique(prompt[sel]):
            r = sel[prompt[sel] == p]
            dup += len(r) - len(np.unique(pred[r]))
        fa = [(pred[s] == y[s]).mean() for s in (select(conf, pred, b, tau, cap) for _, b in folds)]
        fn = [len(select(conf, pred, b, tau, cap)) for _, b in folds]
        print(f"{tau:<4} {str(cap):7s} | {len(sel):5d} ({len(sel) / len(y):.3f}) {(pred[sel] == y[sel]).mean():.3f} | "
              f"{(cnt > 0).sum():2d}        | {cnt.min():3d} / {cnt.max():3d}            | {fn} | "
              f"{np.round(fa, 3).tolist()} | {dup}")
print()
tau, cap = 0.7, 0.5
sel = np.concatenate([select(conf, pred, b, tau, cap) for _, b in folds])
cnt = np.bincount(pred[sel], minlength=18)
acc = [(y[sel][pred[sel] == c] == c).mean() if cnt[c] else float("nan") for c in range(18)]
print(f"τ {tau}, 상한 {cap}: 예측 라벨별 가짜 행 수 / 정확도")
for c in range(18):
    print(f"  {LABELS[c]:24s} {cnt[c]:4d}  {acc[c]:.3f}")
print(f"프롬프트당 가짜 행 수: 평균 {np.bincount(np.unique(prompt, return_inverse=True)[1][sel], minlength=150).mean():.2f}, "
      f"최대 {np.bincount(np.unique(prompt, return_inverse=True)[1][sel], minlength=150).max()}")
print("### pl_precheck 끝")
