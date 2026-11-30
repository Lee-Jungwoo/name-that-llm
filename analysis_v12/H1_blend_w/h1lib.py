"""실험 12-H1 공통 함수 (design.md 4.1). h1_eval.py와 sim_h1.py가 함께 씁니다.

analysis_v11/H4_deb_stage1_ep2/h4_eval.py의 함수(lsm, best_t, sinkhorn_balance, gate, nested)를 옮겨 쓴 것입니다.
h4_eval.py는 import하면 맨 위에서 실행되므로 import하지 않고 고치지도 않습니다.
바뀐 점은 블렌드 가중치를 인자로 받는 것과, 게이트의 회사별 특화 LR(가중치와 무관, 분기 log 확률만 씀)을
분기 묶음마다 한 번만 학습해 두고 여러 가중치에 다시 쓰는 것뿐입니다. 행별 계산은 h4_eval.py의 gate()와 같습니다.
"""
import itertools
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA, GATE_C = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0), 1.0
W_BASE = dict(lora=0.6, deb=0.2, ng=0.2)   # v11 (CFG blend3)
W_A1 = dict(lora=0.4, deb=0.3, ng=0.3)     # 판정군 A1
GRID = [dict(lora=a / 10, deb=b / 10, ng=round(1 - a / 10 - b / 10, 1))
        for a, b in itertools.product(range(11), repeat=2) if a + b <= 10]
DEB_PATHS = {"H4": ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz", "C0": ROOT / "out/v11/H4/c0/ntl_deb_v11c0_oof.npz"}


def fmt(w):
    return f"lora {w['lora']:.1f} / deb {w['deb']:.1f} / ng {abs(w['ng']):.1f}"


def same_w(a, b):
    return all(abs(a[k] - b[k]) < 1e-9 for k in ("lora", "deb", "ng"))


def load_base():
    """y, fold, prompt_id (analysis_v4/oof_v4.npz), n-gram·LoRA·v10 DeBERTa 로짓 (analysis_v10/oof_v10.npz)."""
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    y, fold, pid = v4["y"], v4["fold"], v4["prompt_id"]
    assert list(v4["labels"]) == LABELS
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    assert (v10["y"] == y).all()
    return dict(y=y, fold=fold, pid=pid, folds=[(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)],
                ng=v10["ng_logits"], lora=v10["lora_logits"], deb_v10=v10["deb_logits"], ids=v10["ids"])


def load_deb(path, D):
    z = np.load(path)
    assert (z["ids"] == D["ids"]).all(), f"{path}: 행 순서가 v10 OOF와 다릅니다."
    if "y" in z.files:
        assert (z["y"] == D["y"]).all()
    if "fold" in z.files:
        assert (z["fold"] == D["fold"]).all(), f"{path}: fold가 Kaggle 커널 분할과 다릅니다."
    return z["oof"] if "oof" in z.files else z["deb_logits"]


def lsm(x, t=1.0):
    x = x / t
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def best_t(s, y, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3), lsm_fn=lsm):
    return grid[int(np.argmin([-lsm_fn(s, t)[np.arange(len(y)), y].mean() for t in grid]))]


def sinkhorn_balance(lp, rho=0.35, n_iter=10, damping=0.5):
    def softmax(v):
        v = v - v.max(1, keepdims=True)
        e = np.exp(v)
        return e / e.sum(1, keepdims=True)
    target = (1 - rho) * softmax(lp).mean(0) + rho / lp.shape[1]
    bias = np.zeros(lp.shape[1])
    for _ in range(n_iter):
        bias += damping * (np.log(target) - np.log(softmax(lp + bias).mean(0)))
    return lp + bias


class Blend:
    """DeBERTa 하나에 대한 3분기 블렌드와 회사 게이트 (h4_eval.py evaluate()·gate()와 같은 계산)."""

    def __init__(self, ng, lora, deb, y, folds, lsm_fn=lsm):
        """lsm_fn: 기본은 h4_eval.py·노트북과 같은 lsm(최댓값을 빼고 exp 합의 log).
        sim_h1.py는 H1 common.py load_oof()와 같은 _lsm(logsumexp)을 넘깁니다. LoRA·DeBERTa 로짓이 float32라 두 식은
        1e-6 정도 다르고, v10 게이트 뒤 argmax가 지문 1개 달라집니다(0.6383 vs 0.6387). R6은 같은 _lsm에서 게이트를 비교합니다."""
        self.y, self.folds = y, folds
        self.T = {"ng": best_t(ng, y, lsm_fn=lsm_fn), "lora": best_t(lora, y, lsm_fn=lsm_fn), "deb": best_t(deb, y, lsm_fn=lsm_fn)}
        self.L = {"ng": lsm_fn(ng, self.T["ng"]), "lora": lsm_fn(lora, self.T["lora"]), "deb": lsm_fn(deb, self.T["deb"])}
        lps = [self.L["ng"], self.L["lora"], self.L["deb"]]
        # 회사별 특화 LR (fold 밖 학습): h4_eval.py gate()의 spec 계산 그대로. 가중치와 무관하므로 한 번만 학습
        self.spec = {}
        for name, cols in FAMILIES.items():
            feat = np.hstack([lp[:, cols] for lp in lps])
            spec = np.zeros((len(y), len(cols)))
            for a, b in folds:
                rows = a[np.isin(y[a], cols)]
                m = LogisticRegression(C=GATE_C, max_iter=3000).fit(feat[rows], np.searchsorted(cols, y[rows]))
                spec[b] = m.predict_log_proba(feat[b])
            self.spec[name] = spec

    def blend(self, w):
        return sum(w[k] * self.L[k] for k in w if w[k])

    def gate(self, blend_lp):
        """h4_eval.py gate()와 같은 행별 계산 (회사 순서 gpt, gemini, claude, glm; 앞 회사 적용 뒤의 argmax로 다음 회사 판정)."""
        out = blend_lp.copy()
        for name, cols in FAMILIES.items():
            spec = self.spec[name]
            sub = out[:, cols]
            mass = logsumexp(sub, axis=1, keepdims=True)
            al = GATE_ALPHA[name]
            out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None],
                                    log_softmax((1 - al) * (sub - mass) + al * spec, axis=1) + mass, sub)
        return out

    def nested(self, by="blend"):
        """fold k를 뺀 4개 fold에서 BA가 가장 높은 조합(GRID 66개)을 fold k에 적용.
        by="blend": h4_eval.py evaluate()와 같음(게이트 전 블렌드 BA로 고르고, 고른 블렌드 log 확률을 이어 붙인 뒤 게이트).
        by="gate": 참고 줄(게이트 뒤 BA로 고름). 게이트는 행별 계산이라 이어 붙인 뒤 게이트 = 고른 조합의 게이트 뒤 행.
        반환: picks(fold별 GRID 번호), 이어 붙인 블렌드 log 확률."""
        y = self.y
        if by == "blend":
            preds = np.stack([self.blend(w).argmax(1) for w in GRID])
        else:
            preds = np.stack([self.gate(self.blend(w)).argmax(1) for w in GRID])
        picks, nested_lp = [], np.zeros((len(y), len(LABELS)))
        for a, b in self.folds:
            i = int(np.argmax([bas(y[a], p[a]) for p in preds]))
            nested_lp[b] = self.blend(GRID[i])[b]
            picks.append(i)
        return picks, nested_lp
