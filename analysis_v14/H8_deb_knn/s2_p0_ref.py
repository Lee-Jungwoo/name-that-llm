# S2 P0 기준 숫자 (v14-H8 design.md 3.4절): fold 0, V11 SK 오답 200개, 재학습 잡음 불일치율(C0 vs H4, v10 vs H4).
import sys, numpy as np
sys.path.insert(0, "analysis_v12/H1_blend_w")
from h1lib import Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas
from sklearn.metrics import roc_auc_score
D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D); c0 = load_deb(DEB_PATHS["C0"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
sk = sinkhorn_balance(b.gate(b.blend(W_BASE))).argmax(1)
print("V11 SK BA", round(bas(y, sk), 4))
v4 = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)
br = {"v4 4B": v4["lora_oof"], "v9 4B": D["lora"], "DeBERTa H4": deb, "DeBERTa C0": c0,
      "DeBERTa v10": D["deb_v10"], "n-gram v8": D["ng"]}
idx = np.where(fold == 0)[0]; w = sk[idx] != y[idx]
print("fold 0 rows", len(idx), "SK wrong", int(w.sum()))
from h1lib import LABELS
L = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3")]
def lsm(z):
    z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
for k, z in br.items():
    p = z[idx].argmax(1); lp = lsm(z[idx].astype(float)); yy = y[idx]
    aucs = []
    for a, c in PAIRS:
        m = (yy == L[a]) | (yy == L[c])
        aucs.append(roc_auc_score(yy[m] == L[a], lp[m, L[a]] - lp[m, L[c]]))
    print(f"{k:12s} BA {bas(yy, p):.4f} dis_v9 {(p != D['lora'][idx].argmax(1)).mean():.4f} "
          f"dis_ng {(p != D['ng'][idx].argmax(1)).mean():.4f} dis_deb {(p != deb[idx].argmax(1)).mean():.4f} "
          f"SKfix {int((w & (p == yy)).sum())} AUC4 " + " ".join(f"{a:.3f}" for a in aucs))
# 전체 2,699행 C0 vs H4 불일치 (참고)
print("all rows dis C0 vs H4", round((c0.argmax(1) != deb.argmax(1)).mean(), 4),
      "v10 vs H4", round((D["deb_v10"].argmax(1) != deb.argmax(1)).mean(), 4))
