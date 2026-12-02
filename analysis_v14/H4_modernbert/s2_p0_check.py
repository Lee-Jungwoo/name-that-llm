# S2 P0 점검: design.md 3.4절 P0-1~5 (v14-H4)를 out/v14/H4/p0/ntl_mbert_v14h4p0_oof_fold0.npz로 계산 (h1lib V11 SK 기준).
import sys, numpy as np
sys.path.insert(0, "analysis_v12/H1_blend_w")
from h1lib import Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas
D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
sk = sinkhorn_balance(b.gate(b.blend(W_BASE))).argmax(1)
z = np.load("out/v14/H4/p0/ntl_mbert_v14h4p0_oof_fold0.npz"); print(z.files)
idx = z["idx"]; m = np.zeros(len(y), bool); m[idx] = True
assert (m == (fold == 0)).all() and (z["y"] == y[idx]).all() and (z["ids"].astype(str) == D["ids"][idx].astype(str)).all()
pc = z["oof"].argmax(1)
print("P0-1 BA", round(bas(y[idx], pc), 4), ">= 0.4926")
print("P0-2 dis v9", round((pc != D["lora"][idx].argmax(1)).mean(), 4), ">= 0.3167")
w = sk[idx] != y[idx]; print("P0-3 SKwrong", int(w.sum()), "fixed", int((w & (pc == y[idx])).sum()), ">= 40")
print("P0-4 dis ng", round((pc != D["ng"][idx].argmax(1)).mean(), 4), ">= 0.40")
print("P0-5 dis deb", round((pc != deb[idx].argmax(1)).mean(), 4), ">= 0.4278")
