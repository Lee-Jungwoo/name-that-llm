# S2 P0 기준 숫자 (v14-H6 design.md 2장·3.4절): analysis_v14/H4_modernbert/s2_p0_ref.py 복사 + 열 하나(vs v4 4B, 같은 표본 Qwen, 보고용).
import sys, numpy as np
sys.path.insert(0, "analysis_v12/H1_blend_w")
from h1lib import Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas
D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
sk = sinkhorn_balance(b.gate(b.blend(W_BASE))).argmax(1)
print("V11 SK BA", round(bas(y, sk), 4))
v4 = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)
assert (v4["y"] == y).all()
br = {"v4 4B": v4["lora_oof"], "v9 4B": D["lora"], "DeBERTa H4": deb, "n-gram v8": D["ng"]}
try:
    h6 = np.load("out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz"); br["v12-H6 8B"] = h6["oof"]
except Exception as e:
    print("8B 없음", e)
try:
    c = np.load("out/v14/H2/p0/ntl_canine_v14h2p0_oof_fold0.npz"); br_c = c
except Exception:
    br_c = None
idx = np.where(fold == 0)[0]; w = sk[idx] != y[idx]
print("fold 0 rows", len(idx), "SK wrong", int(w.sum()))
for k, z in br.items():
    p = z[idx].argmax(1)
    print(f"{k:12s} BA {bas(y[idx], p):.4f} dis_v9 {(p != D['lora'][idx].argmax(1)).mean():.4f} "
          f"dis_ng {(p != D['ng'][idx].argmax(1)).mean():.4f} dis_deb {(p != deb[idx].argmax(1)).mean():.4f} "
          f"dis_v4 {(p != v4['lora_oof'][idx].argmax(1)).mean():.4f} SKfix {int((w & (p == y[idx])).sum())}")
if br_c is not None:
    p = br_c["oof"].argmax(1); assert (br_c["idx"] == idx).all()
    print(f"{'CANINE P0':12s} BA {bas(y[idx], p):.4f} dis_v9 {(p != D['lora'][idx].argmax(1)).mean():.4f} "
          f"dis_ng {(p != D['ng'][idx].argmax(1)).mean():.4f} dis_deb {(p != deb[idx].argmax(1)).mean():.4f} "
          f"SKfix {int((w & (p == y[idx])).sum())}")
