# S2 기준 숫자 (v14-H15 design.md 2.2절): fold 0 P0 기준과 "w 0.1 섞기 고침/망침" 대조 숫자.
# 섞기는 h8_eval.py와 같은 식: MIX = 0.9 · V11.blend(W_BASE) + 0.1 · lsm(z / T), T = best_t(전체 OOF), 게이트 특화 LR은 V11 것.
# (a) fold0만: fold 0 행만 MIX, 나머지 V11 → gate → Sinkhorn(2,699행) → fold 0 행에서 V11 SK와 비교.
# (b) 전체: 모든 행 MIX → 같은 계산 → 전체 행·fold 0 행 고침/망침, 전체 SK BA Δ.
import sys, numpy as np
sys.path.insert(0, "analysis_v12/H1_blend_w")
from h1lib import Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas, best_t, lsm
D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
BL = b.blend(W_BASE)
sk = sinkhorn_balance(b.gate(BL)).argmax(1)
f0 = fold == 0
print("V11 SK BA", round(bas(y, sk), 4), "| fold 0 rows", int(f0.sum()), "SK wrong", int((sk[f0] != y[f0]).sum()),
      "fold0 SK BA", round(bas(y[f0], sk[f0]), 4))
v4 = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)
se = np.load("out/v14/H1/se_oof.npz", allow_pickle=True)
kn = np.load("out/v14/H8/knn/ntl_knn_v14h8_oof.npz", allow_pickle=True)
s1h = np.load("out/v14/H8/knn/ntl_s1h_v14h8_oof.npz", allow_pickle=True)
for z in (se, kn, s1h):
    assert (z["ids"] == D["ids"]).all()
ADD = {"D10 v4 4B": v4["lora_oof"], "NG10 v11 n-gram": D["ng"], "SES v14-H1": se["M_SES"],
       "KNN v14-H8": kn["oof"], "S1H v14-H8": s1h["oof"]}
def fb(p, rows):
    ch = rows & (p != sk)
    return int(ch.sum()), int((ch & (p == y)).sum()), int((ch & (sk == y)).sum())
print(f"{'arm':18s} T  | single: fold0 BA, SKfix(of 200), dis_ng | (a) fold0-only mix: fold0 SK BA Δ, changed/fix/break | (b) all-rows mix: SK BA Δ, all changed/fix/break, fold0 changed/fix/break")
for k, z in ADD.items():
    z = z.astype(float); T = best_t(z, y); L = lsm(z, T); p1 = L.argmax(1)
    w0 = f0 & (sk != y)
    s_ba = bas(y[f0], p1[f0]); s_fix = int((w0 & (p1 == y)).sum()); dng = (p1[f0] != D["ng"][f0].argmax(1)).mean()
    mixall = 0.9 * BL + 0.1 * L
    mix0 = np.where(f0[:, None], mixall, BL)
    pa = sinkhorn_balance(b.gate(mix0)).argmax(1)
    pb = sinkhorn_balance(b.gate(mixall)).argmax(1)
    print(f"{k:18s} {T:<4} | {s_ba:.4f} {s_fix:3d} {dng:.4f} | {bas(y[f0], pa[f0]) - bas(y[f0], sk[f0]):+.4f} {fb(pa, f0)} | "
          f"{bas(y, pb) - bas(y, sk):+.4f} {fb(pb, np.ones_like(f0))} {fb(pb, f0)}")
