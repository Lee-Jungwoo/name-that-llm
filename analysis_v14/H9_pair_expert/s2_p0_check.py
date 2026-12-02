# S2 P0 확인 계산 (design.md 4.4절, s2_p0_ref.py와 같은 정의). 입력 out/v14/H9/p0/ntl_pairexp_v14h9_gem_oof.npz
import sys, numpy as np
sys.path.insert(0, "analysis_v12/H1_blend_w")
from h1lib import Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas
from sklearn.metrics import roc_auc_score
from scipy.special import expit
D = load_base(); y = D["y"]; fold = D["fold"]
b = Blend(D["ng"], D["lora"], load_deb(DEB_PATHS["H4"], D), y, D["folds"]); G = b.gate(b.blend(W_BASE))
Z = np.load("out/v14/H9/p0/ntl_pairexp_v14h9_gem_oof.npz", allow_pickle=True)
assert (Z["y"] == y).all() and (Z["fold"] == fold).all()
a, bb = 7, 8
t2 = np.sort(np.argsort(-G, 1)[:, :2], 1); A = (t2 == [a, bb]).all(1)
inp = np.isin(y, [a, bb]); ya = y == a; S = A & inp
TG = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
def pT(z): return TG[int(np.argmin([-np.mean(np.where(ya[inp], np.log(expit(z[inp]/t)+1e-12), np.log(expit(-z[inp]/t)+1e-12))) for t in TG]))]
d = G[:, a] - G[:, bb]
print("A", A.sum(), "S", S.sum(), "V11 acc", ((d[S] > 0) == ya[S]).mean().round(4), "AUC", round(roc_auc_score(ya[inp], d[inp]), 4))
for k in ("z", "zs", "z_e1", "z_s1h"):
    z = Z[k].astype(float); assert np.isfinite(z).all(), k
    T = pT(z); dm = 0.5 * d + 0.5 * z / T
    acc_m = ((dm[S] > 0) == ya[S]); acc_z = ((z[S] > 0) == ya[S])
    G2 = G.copy(); M = np.logaddexp(G[A, a], G[A, bb]); G2[A, a] = M + np.log(expit(dm[A])); G2[A, bb] = M + np.log(expit(-dm[A]))
    print(f"{k:6s} T {T} | 섞은 acc(S) {acc_m.mean():.4f} ({acc_m.sum()}/{S.sum()}) | 섞은 AUC {roc_auc_score(ya[inp], dm[inp]):.4f} | "
          f"단독 AUC {roc_auc_score(ya[inp], z[inp]):.4f} | 단독 acc(S) {acc_z.mean():.4f} | gem만 게이트뒤 {bas(y, G2.argmax(1)):.4f} SK {bas(y, sinkhorn_balance(G2).argmax(1)):.4f}"
          + " | fold별 섞은 acc " + " ".join(f"{acc_m[fold[S]==f].mean():.3f}" for f in range(5)))
