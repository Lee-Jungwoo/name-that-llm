# S2 기준 숫자 (design.md 2장·3.4절): 목표 4쌍마다 V11 게이트 뒤 G의 1·2순위 = 쌍인 지문(적용 집합 A),
# 그중 정답이 쌍 안인 지문(S), V11 쌍 안 정확도·쌍 AUC, 참고 분기(DeBERTa H4, v4 4B, v9 4B, n-gram)의 같은 값.
# 참고: SK 1·2순위 기준 집합 크기. h1lib는 import만 합니다.
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "analysis_v12/H1_blend_w")
from h1lib import LABELS, Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas, lsm, best_t  # noqa: E402

D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
G = b.gate(b.blend(W_BASE))
SK = sinkhorn_balance(G)
print("V11 게이트 뒤 BA", round(bas(y, G.argmax(1)), 4), "SK BA", round(bas(y, SK.argmax(1)), 4))
v4 = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)
BR = {"DeBERTa H4": deb, "v4 4B": v4["lora_oof"], "v9 4B": D["lora"], "n-gram v8": D["ng"]}
L = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash")]


def top2(S):
    o = np.argsort(-S, 1)[:, :2]
    return np.sort(o, 1)


t2G, t2S = top2(G), top2(SK)
covered = np.zeros(len(y), bool)
for a_, b_ in PAIRS:
    a, bb = L[a_], L[b_]
    key = np.sort([a, bb])
    A = (t2G == key).all(1)
    AS = (t2S == key).all(1)
    inpair = np.isin(y, [a, bb])
    S = A & inpair
    covered |= A
    d = G[:, a] - G[:, bb]
    ya = (y == a)
    acc = lambda dd, m: float(((dd[m] > 0) == ya[m]).mean())
    sk_wrong = (SK.argmax(1) != y)
    print(f"\n== {a_} · {b_}")
    print(f"  적용 집합 A(게이트 뒤 G 1·2순위 = 쌍) {A.sum()}행, 그중 정답이 쌍 안 S {S.sum()}행 "
          f"(정답 a {int((S & ya).sum())} / b {int((S & (y == bb)).sum())}), 정답이 쌍 밖 {int((A & ~inpair).sum())}행 | "
          f"참고 SK 1·2순위 = 쌍 {AS.sum()}행, 그중 정답 쌍 안 {int((AS & inpair).sum())}행 | A ∩ AS {int((A & AS).sum())}")
    print(f"  fold별 S 행 수 " + " ".join(str(int((S & (fold == k)).sum())) for k in range(5)))
    print(f"  S에서 V11 SK 오답 {int((S & sk_wrong).sum())}행, 그중 SK 1순위가 쌍 안 {int((S & sk_wrong & np.isin(SK.argmax(1), [a, bb])).sum())}행")
    print(f"  V11 게이트 뒤 쌍 안 정확도(S, sign(G_a − G_b)) {acc(d, S):.4f} | 쌍 AUC(정답 쌍 안 {inpair.sum()}행, G_a − G_b) "
          f"{roc_auc_score(ya[inpair], d[inpair]):.4f} | 쌍 AUC(S) {roc_auc_score(ya[S], d[S]):.4f}")
    dS = SK[:, a] - SK[:, bb]
    print(f"  V11 SK 쌍 안 정확도(S) {acc(dS, S):.4f}")
    for k_, z in BR.items():
        dz = z[:, a] - z[:, bb]
        print(f"  {k_:11s} 쌍 안 정확도(S) {acc(dz, S):.4f} | 쌍 AUC(정답 쌍 안) {roc_auc_score(ya[inpair], dz[inpair]):.4f} | "
              f"쌍 AUC(S) {roc_auc_score(ya[S], dz[S]):.4f}")
print(f"\n네 쌍 적용 집합 합집합 {covered.sum()}행 / {len(y)} ({covered.mean():.3f})")


# ---- 대조 분기를 β = 0.5로 섞었을 때 (설계 2장 '대조 수준', 판정 아님) ----
from scipy.special import expit, logit as _lg  # noqa: E402

TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)


def pair_T(z, m, ya):
    """이진 log-odds z의 온도: 정답 쌍 안 행 m에서 이진 NLL 최소 (best_t 격자)."""
    nll = [-np.mean(np.where(ya[m], np.log(expit(z[m] / t) + 1e-12), np.log(expit(-z[m] / t) + 1e-12))) for t in TGRID]
    return TGRID[int(np.argmin(nll))]


def redistribute(G, zmap, beta):
    """design 3.2절: 행의 G 1·2순위가 목표 쌍이면 그 쌍 질량 M은 두고 log-odds만 (1−β)·d + β·z/T로."""
    out = G.copy()
    t2 = top2(G)
    for (a, bb), (z, T) in zmap.items():
        A = (t2 == np.sort([a, bb])).all(1)
        M = np.logaddexp(G[A, a], G[A, bb])
        d = (1 - beta) * (G[A, a] - G[A, bb]) + beta * z[A] / T
        out[A, a] = M + np.log(expit(d))
        out[A, bb] = M + np.log(expit(-d))
    return out


print("\n== 대조: 다른 분기의 쌍 로짓 차를 β = 0.5로 섞기 (게이트 뒤, Sinkhorn 앞)")
for name, Z in (("v4 4B", v4["lora_oof"]), ("DeBERTa H4", deb)):
    zmap = {}
    for a_, b_ in PAIRS:
        a, bb = L[a_], L[b_]
        inpair = np.isin(y, [a, bb]); ya = y == a
        z = Z[:, a] - Z[:, bb]
        T = pair_T(z, inpair, ya)
        zmap[(a, bb)] = (z, T)
        S = (t2G == np.sort([a, bb])).all(1) & inpair
        dm = 0.5 * (G[:, a] - G[:, bb]) + 0.5 * z / T
        print(f"  {name:10s} {a_}·{b_}: T {T} | 섞은 쌍 안 정확도(S) {float(((dm[S] > 0) == ya[S]).mean()):.4f} | "
              f"섞은 쌍 AUC(정답 쌍 안) {roc_auc_score(ya[inpair], dm[inpair]):.4f}")
    for sub, keys in (("gemini 쌍만", [(L[PAIRS[0][0]], L[PAIRS[0][1]])]), ("4쌍", list(zmap))):
        G2_ = redistribute(G, {k: zmap[k] for k in keys}, 0.5)
        print(f"  {name:10s} {sub}: 게이트 뒤 BA {bas(y, G2_.argmax(1)):.4f} (V11 {bas(y, G.argmax(1)):.4f}) | "
              f"SK BA {bas(y, sinkhorn_balance(G2_).argmax(1)):.4f} (V11 {bas(y, SK.argmax(1)):.4f})")
    # 0 섞기 점검
    assert np.abs(redistribute(G, zmap, 0.0) - G).max() < 1e-9
print("β = 0 재분배 = V11 G (최대 차이 < 1e-9) 확인")
