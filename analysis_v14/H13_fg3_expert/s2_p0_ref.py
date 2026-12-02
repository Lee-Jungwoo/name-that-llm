# S2 기준 숫자 (design.md 2장·4장): 3라벨 T3 = {claude-fable-5, glm-5.3, glm-5.3-flash}.
# V11 게이트 뒤 G·SK의 3라벨 안 정확도, 세 라벨 안 오답 W, 적용 집합 후보 크기, 참고 분기(v4 4B, v9 4B, DeBERTa H4, n-gram)의
# 같은 값, 대조(D4T: v4 4B 3칸 로짓을 전문가 자리에 β 0.5로 섞기). h1lib는 import만 합니다.
import sys
import numpy as np
from scipy.special import log_softmax, logsumexp

sys.path.insert(0, "analysis_v12/H1_blend_w")
from h1lib import LABELS, Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas  # noqa: E402

TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
L = {l: i for i, l in enumerate(LABELS)}
T3 = np.array([L["claude-fable-5"], L["glm-5.3"], L["glm-5.3-flash"]])
BETA = 0.5

D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
G = b.gate(b.blend(W_BASE))
SK = sinkhorn_balance(G)
pG, pS = G.argmax(1), SK.argmax(1)
print(f"V11 게이트 뒤 BA {bas(y, pG):.4f} | SK BA {bas(y, pS):.4f}")
v4 = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)
BR = {"v4 4B": v4["lora_oof"], "v9 4B": D["lora"], "DeBERTa H4": deb, "n-gram v8": D["ng"]}

inT = np.isin(y, T3)                         # 정답이 세 라벨 (450행)
y3 = np.searchsorted(T3, y) if False else np.array([list(T3).index(v) if v in T3 else -1 for v in y])
def acc3(S, m):  # 세 라벨만 놓고 argmax (3라벨 안 정확도)
    return float((S[m][:, T3].argmax(1) == y3[m]).mean())

print(f"\n정답이 세 라벨인 행 {inT.sum()} (fold별 " + " ".join(str(int((inT & (fold == k)).sum())) for k in range(5)) + ")")
for nm, S, p in (("게이트 뒤 G", G, pG), ("SK", SK, pS)):
    print(f"  V11 {nm}: 3라벨 안 정확도(450행) {acc3(S, inT):.4f} | fold별 " +
          " ".join(f"{acc3(S, inT & (fold == k)):.4f}" for k in range(5)) +
          f" | recall " + " ".join(f"{LABELS[t]} {float((p[y == t] == t).mean()):.3f}" for t in T3))
W = inT & np.isin(pS, T3) & (pS != y)        # 세 라벨 안 오답 (SK)
Wout = inT & ~np.isin(pS, T3)                # 정답 세 라벨인데 SK가 밖으로
Wg = inT & np.isin(pG, T3) & (pG != y)
print(f"  V11 SK 오답 중 세 라벨 안(W) {W.sum()} (fold별 " + " ".join(str(int((W & (fold == k)).sum())) for k in range(5)) +
      f") | 세 라벨 밖으로 틀림 {Wout.sum()} | 게이트 뒤 기준 세 라벨 안 오답 {Wg.sum()}")
print(f"  W 중 3라벨만 놓고도 V11 SK가 틀림 {int((SK[W][:, T3].argmax(1) != y3[W]).sum())}")

print("\n== 참고 분기 (OOF 로짓 세 칸만 argmax)")
for k_, Z in BR.items():
    fixW = float((Z[W][:, T3].argmax(1) == y3[W]).mean())
    both = float(((Z[inT][:, T3].argmax(1) != y3[inT]) & (SK[inT][:, T3].argmax(1) != y3[inT])).sum())
    errZ = float((Z[inT][:, T3].argmax(1) != y3[inT]).sum()); errV = float((SK[inT][:, T3].argmax(1) != y3[inT]).sum())
    print(f"  {k_:11s} 3라벨 안 정확도(450) {acc3(Z, inT):.4f} | fold 0 {acc3(Z, inT & (fold == 0)):.4f} | "
          f"W 중 정답 {int(round(fixW * W.sum()))}/{W.sum()} ({fixW:.4f}) | 3라벨 오답 겹침: 둘 다 틀림 {int(both)}, "
          f"분기 오답 {int(errZ)}, V11 SK 3칸 오답 {int(errV)}, 겹침 비율 both/V11 {both / errV:.4f}")

# 적용 집합 후보
top = np.argsort(-G, 1)
A1 = np.isin(top[:, 0], T3)
A2 = A1 & np.isin(top[:, 1], T3)
for nm, A in (("A1 (G 1순위 ∈ T3)", A1), ("A2 (G 1·2순위 ∈ T3)", A2)):
    print(f"\n{nm}: {A.sum()}행, 정답 세 라벨 {int((A & inT).sum())}, W 포함 {int((A & W).sum())}/{W.sum()}, "
          f"정답 밖 {int((A & ~inT).sum())}")


def temp3(Z, m):
    nll = [-np.mean(log_softmax(Z[m][:, T3] / t, 1)[np.arange(m.sum()), y3[m]]) for t in TGRID]
    return TGRID[int(np.argmin(nll))]


def redistribute3(G, Z3, T, beta, A):
    """세 라벨 질량 M = logsumexp(G_T3)은 두고 세 라벨 안 분포만 log 공간에서 (1−β)·r + β·log softmax(z/T)로 섞어 다시 정규화."""
    out = G.copy()
    g = G[A][:, T3]
    M = logsumexp(g, 1, keepdims=True)
    mix = (1 - beta) * (g - M) + beta * log_softmax(Z3[A] / T, 1)
    out[np.ix_(np.where(A)[0], T3)] = M + log_softmax(mix, 1)
    return out


out15 = ~inT
def rec_out(p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(18) if c not in T3]))


print(f"\nV11 세 라벨 밖 15개 라벨 SK recall 평균 {rec_out(pS):.4f}")
print("\n== 대조: 다른 분기의 세 칸 로짓을 전문가 자리에 β 0.5로 (게이트 뒤, Sinkhorn 앞)")
for k_, Z in (("v4 4B (D4T)", v4["lora_oof"]), ("DeBERTa H4", deb), ("v9 4B", D["lora"])):
    T = temp3(Z, inT)
    Z3 = Z[:, T3]
    for nm, A in (("A1", A1), ("A2", A2)):
        G2 = redistribute3(G, Z3, T, BETA, A)
        S2 = sinkhorn_balance(G2)
        p2 = S2.argmax(1)
        fixed = int((W & (p2 == y)).sum()); broke = int((inT & (pS == y) & (p2 != y)).sum())
        print(f"  {k_:12s} {nm}: T {T} | 게이트 뒤 BA {bas(y, G2.argmax(1)):.4f} | SK BA {bas(y, p2):.4f} (Δ {bas(y, p2) - bas(y, pS):+.4f}) | "
              f"섞은 3라벨 안 정확도 G {acc3(G2, inT):.4f} SK {acc3(S2, inT):.4f} | W 고침 {fixed}/{W.sum()}, 세 라벨 망침 {broke} | "
              f"밖 15 recall {rec_out(p2):.4f}")
    assert np.abs(redistribute3(G, Z3, T, 0.0, A1) - G).max() < 1e-9
print("β = 0 재분배 = V11 G (최대 차이 < 1e-9) 확인")


# ---- 추가 (S1 요청, P0-4·P0-5 기준): 세 라벨 안 오답 겹침 (정답 세 라벨 449행, 세 칸 argmax) ----
# 겹침(X vs R) = X와 R이 둘 다 틀린 행 수 / R이 틀린 행 수. 작을수록 X가 R의 오답을 덜 따라 함.
print("\n== 세 라벨 안 오답 겹침 (둘 다 틀림 / 기준 R 오답), 정답 세 라벨 449행, 세 칸 argmax")
REF = {"V11 G (블렌드 게이트 뒤)": G, "V11 SK": SK, "v9 4B (v11 안 LoRA)": D["lora"]}
CAND = {"v4 4B": v4["lora_oof"], "DeBERTa H4": deb, "n-gram v8": D["ng"], "v9 4B": D["lora"]}
wrong = lambda Z: Z[inT][:, T3].argmax(1) != y3[inT]
for rn, R in REF.items():
    wr = wrong(R)
    print(f"  기준 {rn}: 오답 {int(wr.sum())}행")
    for cn, Z in CAND.items():
        wz = wrong(Z)
        if cn == "v9 4B" and rn.startswith("v9"):
            continue
        print(f"    {cn:11s} 둘 다 틀림 {int((wz & wr).sum())} / {int(wr.sum())} = {(wz & wr).sum() / wr.sum():.4f} | "
              f"자기 오답 {int(wz.sum())}")
