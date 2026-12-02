"""실험 14-H16 S2 기준 계산 (design.md 2.2절). CPU, 학습 없음, 1분 안, 메모리 0.3GB 안.

계산 (모두 이미 있는 OOF로만, H16 결과와 무관):
  1. V11 게이트 뒤 G, SK. 목표 4쌍마다 적용 집합 A(G 1·2순위 = 쌍), S(A 중 정답 쌍 안), 정답 쌍 안 행(P),
     V11 쌍 안 정확도(S, sign(G_a − G_b)), V11 쌍 AUC(P).
  2. 쌍 점수 후보(v4 4B, n-gram v8, v9 4B, DeBERTa H4의 로짓 a − b) 단독: 쌍 안 정확도(S), 쌍 AUC(P),
     **쌍 안 오답 겹침** = S에서 (후보도 틀리고 V11 G도 틀린 행) / (V11 G가 틀린 행), v9 기준 겹침도.
  3. nested 보정 두 가지로 v4 z를 섞었을 때(β 0.5):
     - C4 (= H19 C4, T만 fold 밖): gem S 섞은 쌍 안 정확도, 섞은 쌍 AUC, gem만 SK, 4쌍 SK.
     - C4b (H16 보정 = fold 밖 치우침 b_k 빼기 + fold 밖 T): 같은 값. H16 보정 단계만의 몫을 보기 위한 참고.
사용: .venv/bin/python -I -W ignore analysis_v14/H16_lm_ratio/s2_ref.py > analysis_v14/H16_lm_ratio/logs/s2_ref.log
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(ROOT / "analysis_v14/H19_pair_wide"))
from h1lib import DEB_PATHS, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h19lib import LABELS, TGRID, redistribute, top2  # noqa: E402

L = {l: i for i, l in enumerate(LABELS)}
PAIRS = {"gem": ("gemini-3.7-flash", "gemini-3.8-flash"), "glm": ("glm-5.3", "glm-5.3-flash"),
         "fg53": ("claude-fable-5", "glm-5.3"), "fgfl": ("claude-fable-5", "glm-5.3-flash")}
BETA = 0.5


def pair_T(z, m, ya):
    nll = [-np.mean(np.where(ya[m], np.log(expit(z[m] / t) + 1e-12), np.log(expit(-z[m] / t) + 1e-12))) for t in TGRID]
    return TGRID[int(np.argmin(nll))]


def nested_cal(z, y, fold, a, b, bias):
    """fold k 행에 쓸 (z − b_k, T_k). b_k·T_k는 fold ≠ k이고 정답이 쌍 안인 행만으로 정함."""
    zc = np.zeros_like(z)
    Ts, bs = [], []
    for k in range(5):
        o = (fold != k) & np.isin(y, [a, b])
        bk = 0.5 * (z[o & (y == a)].mean() + z[o & (y == b)].mean()) if bias else 0.0
        Tk = pair_T(z - bk, o, y == a)
        m = fold == k
        zc[m] = (z[m] - bk) / Tk
        Ts.append(Tk)
        bs.append(round(float(bk), 4))
    return zc, Ts, bs


def main():
    D = load_base()
    y, fold = D["y"], D["fold"]
    deb = load_deb(DEB_PATHS["H4"], D)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["lora_oof"].astype(np.float64)
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    G = b.gate(b.blend(W_BASE))
    SK0 = sinkhorn_balance(G).argmax(1)
    print(f"V11 게이트 뒤 BA {bas(y, G.argmax(1)):.4f} | SK BA {bas(y, SK0):.4f}")
    t2 = top2(G)
    src = {"v4 4B (D4P)": v4, "n-gram v8 (NGP)": D["ng"].astype(np.float64), "v9 4B (V9P)": D["lora"].astype(np.float64),
           "DeBERTa H4": deb.astype(np.float64)}

    print("\n== 1·2. 쌍별 기준 (S = G 1·2순위가 쌍이고 정답이 쌍 안, P = 정답이 쌍 안)")
    for nm, (la, lb) in PAIRS.items():
        a, bb = L[la], L[lb]
        A = (t2 == np.sort([a, bb])).all(1)
        S = A & np.isin(y, [a, bb])
        P = np.isin(y, [a, bb])
        ya = y == a
        d = G[:, a] - G[:, bb]
        okG = (d > 0) == ya
        wG = S & ~okG
        print(f"[{nm}] {la}·{lb} | A {A.sum()} | S {S.sum()} (fold별 {[int((S & (fold == k)).sum()) for k in range(5)]}) | P {P.sum()} | "
              f"V11 쌍 안 정확도(S) {okG[S].mean():.4f} ({okG[S].sum()}/{S.sum()}) | V11 쌍 AUC(P) {roc_auc_score(ya[P], d[P]):.4f} | "
              f"V11 S 오답 {wG.sum()}")
        okv9 = ((src["v9 4B (V9P)"][:, a] - src["v9 4B (V9P)"][:, bb]) > 0) == ya
        wv9 = S & ~okv9
        for sn, Z in src.items():
            z = Z[:, a] - Z[:, bb]
            ok = (z > 0) == ya
            ov = (wG & ~ok).sum() / max(wG.sum(), 1)
            ov9 = (wv9 & ~ok).sum() / max(wv9.sum(), 1)
            print(f"    {sn:16s} 단독 쌍 안 정확도(S) {ok[S].mean():.4f} | 단독 쌍 AUC(P) {roc_auc_score(ya[P], z[P]):.4f} | "
                  f"오답 겹침 vs V11 G {ov:.4f} ({(wG & ~ok).sum()}/{wG.sum()}) | vs v9 4B {ov9:.4f} ({(wv9 & ~ok).sum()}/{wv9.sum()})")

    print("\n== 3. v4 z를 nested 보정으로 섞기 (β 0.5)")
    for bias, tag in ((False, "C4 (T만 fold 밖, = H19 C4)"), (True, "C4b (치우침 b_k + T, H16 보정)")):
        zmap = {}
        for nm, (la, lb) in PAIRS.items():
            a, bb = L[la], L[lb]
            zc, Ts, bs = nested_cal(v4[:, a] - v4[:, bb], y, fold, a, bb, bias)
            zmap[(a, bb)] = (zc, 1.0)
            if nm == "gem":
                A = (t2 == np.sort([a, bb])).all(1)
                S = A & np.isin(y, [a, bb])
                P = np.isin(y, [a, bb])
                ya = y == a
                dm = 0.5 * (G[:, a] - G[:, bb]) + 0.5 * zc
                Ggem = redistribute(G, {(a, bb): (zc, 1.0)}, BETA)
                print(f"  {tag} gem: T {Ts} b {bs} | 섞은 쌍 안 정확도(S) {(((dm > 0) == ya)[S]).mean():.4f} "
                      f"({((dm > 0) == ya)[S].sum()}/{S.sum()}) | 섞은 쌍 AUC(P) {roc_auc_score(ya[P], dm[P]):.4f} | "
                      f"단독 보정 z 쌍 AUC(P) {roc_auc_score(ya[P], zc[P]):.4f} | gem만 SK {bas(y, sinkhorn_balance(Ggem).argmax(1)):.4f}")
        G4 = redistribute(G, zmap, BETA)
        print(f"  {tag} 4쌍: 게이트 뒤 {bas(y, G4.argmax(1)):.4f} | SK {bas(y, sinkhorn_balance(G4).argmax(1)):.4f}")


if __name__ == "__main__":
    main()
