"""v14-H46 S2 기준 숫자 (design.md 6장 '참고 넷째 분기'). CPU, 재학습 없음. 판정에 쓰지 않습니다.
이미 있는 분기 로짓을 fold 0에서 '넷째 분기'로 넣었을 때 P0 지표가 얼마인지 셉니다(설계 6장과 같은 계산):
  - 단독 fold 0 BA, 1순위 불일치율(vs v9 4B, n-gram, DeBERTa H4), V11 SK 오답 중 단독 정답 수, 둘 다 틀림 비율(vs v9 4B, vs V11 SK)
  - 4분기 블렌드: fold 0 행만 BL = (1 − w)·V11 블렌드 + w·lsm(X / T_X), 게이트(V11 세 분기 특화 LR) → Sinkhorn(2,699행) → fold 0 BA
    nested w: fold 0의 30개 프롬프트를 5묶음(6개씩, rng 0)으로 나눠, 묶음 g의 w = 나머지 4묶음 행 SK BA가 가장 높은 W_GRID 값(동률이면 작은 w)
  - 고침/망침(V11 SK → nested SK), 고정 w 0.15 Δ(참고)
후보: v4 4B(`analysis_v4/oof_v4.npz` lora_oof, 라벨당 2,500 표본 Qwen3-4B), v12-H6 8B(같은 표본 Qwen3-8B), v14-H6 Gemma-4-E4B(같은 표본), v9 4B 사본(점검: 같은 분기를 다시 넣음).
실행: $PY -I -W ignore analysis_v14/H46_llama_l24/s2_p0_ref.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
import numpy as np  # noqa: E402

from h1lib import DEB_PATHS, W_BASE, Blend, bas, best_t, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

W_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def inner_groups(pid_f0):
    up = np.unique(pid_f0)
    perm = np.random.default_rng(0).permutation(len(up))
    return [np.isin(pid_f0, up[perm[g::5]]) for g in range(5)]


def main():
    D = load_base()
    y, folds, pid = D["y"], D["folds"], D["pid"]
    f0 = folds[0][1]
    yf = y[f0]
    deb = load_deb(DEB_PATHS["H4"], D)
    b = Blend(D["ng"], D["lora"], deb, y, folds)
    base = b.blend(W_BASE)
    sk_v11 = sinkhorn_balance(b.gate(base)).argmax(1)
    print(f"V11 SK 전체 {bas(y, sk_v11):.4f} | fold 0 {bas(yf, sk_v11[f0]):.4f} | fold 0 SK 오답 {(sk_v11[f0] != yf).sum()}")
    G = inner_groups(pid[f0])
    print("안쪽 묶음 행 수", [int(g.sum()) for g in G])
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    cands = {"v4_4B": v4["lora_oof"][f0], "v9_4B_copy": D["lora"][f0]}
    for name, p in (("q8B_v12H6", "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz"), ("gemma_v14H6", "out/v14/H6/ntl_lora_v14h6_oof.npz")):
        if (ROOT / p).exists():
            z = np.load(ROOT / p)
            assert (z["ids"] == D["ids"]).all() and (z["y"] == y).all()
            cands[name] = z["oof"][f0]
    wrong = sk_v11[f0] != yf
    for name, X in cands.items():
        pr = X.argmax(1)
        T = best_t(X, yf)
        LX = lsm(X, T)
        sk = {}
        for w in W_GRID:
            bl = base.copy()
            bl[f0] = (1 - w) * base[f0] + w * LX
            sk[w] = sinkhorn_balance(b.gate(bl)).argmax(1)[f0]
        wpick = []
        wrow = np.zeros(len(f0))
        for g in G:
            sc = [bas(yf[~g], sk[w][~g]) for w in W_GRID]
            wg = W_GRID[int(np.argmax(sc))]
            wpick.append(wg)
            wrow[g] = wg
        bl = base.copy()
        bl[f0] = (1 - wrow[:, None]) * base[f0] + wrow[:, None] * LX
        skn = sinkhorn_balance(b.gate(bl)).argmax(1)[f0]
        fix = int(((sk_v11[f0] != yf) & (skn == yf)).sum())
        brk = int(((sk_v11[f0] == yf) & (skn != yf)).sum())
        v11f0 = bas(yf, sk_v11[f0])
        print(f"[{name}] 단독 BA {bas(yf, pr):.4f} | 불일치 vs v9 {np.mean(pr != D['lora'][f0].argmax(1)):.4f} / ng {np.mean(pr != D['ng'][f0].argmax(1)):.4f} "
              f"/ deb {np.mean(pr != deb[f0].argmax(1)):.4f} | V11 SK 오답 {wrong.sum()} 중 단독 정답 {int((pr[wrong] == yf[wrong]).sum())} | "
              f"둘 다 틀림 vs v9 {np.mean((pr != yf) & (D['lora'][f0].argmax(1) != yf)):.4f} vs V11 SK {np.mean((pr != yf) & wrong):.4f} | T {T}")
        print(f"    SK fold 0 고정 w: " + ", ".join(f"{w} {bas(yf, sk[w]) - v11f0:+.4f}" for w in W_GRID)
              + f" | nested w {wpick} → Δ {bas(yf, skn) - v11f0:+.4f} | 고침 {fix} / 망침 {brk}")


if __name__ == "__main__":
    main()
