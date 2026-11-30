"""실험 12-H1 OOF 평가 (design.md 4.1, 4.3 R1~R4·R7). CPU만, 재학습 없음.

군: BASE(고정 lora 0.6 / deb 0.2 / ng 0.2, v11), A1(고정 lora 0.4 / deb 0.3 / ng 0.3), A2(nested: fold k를 뺀 4개 fold의
게이트 전 블렌드 BA로 66개 조합에서 고름). DeBERTa는 H4(판정), C0·v10(가드). n-gram·LoRA는 analysis_v10/oof_v10.npz.
계산은 analysis_v11/H4_deb_stage1_ep2/h4_eval.py와 같습니다(함수는 h1lib.py에 옮겨 씀).

사용: .venv/bin/python -I -W ignore analysis_v12/H1_blend_w/h1_eval.py [--nboot 1000] [--grid-csv out/v12/H1/grid_gate.csv]
      --nboot를 줄이면(점검용) 같은 BOOT 순서의 앞부분만 씁니다(숫자는 참고용).
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h1lib import (DEB_PATHS, GRID, LABELS, ROOT, W_A1, W_BASE, Blend, bas, fmt, load_base, load_deb,  # noqa: E402
                   same_w, sinkhorn_balance)

DONE, FAIL = "### H1 평가 끝", "### H1 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=1000)
ap.add_argument("--grid-csv", default=str(ROOT / "out/v12/H1/grid_gate.csv"))
ap.add_argument("--kernel-npz", default=str(ROOT / "out/v11/final_kernel_out/oof_v10.npz"))
args = ap.parse_args()
TOL = 0.0005


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, pid, folds = D["y"], D["pid"], D["folds"]
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])  # noqa: E731
    per_fold = lambda pred: [ba(pred, b) for _, b in folds]  # noqa: E731
    pf_str = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731

    # BOOT: h4_eval.py와 같은 생성 순서 (프롬프트 150개 복원 추출, rng seed 0, 1,000회)
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:args.nboot]

    def paired_num(pred_b, pred_a):
        d = np.array([bas(y[i], pred_b[i]) - bas(y[i], pred_a[i]) for i in BOOT])
        return ba(pred_b) - ba(pred_a), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    def ci(pred):
        d = np.array([bas(y[i], pred[i]) for i in BOOT])
        return f"{ba(pred):.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    log(f"== 0. 입력 {el()}")
    DEB = {"H4": load_deb(DEB_PATHS["H4"], D), "C0": load_deb(DEB_PATHS["C0"], D), "v10": D["deb_v10"]}
    log(f"  H4: {DEB_PATHS['H4']} | C0: {DEB_PATHS['C0']} | v10: analysis_v10/oof_v10.npz deb_logits")
    log(f"  n-gram·LoRA: analysis_v10/oof_v10.npz ng_logits·lora_logits | fold: analysis_v4/oof_v4.npz | 지문 {len(y)}개, "
        f"프롬프트 {len(prompts)}개 | bootstrap {len(BOOT)}회 (seed 0){'' if len(BOOT) == 1000 else ' — 점검용'}")
    log(f"  군: BASE {fmt(W_BASE)} | A1 {fmt(W_A1)} | A2 nested(게이트 전 블렌드 BA로 선택, 66개 조합)")

    # ------------------------------------------------------------ 1. 군별 계산
    R, BL = {}, {}
    for dn in ("v10", "H4", "C0"):
        bl = BL[dn] = Blend(D["ng"], D["lora"], DEB[dn], y, folds)
        picks, nested_lp = bl.nested("blend")
        arms = {}
        for an, lp in (("BASE", bl.blend(W_BASE)), ("A1", bl.blend(W_A1)), ("A2", nested_lp)):
            g = bl.gate(lp)
            arms[an] = dict(M1=lp.argmax(1), M2=g.argmax(1), SK=sinkhorn_balance(g).argmax(1))
        R[dn] = dict(M0=DEB[dn].argmax(1), arms=arms, picks=picks, T=bl.T)
        log(f"\n== 1-{dn}: DeBERTa {dn} (단독 OOF BA {ba(DEB[dn].argmax(1)):.4f}), 온도 {bl.T} {el()}")
        log(f"  M0 DeBERTa 단독 {ci(R[dn]['M0'])} | fold별 {pf_str(per_fold(R[dn]['M0']))}")
        for an in ("BASE", "A1", "A2"):
            a = arms[an]
            log(f"  [{an}] M1 블렌드 {ci(a['M1'])} | fold별 {pf_str(per_fold(a['M1']))}")
            log(f"  [{an}] 게이트 뒤 {ci(a['M2'])} | fold별 {pf_str(per_fold(a['M2']))}")
            log(f"  [{an}] 게이트 + Sinkhorn(rho 0.35) {ci(a['SK'])} | fold별 {pf_str(per_fold(a['SK']))}")
        log("  A2 fold마다 고른 가중치: " + "; ".join(f"fold {k} {fmt(GRID[i])}" for k, i in enumerate(picks)))

    # ------------------------------------------------------------ 2. 재현 점검 R1~R4
    log(f"\n== 2. 재현 점검 (design 4.3, 허용 ±{TOL}) {el()}")
    ok_all = True

    def chk(lab, v, ref):
        nonlocal ok_all
        ok = abs(v - ref) <= TOL + 1e-12
        ok_all &= ok
        log(f"  {lab}: {v:.4f} (기대 {ref:.4f}) {'맞음' if ok else '틀림'}")

    for rid, dn, refs in (("R1", "v10", (0.5765, 0.6320, 0.6383, 0.6390)), ("R2", "H4", (0.5972, 0.6342, 0.6420, 0.6446))):
        a = R[dn]["arms"]["BASE"]
        for lab, pred, ref in zip(("M0 단독", "M1 블렌드", "게이트 뒤", "게이트 + Sinkhorn"), (R[dn]["M0"], a["M1"], a["M2"], a["SK"]), refs):
            chk(f"{rid} {dn} BASE {lab}", ba(pred), ref)
    pk = [GRID[i] for i in R["H4"]["picks"]]
    okw = all(same_w(w, W_A1) for w in pk)
    ok_all &= okw
    log(f"  R3 H4 nested 고른 가중치: {'; '.join(fmt(w) for w in pk)} (기대 다섯 fold 모두 {fmt(W_A1)}) {'맞음' if okw else '틀림'}")
    a2 = R["H4"]["arms"]["A2"]
    for lab, pred, ref in (("블렌드", a2["M1"], 0.6390), ("게이트", a2["M2"], 0.6450), ("게이트 + Sinkhorn", a2["SK"], 0.6453)):
        chk(f"R3 H4 nested {lab}", ba(pred), ref)
    pk = [GRID[i] for i in R["C0"]["picks"]]
    exp_c0 = [W_BASE, dict(lora=0.5, deb=0.3, ng=0.2), W_BASE, W_BASE, W_BASE]
    okw = all(same_w(w, e) for w, e in zip(pk, exp_c0))
    ok_all &= okw
    log(f"  R4 C0 nested 고른 가중치: {'; '.join(fmt(w) for w in pk)} (기대 fold 1만 lora 0.5 / deb 0.3 / ng 0.2, 나머지 "
        f"{fmt(W_BASE)}) {'맞음' if okw else '틀림'}")
    chk("R4 C0 BASE 게이트 뒤", ba(R["C0"]["arms"]["BASE"]["M2"]), 0.6342)
    log(f"  R1~R4: {'모두 맞음' if ok_all else '틀림 있음'}")
    if not ok_all:
        log(f"{FAIL}: 재현 점검 R1~R4 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 3. 군별 요약 표
    log(f"\n== 3. 군별 요약 (OOF BA) {el()}")
    log(f"  {'DeBERTa':8s} {'군':5s} {'M1 블렌드':>9s} {'게이트 뒤':>9s} {'+Sinkhorn':>9s} | 게이트 뒤 fold별")
    for dn in ("H4", "C0", "v10"):
        for an in ("BASE", "A1", "A2"):
            a = R[dn]["arms"][an]
            log(f"  {dn:8s} {an:5s} {ba(a['M1']):9.4f} {ba(a['M2']):9.4f} {ba(a['SK']):9.4f} | {pf_str(per_fold(a['M2']))}")

    # ------------------------------------------------------------ 4. Δ
    log(f"\n== 4. 차이 Δ = BA(군) − BA(BASE), 같은 DeBERTa 안에서 짝지음: 점 추정 [95% 구간] P(Δ>0) "
        f"(프롬프트 150개 paired bootstrap {len(BOOT)}회, seed 0) {el()}")
    NUM, FD = {}, {}
    for dn in ("H4", "C0", "v10"):
        base = R[dn]["arms"]["BASE"]
        for an in ("A1", "A2"):
            a = R[dn]["arms"][an]
            log(f"  [{dn}: {an} − BASE]")
            for key, lab in (("M1", "M1 블렌드"), ("M2", "게이트 뒤"), ("SK", "게이트 + Sinkhorn")):
                v, lo, hi, p = NUM[(dn, an, key)] = paired_num(a[key], base[key])
                fd = FD[(dn, an, key)] = np.array(per_fold(a[key])) - np.array(per_fold(base[key]))
                log(f"    {lab:14s}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | fold별 Δ "
                    + " / ".join(f"{x:+.4f}" for x in fd) + f" | Δ>0 fold {int((fd > 0).sum())}/5")

    # ------------------------------------------------------------ 5. 이웃 9칸과 66개 조합 (게이트 뒤)
    log(f"\n== 5. 66개 조합의 게이트 뒤 OOF BA (전체: {args.grid_csv}) {el()}")
    rows = []
    for dn in ("H4", "C0", "v10"):
        bl = BL[dn]
        for w in GRID:
            lp = bl.blend(w)
            g = bl.gate(lp)
            rows.append(dict(deb=dn, lora=w["lora"], deb_w=w["deb"], ng=abs(w["ng"]), blend_ba=ba(lp.argmax(1)),
                             gate_ba=ba(g.argmax(1)), gate_sk_ba=ba(sinkhorn_balance(g).argmax(1))))
    grid = pd.DataFrame(rows)
    Path(args.grid_csv).parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(args.grid_csv, index=False)
    log(f"  저장: {args.grid_csv} ({len(grid)}행 = DeBERTa 3가지 × 66개 조합)")
    gh = grid[grid.deb == "H4"].reset_index(drop=True)
    look = lambda l, d: gh[(np.isclose(gh.lora, l)) & (np.isclose(gh.deb_w, d))].iloc[0]  # noqa: E731
    base_gate_h4 = ba(R["H4"]["arms"]["BASE"]["M2"])
    log("  H4 이웃 9칸 게이트 뒤 BA (행 lora, 열 deb, ng = 나머지):")
    log("    lora \\ deb    0.2      0.3      0.4")
    nb = []
    for l in (0.3, 0.4, 0.5):
        vals = [look(l, d).gate_ba for d in (0.2, 0.3, 0.4)]
        nb += vals
        log(f"    {l:.1f}        " + "   ".join(f"{v:.4f}" for v in vals))
    nb_mean = float(np.mean(nb))
    log(f"  이웃 9칸 평균 {nb_mean:.4f} | H4 BASE 게이트 뒤 {base_gate_h4:.4f}")
    log("  H4 게이트 뒤 상위 10개 (블렌드 BA, 게이트 뒤 BA, 게이트 + Sinkhorn BA):")
    for _, r in gh.sort_values("gate_ba", ascending=False, kind="mergesort").head(10).iterrows():
        log(f"    lora {r.lora:.1f} / deb {r.deb_w:.1f} / ng {r.ng:.1f}: 블렌드 {r.blend_ba:.4f}, 게이트 뒤 {r.gate_ba:.4f}, "
            f"+Sinkhorn {r.gate_sk_ba:.4f}")
    for dn in ("C0", "v10"):
        gx = grid[grid.deb == dn]
        r = gx.loc[gx.gate_ba.idxmax()]
        log(f"  참고 {dn}: 게이트 뒤 최고 {r.gate_ba:.4f} (lora {r.lora:.1f} / deb {r.deb_w:.1f} / ng {r.ng:.1f})")

    # ------------------------------------------------------------ 6. 참고: 게이트 뒤 BA로 고르는 nested
    log(f"\n== 6. 참고: 게이트 뒤 BA로 고르는 nested (판정에 안 씀) {el()}")
    for dn in ("H4", "C0", "v10"):
        bl = BL[dn]
        picks, nlp = bl.nested("gate")
        g = bl.gate(nlp)
        pr = g.argmax(1)
        v, lo, hi, p = paired_num(pr, R[dn]["arms"]["BASE"]["M2"])
        log(f"  {dn}: 고른 가중치 " + "; ".join(fmt(GRID[i]) for i in picks) + f" | 게이트 뒤 {ba(pr):.4f}, "
            f"게이트 + Sinkhorn {ba(sinkhorn_balance(g).argmax(1)):.4f} | − BASE 게이트 뒤 {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f}")

    # ------------------------------------------------------------ 7. R7 커널 로짓 점검
    log(f"\n== 7. R7 커널 로짓 점검: {args.kernel_npz} (기록만, 멈추지 않음) {el()}")
    kp = Path(args.kernel_npz)
    if not kp.exists():
        log("  파일 없음")
    else:
        z = np.load(kp, allow_pickle=True)
        log(f"  키: {z.files}")
        order = pd.Series(np.arange(len(z["ids"])), index=z["ids"]).loc[D["ids"]].values
        same_order = bool((order == np.arange(len(order))).all())
        log(f"  행 순서가 로컬 OOF와 같음 {same_order}, y 같음 {bool((z['y'][order] == y).all())}")
        K = {k: z[f"{k}_logits"][order] for k in ("ng", "lora", "deb")}
        loc = {"ng": D["ng"], "lora": D["lora"], "deb": DEB["H4"]}
        diffs = {k: float(np.abs(K[k].astype(np.float64) - loc[k].astype(np.float64)).max()) for k in K}
        log("  로컬 대비 최대 절대 차이: " + ", ".join(f"{k} {v:.3g}" for k, v in diffs.items()) + " (deb는 H4 OOF와 비교)")
        bk = Blend(K["ng"], K["lora"], K["deb"], y, folds)
        pb, pa = bk.gate(bk.blend(W_BASE)).argmax(1), bk.gate(bk.blend(W_A1)).argmax(1)
        log(f"  커널 로짓 0.6/0.2/0.2 게이트 뒤 {ba(pb):.4f} (기대 0.6420 근처, 커널 자체 값 0.6427) | 온도 {bk.T}")
        if any(v > 0 for v in diffs.values()):
            v, lo, hi, p = paired_num(pa, pb)
            log(f"  커널 로짓이 로컬과 달라 A1도 계산(참고): A1 게이트 뒤 {ba(pa):.4f}, A1 − BASE {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f}")
        else:
            log(f"  커널 로짓이 로컬과 같음 (A1 게이트 뒤 {ba(pa):.4f}, 위 H4 A1과 같은 계산)")

    # ------------------------------------------------------------ 8. 판정 입력
    log(f"\n== 판정 입력 (design 5장, 실행 전 고정. 판정은 S2) {el()}")
    n_c1 = sum(same_w(GRID[i], W_A1) for i in R["H4"]["picks"])
    c1 = n_c1 >= 4
    v2, _, _, p2 = NUM[("H4", "A2", "M2")]
    f2 = int((FD[("H4", "A2", "M2")] > 0).sum())
    c2 = v2 >= 0.0020 and p2 >= 0.90 and f2 >= 4
    v3, _, _, p3 = NUM[("H4", "A1", "M2")]
    f3 = int((FD[("H4", "A1", "M2")] > 0).sum())
    c3 = v3 >= 0.0020 and p3 >= 0.95 and f3 >= 4
    g1 = NUM[("C0", "A1", "M2")][0]
    g2 = NUM[("v10", "A1", "M2")][0]
    cn = nb_mean >= base_gate_h4
    log(f"  C1 A2 nested가 {fmt(W_A1)}를 고른 fold 수 {n_c1}/5 (기준 ≥ 4/5) -> {tf(c1)}")
    log(f"  C2 A2 nested 게이트 뒤 Δ {v2:+.4f} ({v2:+.6f}) (≥ +0.0020), P(Δ>0) {p2:.3f} (≥ 0.90), Δ>0 fold {f2}/5 (≥ 4/5) -> {tf(c2)}")
    log(f"  C3 A1 고정 게이트 뒤 Δ {v3:+.4f} ({v3:+.6f}) (≥ +0.0020), P(Δ>0) {p3:.3f} (≥ 0.95), Δ>0 fold {f3}/5 (≥ 4/5) -> {tf(c3)}")
    log(f"  G1 C0 DeBERTa A1 − BASE 게이트 뒤 Δ {g1:+.4f} ({g1:+.6f}) (≥ −0.0040) -> {tf(g1 >= -0.0040)}")
    log(f"  G2 v10 DeBERTa A1 − BASE 게이트 뒤 Δ {g2:+.4f} ({g2:+.6f}) (≥ −0.0040) -> {tf(g2 >= -0.0040)}")
    log(f"  N  H4 이웃 9칸 게이트 뒤 BA 평균 {nb_mean:.4f} ({nb_mean:.6f}) (≥ H4 BASE 게이트 뒤 {base_gate_h4:.4f} ({base_gate_h4:.6f})) -> {tf(cn)}")
    a2_diff = [k for k, i in enumerate(R["H4"]["picks"]) if not same_w(GRID[i], W_A1)]
    log(f"  (sim_h1용) H4 nested 선택이 A1과 다른 fold: {a2_diff if a2_diff else '없음'}")
    log(f"\n{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
