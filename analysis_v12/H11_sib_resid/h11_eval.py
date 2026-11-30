"""실험 12-H11 OOF 평가 (design.md 3~6·8장, 재현 점검 R1·R1b·R3·R5~R8). CPU만, 분기 재학습 없음.

v11 회사 게이트 뒤 log 확률 G의 회사 열(gpt, gemini, claude, glm)에 회사 안 잔차 α_F · r_F를 모든 행에 더하고
회사 질량(logsumexp)을 되돌립니다(V40A). 잔차 모델: RES_S = 문체 통계량 27개 LR(판정군), RES_L = 게이트 특화 LR
(h1lib Blend.spec, v6 stack 방식, 대조군). α는 격자 (0, 0.25, 0.5, 1, 2)의 625개 조합에서 nested로 고릅니다.
블렌드·회사 게이트·Sinkhorn은 h1lib, 문체 함수는 h7lib를 import해서 씁니다(h11lib.py 경유, 고치지 않음).
BOOT 생성 순서와 bootstrap·fold 부호는 h7_eval.py, PAIRS·pair_stats는 analysis_v12/pair_table/pair_v10_v11.py에서,
R8의 apply는 analysis_v6/inject.py 78~95행에서 옮겨 썼습니다(셋 모두 import하지 않음).

사용: .venv/bin/python -I -W ignore analysis_v12/H11_sib_resid/h11_eval.py [--nboot 1000] [--out out/v12/H11/resid_oof.npz]
      --quick: 점검용(bootstrap 100회, 출력 out/v12/H11/quick/). bootstrap 구간·P만 참고용이고 나머지는 본 실행과 같음.
      --selftest: α 격자를 (0,)으로 두어 R = G. 모든 Δ(점 추정, fold별)가 정확히 0인지 확인(design 6장 끝).
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h11lib import (C_FIX, FAM_ORDER, FAMILIES, GRID, LABELS, OTHER, ROOT, W_BASE, Blend, apply_v40a,  # noqa: E402
                    center, fmt_combo, load_base, load_deb, load_features_module, load_train_text, mass_dev,
                    notebook_stylo_raw, pick_alpha, sinkhorn_balance, stylo_from_features, stylo_resid)
from h1lib import DEB_PATHS, bas, fmt  # noqa: E402

DONE, FAIL = "### H11 평가 끝", "### H11 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()
QUICK, SELF = args.quick, args.selftest
NBOOT = args.nboot if args.nboot is not None else (100 if (QUICK or SELF) else 1000)
OUT = Path(args.out) if args.out else ROOT / ("out/v12/H11/selftest/resid_oof.npz" if SELF else
                                              "out/v12/H11/quick/resid_oof.npz" if QUICK else "out/v12/H11/resid_oof.npz")
A_GRID = (0.0,) if SELF else GRID          # 판정 격자 (selftest만 (0,))
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
FAM_OF = {c: F for F, cols in FAMILIES.items() for c in cols}
# pair_v10_v11.py에서 옮김
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
TARGET = [("gpt-5.6-luna", "gpt-5.6-sol"), ("gpt-5.6-sol", "gpt-5.6-terra"), ("gemini-3.7-flash", "gemini-3.8-flash"),
          ("gemini-3.6-flash", "gemini-3.7-flash"), ("glm-5.3", "glm-5.3-flash")]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


# ---------------------------------------------------------------- R8: analysis_v6/inject.py 78~95행 apply (함수만 옮김)
def inject_apply(lp, cols, S, mode, a):
    lp = lp.copy()
    sub = lp[:, cols]
    mass = logsumexp(sub, 1, keepdims=True)
    inner = sub - mass                               # 묶음 내부 log 분포
    R = S - S.mean(1, keepdims=True)                 # 잔차(중심화)
    if mode == "gate":
        g = np.isin(lp.argmax(1), cols)[:, None]
        new = log_softmax((1 - min(a, 1)) * inner + min(a, 1) * S, axis=1) + mass
        sub = np.where(g, new, sub)
    elif mode == "v40a":
        tl = sub + a * R
        sub = tl - logsumexp(tl, 1, keepdims=True) + mass
    else:  # free
        sub = sub + a * R
    lp[:, cols] = sub
    return lp


def main():
    D = load_base()
    y, pid, folds, fold = D["y"], D["pid"], D["folds"], D["fold"]
    N = len(y)
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])  # noqa: E731
    per_fold = lambda pred: [ba(pred, b) for _, b in folds]  # noqa: E731
    pf_str = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731

    # BOOT: h7_eval.py와 같은 생성 순서 (프롬프트 150개 복원 추출, rng seed 0, 1,000회)
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:NBOOT]

    def paired_num(pred_b, pred_a):
        d = np.array([bas(y[i], pred_b[i]) - bas(y[i], pred_a[i]) for i in BOOT])
        return ba(pred_b) - ba(pred_a), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    def ci(pred):
        d = np.array([bas(y[i], pred[i]) for i in BOOT])
        return f"{ba(pred):.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    tag = " — SELFTEST (α 격자 (0,))" if SELF else (" — QUICK 점검 (bootstrap 구간·P는 참고용)" if QUICK else "")
    log(f"== 0. 입력 {el()}{tag}")
    DEB = {"H4": load_deb(DEB_PATHS["H4"], D), "C0": load_deb(DEB_PATHS["C0"], D), "v10": D["deb_v10"]}
    log(f"  H4: {DEB_PATHS['H4']} | C0: {DEB_PATHS['C0']} | v10: analysis_v10/oof_v10.npz deb_logits")
    log(f"  n-gram·LoRA: analysis_v10/oof_v10.npz | fold: analysis_v4/oof_v4.npz | 지문 {N}개, 프롬프트 {len(prompts)}개 | "
        f"bootstrap {len(BOOT)}회 (seed 0){'' if len(BOOT) == 1000 else ' — 점검용'}")
    import sklearn
    log(f"  scikit-learn {sklearn.__version__} | 회사 {dict(FAMILIES)} | 바뀌지 않는 열 {[LABELS[i] for i in OTHER]} | "
        f"문체 LR C {C_FIX}, max_iter 3000 | α 격자 {A_GRID} ({len(A_GRID) ** 4}개 조합) | 블렌드 {fmt(W_BASE)}")

    # ------------------------------------------------------------ 1. 문체 통계량과 R3
    log(f"\n== 1. 문체 통계량 27개와 R3 {el()}")
    train, csv = load_train_text(D["ids"], y, pid)
    Fm = load_features_module()
    S = stylo_from_features(train.text.tolist(), Fm)
    S_nb = notebook_stylo_raw()(train.text.tolist())
    r3 = float(np.abs(S.astype(np.float64) - S_nb.astype(np.float64)).max())
    ok3 = S.shape == (N, 27) and S_nb.shape == (N, 27) and r3 <= 1e-6
    FEATS = list(Fm.FEATURES)
    log(f"  text: {csv.relative_to(ROOT)} (v10 OOF ids 순서, {N}행) | 특성 {FEATS}")
    log(f"  R3 features.feats 27열(log1p) vs v11 노트북 셀 16 stylo_raw: 모양 {S.shape} / {S_nb.shape}, "
        f"최대 절대 차이 {r3:.3g} (기준 ≤ 1e-6) -> {'맞음' if ok3 else '틀림'}")

    # ------------------------------------------------------------ 2. BASE와 R1·R1b
    log(f"\n== 2. BASE와 재현 점검 R1·R1b (허용 ±{TOL}) {el()}")
    BL = {dn: Blend(D["ng"], D["lora"], DEB[dn], y, folds) for dn in ("H4", "C0", "v10")}
    ok1 = True

    def chk(lab, v, ref):
        nonlocal ok1
        ok = abs(v - ref) <= TOL + 1e-12
        ok1 &= ok
        log(f"  {lab}: {v:.4f} (기대 {ref:.4f}) {'맞음' if ok else '틀림'}")

    G = {dn: BL[dn].gate(BL[dn].blend(W_BASE)) for dn in BL}
    for rid, dn, refs in (("R1", "H4", (0.6342, 0.6420, 0.6446)), ("R1b", "v10", (0.6320, 0.6383, 0.6390))):
        b = BL[dn].blend(W_BASE)
        for lab, v, ref in zip(("M1 블렌드", "게이트 뒤(M2)", "게이트 + Sinkhorn(SK)"),
                               (ba(b.argmax(1)), ba(G[dn].argmax(1)), ba(sinkhorn_balance(G[dn]).argmax(1))), refs):
            chk(f"{rid} {dn} BASE {lab}", v, ref)
    for dn in BL:
        log(f"  온도 {dn}: {BL[dn].T} | BASE M2 {ba(G[dn].argmax(1)):.4f}, SK {ba(sinkhorn_balance(G[dn]).argmax(1)):.4f}")

    # ------------------------------------------------------------ 3. 잔차 모델, R5·R8
    log(f"\n== 3. 잔차 모델 {el()}")
    ST = stylo_resid(S, y, folds, pid)
    sF = ST["s"]
    RS = {F: center(sF[F]) for F in FAM_ORDER}
    RL = {dn: {F: center(BL[dn].spec[F]) for F in FAM_ORDER} for dn in BL}
    for F in FAM_ORDER:
        cols = FAMILIES[F]
        m = np.isin(y, cols)
        yt = np.searchsorted(cols, y[m])
        nll = -sF[F][m, yt].mean()
        log(f"  RES_S [{F}] 문체 LR: fold별 학습 행 {ST['n_train'][F]} | 정답 {F} 행 {int(m.sum())}개에서 NLL {nll:.4f}, "
            f"회사 안 정확도 {float((sF[F][m].argmax(1) == yt).mean()):.4f} | r 표준편차 {RS[F].std():.4f} "
            f"(RES_L H4 r 표준편차 {RL['H4'][F].std():.4f})")
    leaks = [(F, k, n) for F, v in ST["leak"].items() for k, n in enumerate(v)]
    ok5 = all(n == 0 for *_, n in leaks)
    log(f"  R5 문체 표준화·LR 학습 행과 예측 행의 prompt_id 교집합: 학습 {len(leaks)}번, 최대 {max(n for *_, n in leaks)}개 "
        f"(기준 0) -> {'맞음' if ok5 else '틀림'}")
    rg = np.random.default_rng(8)
    r8 = 0.0
    for t in range(100):
        n = int(rg.integers(5, 60))
        lp = rg.normal(0, 3, (n, K))
        if t % 2:
            lp = log_softmax(lp, axis=1)
        sl = {F: log_softmax(rg.normal(0, 2, (n, len(c))), axis=1) for F, c in FAMILIES.items()}
        al = {F: float(rg.choice(list(GRID) + [0.1, 0.7, 1.5, 3.0])) if rg.random() < 0.6 else float(rg.uniform(0, 3))
              for F in FAM_ORDER}
        ref = lp
        for F in FAM_ORDER:
            ref = inject_apply(ref, FAMILIES[F], sl[F], "v40a", al[F])
        mine = apply_v40a(lp, {F: center(sl[F]) for F in FAM_ORDER}, al)
        r8 = max(r8, float(np.abs(mine - ref).max()))
    ok8 = r8 <= 1e-12
    log(f"  R8 apply_v40a vs analysis_v6/inject.py apply(mode 'v40a', 네 회사 차례로) 난수 입력 100개: 최대 절대 차이 "
        f"{r8:.3g} (기준 ≤ 1e-12) -> {'맞음' if ok8 else '틀림'}")

    # ------------------------------------------------------------ 4. α 고르기 (nested), R7
    log(f"\n== 4. α 고르기 (조합 {len(A_GRID) ** 4}개, Sinkhorn 전체 행 argmax BA, nested: fold k 밖 4개 fold BA 최대, "
        f"동점은 α 합 작은 것 → 사전식) {el()}")
    JOBS = [("H4", "RES_S"), ("H4", "RES_L"), ("C0", "RES_S"), ("v10", "RES_S")]
    PK = {}
    for dn, an in JOBS:
        r = RS if an == "RES_S" else RL[dn]
        PK[(dn, an)] = pk = pick_alpha(G[dn], r, y, folds, A_GRID)
        log(f"  [{dn} {an}] fold별 고른 α: " + " | ".join(f"fold {k} {fmt_combo(c)} (안쪽 BA {v:.4f})"
                                                     for k, (c, v) in enumerate(zip(pk["picks"], pk["in_ba"]))))
        log(f"      full α {fmt_combo(pk['full'])} (전체 SK BA {pk['sk_ba'].max():.4f}, 낙관) {el()}")
    ok7 = True
    for key, pk in PK.items():
        dm, do = pk["mass"]
        ok = max(dm, do) <= 1e-9
        ok7 &= ok
        log(f"  R7 [{key[0]} {key[1]}] 모든 조합·R_nested의 회사 질량(logsumexp) 차이 최대 {dm:.3g}, qwen·kimi 열 차이 {do:.3g} "
            f"(기준 ≤ 1e-9) -> {'맞음' if ok else '틀림'}")
    allok = ok1 and ok3 and ok5 and ok7 and ok8
    log(f"  R1·R1b {tf(ok1)}, R3 {tf(ok3)}, R5 {tf(ok5)}, R7 {tf(ok7)}, R8 {tf(ok8)} -> "
        f"{'모두 맞음' if allok else '틀림 있음'}")
    if not allok:
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 5. 군별 BA
    log(f"\n== 5. 군별 OOF BA (M2 = 게이트 뒤(+ 잔차) argmax, SK = 게이트 뒤(+ 잔차) + Sinkhorn argmax (주)) {el()}")
    LP = {(dn, "BASE"): G[dn] for dn in BL}
    for key in JOBS:
        LP[key] = PK[key]["R_nested"]
    SKLP = {k: sinkhorn_balance(v) for k, v in LP.items()}
    PR = {k: dict(M2=v.argmax(1), SK=SKLP[k].argmax(1)) for k, v in LP.items()}
    ARMS = {"H4": ["BASE", "RES_S", "RES_L"], "C0": ["BASE", "RES_S"], "v10": ["BASE", "RES_S"]}
    log(f"  {'DeBERTa':8s} {'군':6s} {'M2':>7s} {'SK':>7s} | M2 fold별 | SK fold별")
    for dn in ARMS:
        for an in ARMS[dn]:
            p = PR[(dn, an)]
            log(f"  {dn:8s} {an:6s} {ba(p['M2']):7.4f} {ba(p['SK']):7.4f} | {pf_str(per_fold(p['M2']))} | "
                f"{pf_str(per_fold(p['SK']))}")
    log("  군별 95% 구간 (bootstrap):")
    for dn in ARMS:
        for an in ARMS[dn]:
            log(f"    {dn} {an}: M2 {ci(PR[(dn, an)]['M2'])} | SK {ci(PR[(dn, an)]['SK'])}")

    # ------------------------------------------------------------ 6. Δ
    log(f"\n== 6. 차이 Δ (같은 행에서 짝지은 BA 차이): 점 추정 [95% 구간] P(Δ>0) "
        f"(프롬프트 150개 paired bootstrap {len(BOOT)}회, seed 0) | fold별 Δ | Δ>0 fold 수 {el()}")
    NUM, FD = {}, {}
    DIFFS = [("H4", "RES_S", "BASE"), ("H4", "RES_L", "BASE"), ("H4", "RES_S", "RES_L"),
             ("C0", "RES_S", "BASE"), ("v10", "RES_S", "BASE")]
    for dn, a, b in DIFFS:
        log(f"  [{dn}: {a} − {b}]")
        for key in ("SK", "M2"):
            pa, pb = PR[(dn, a)][key], PR[(dn, b)][key]
            v, lo, hi, p = NUM[(dn, a, b, key)] = paired_num(pa, pb)
            fd = FD[(dn, a, b, key)] = np.array(per_fold(pa)) - np.array(per_fold(pb))
            log(f"    {key}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | fold별 Δ "
                + " / ".join(f"{x:+.4f}" for x in fd) + f" | Δ>0 fold {int((fd > 0).sum())}/5")

    if SELF:
        log(f"\n== SELFTEST (α 격자 (0,)): 모든 Δ가 정확히 0인지 {el()}")
        bad = [(k, NUM[k][0]) for k in NUM if NUM[k][0] != 0] + [(k, FD[k].tolist()) for k in FD if (FD[k] != 0).any()]
        same = all((PR[(dn, a)][m] == PR[(dn, "BASE")][m]).all() for dn, a in JOBS for m in ("M2", "SK"))
        gmax = max(float(np.abs(LP[k] - G[k[0]]).max()) for k in JOBS)
        log(f"  Δ 점 추정 {len(NUM)}개·fold별 Δ {len(FD)}줄 중 0 아님 {len(bad)}개 {bad[:5]} | 예측이 BASE와 모두 같음 {tf(same)} | "
            f"R_nested − G 최대 절대 차이 {gmax:.3g}")
        if bad or not same or gmax != 0:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
        log("  selftest 통과")

    # ------------------------------------------------------------ 7. 참고 표 (판정에 안 씀)
    log(f"\n== 7. 참고 표 (판정에 안 씀) {el()}")
    for dn, an in JOBS:
        pk = PK[(dn, an)]
        Rf = pk["R_full"]
        m2f, skf = Rf.argmax(1), sinkhorn_balance(Rf).argmax(1)
        log(f"  [{dn} {an}] full α {fmt_combo(pk['full'])}: M2 {ba(m2f):.4f} (Δ {ba(m2f) - ba(PR[(dn, 'BASE')]['M2']):+.4f}), "
            f"SK {ba(skf):.4f} (Δ {ba(skf) - ba(PR[(dn, 'BASE')]['SK']):+.4f}) (낙관) | SK fold별 {pf_str(per_fold(skf))}")
    base_m2, base_sk = PR[("H4", "BASE")]["M2"], PR[("H4", "BASE")]["SK"]
    for an in ("RES_S", "RES_L"):
        r = RS if an == "RES_S" else RL["H4"]
        R5 = apply_v40a(G["H4"], r, {F: 0.5 for F in FAM_ORDER})
        m2, sk = R5.argmax(1), sinkhorn_balance(R5).argmax(1)
        log(f"  [H4 {an}] 고정 α 0.5 (네 회사): M2 {ba(m2):.4f} (Δ {ba(m2) - ba(base_m2):+.4f}), SK {ba(sk):.4f} "
            f"(Δ {ba(sk) - ba(base_sk):+.4f}) | SK fold별 {pf_str(per_fold(sk))}")
    log(f"  회사 × α SK 표 (H4, 그 회사만 α, 나머지 0): 칸 = SK BA (Δ_SK − BASE {ba(base_sk):.4f})")
    for an in ("RES_S", "RES_L"):
        r = RS if an == "RES_S" else RL["H4"]
        log(f"  [{an}] | 회사 | " + " | ".join(f"α {a:g}" for a in GRID) + " |")
        for F in FAM_ORDER:
            cells = []
            for a in GRID:
                sk = sinkhorn_balance(apply_v40a(G["H4"], r, {f: (a if f == F else 0.0) for f in FAM_ORDER})).argmax(1)
                cells.append(f"{ba(sk):.4f} ({ba(sk) - ba(base_sk):+.4f})")
            log(f"    | {F} | " + " | ".join(cells) + " |")
    log("  가드 표 (C0, v10: 블렌드·게이트·nested α를 그 DeBERTa로 다시. RES_S 문체 LR은 같음)")
    for dn in ("C0", "v10"):
        pb, ps = PR[(dn, "BASE")], PR[(dn, "RES_S")]
        log(f"    {dn}: BASE M2 {ba(pb['M2']):.4f}, SK {ba(pb['SK']):.4f} | RES_S M2 {ba(ps['M2']):.4f}, SK {ba(ps['SK']):.4f} | "
            f"Δ_M2 {NUM[(dn, 'RES_S', 'BASE', 'M2')][0]:+.4f}, Δ_SK {NUM[(dn, 'RES_S', 'BASE', 'SK')][0]:+.4f} | 고른 α "
            + " / ".join(fmt_combo(c) for c in PK[(dn, "RES_S")]["picks"]))

    # ------------------------------------------------------------ 8. 바뀐 지문, 회사 안 정확도, 잔차 단독 쌍 AUC
    log(f"\n== 8. 바뀐 지문 (H4): 고침(BASE 오답 → 정답), 망침(BASE 정답 → 오답). 회사별 = 정답 라벨의 회사 {el()}")
    comp = np.array([FAM_OF.get(int(t), "other") for t in y])
    for an in ("RES_S", "RES_L"):
        for key in ("M2", "SK"):
            pb, pa = PR[("H4", "BASE")][key], PR[("H4", an)][key]
            ch = pa != pb
            okb, oka = pb == y, pa == y
            fx, bk = ch & ~okb & oka, ch & okb & ~oka
            log(f"  [{an} {key}] 바뀐 지문 {int(ch.sum())}개: 고침 {int(fx.sum())}, 망침 {int(bk.sum())}, "
                f"둘 다 오답 {int((ch & ~okb & ~oka).sum())} | 회사별 바뀜(고침/망침): "
                + ", ".join(f"{F} {int((ch & (comp == F)).sum())} ({int((fx & (comp == F)).sum())}/{int((bk & (comp == F)).sum())})"
                            for F in (*FAM_ORDER, "other")))
    log("  회사 안 정확도 (정답이 F인 행에서 F 열 argmax가 맞는 비율):")
    log("  | 회사 | 행 | 블렌드 | G | 문체 LR s_F | 게이트 특화 LR spec | R_nested RES_S | R_nested RES_L |")
    log("  |---|---|---|---|---|---|---|---|")
    bl4 = BL["H4"].blend(W_BASE)
    for F in FAM_ORDER:
        cols = FAMILIES[F]
        m = np.isin(y, cols)
        yt = np.searchsorted(cols, y[m])
        acc = lambda M, full=True: float(((M[m][:, cols] if full else M[m]).argmax(1) == yt).mean())  # noqa: E731
        log(f"  | {F} | {int(m.sum())} | {acc(bl4):.4f} | {acc(G['H4']):.4f} | {acc(sF[F], False):.4f} | "
            f"{acc(BL['H4'].spec[F], False):.4f} | {acc(LP[('H4', 'RES_S')]):.4f} | {acc(LP[('H4', 'RES_L')]):.4f} |")
    log("  잔차 모델 단독 쌍 AUC (목표 쌍, 정답이 A 또는 B인 행에서 점수(A) − 점수(B)로 줄 세운 AUC):")
    log("  | 쌍 | 문체 LR s_F | 게이트 특화 LR spec | G |")
    log("  |---|---|---|---|")
    PAUC = {}
    for a, b in TARGET:
        ia, ib = L2I[a], L2I[b]
        F = FAM_OF[ia]
        ja, jb = FAMILIES[F].index(ia), FAMILIES[F].index(ib)
        m = np.isin(y, [ia, ib])
        au = lambda sc: roc_auc_score(y[m] == ia, sc[m])  # noqa: E731
        PAUC[(a, b)] = (au(sF[F][:, ja] - sF[F][:, jb]), au(BL["H4"].spec[F][:, ja] - BL["H4"].spec[F][:, jb]),
                        au(G["H4"][:, ia] - G["H4"][:, ib]))
        log(f"  | {a} · {b} | " + " | ".join(f"{v:.3f}" for v in PAUC[(a, b)]) + " |")

    # ------------------------------------------------------------ 9. 쌍 표 (pair_v10_v11.py pair_stats 옮김)
    def pair_stats(lp, p, a, b):
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, ra, rb, auc

    ORD = ("BASE", "RES_L", "RES_S")
    log(f"\n== 9. 쌍 표 (H4, BASE → RES_L → RES_S): 상호 오답(A→B + B→A), A→B / B→A, recall A, recall B, "
        f"쌍 AUC(A·B 정답 행에서 log p(A) − log p(B)) {el()}")
    PS = {}
    for key in ("M2", "SK"):
        lab = "Sinkhorn 전 (G 또는 R_nested)" if key == "M2" else "Sinkhorn 뒤 (참고)"
        for title, plist in (("목표 쌍 5개", TARGET), ("8쌍 (docs/08)", PAIRS)):
            log(f"  [{key}: {lab}] {title}")
            log("  | 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
            log("  |---|---|---|---|---|---|")
            for a, b in plist:
                s = []
                for an in ORD:
                    lp = LP[("H4", an)] if key == "M2" else SKLP[("H4", an)]
                    s.append(PS.setdefault((key, an, a, b), pair_stats(lp, PR[("H4", an)][key], a, b)))
                log(f"  | {a} · {b} | {s[0][0]} → {s[1][0]} → {s[2][0]} ({s[2][0] - s[0][0]:+d}) | "
                    + " → ".join(f"{x[1]}/{x[2]}" for x in s) + " | " + " → ".join(f"{x[3]:.3f}" for x in s) + " | "
                    + " → ".join(f"{x[4]:.3f}" for x in s) + " | " + " → ".join(f"{x[5]:.3f}" for x in s)
                    + f" ({s[2][5] - s[0][5]:+.3f}) |")
            tot = [sum(PS[(key, an, a, b)][0] for a, b in plist) for an in ORD]
            if plist is TARGET:
                log(f"  목표 쌍 5개 상호 오답 합 {' → '.join(map(str, tot))}")
            else:
                wr = [int((PR[("H4", an)][key] != y).sum()) for an in ORD]
                log(f"  8쌍 상호 오답 합 {' → '.join(map(str, tot))} | 전체 오답 {' → '.join(map(str, wr))}")

    # R6: BASE 8쌍 줄(Sinkhorn 전) vs pair_v10_v11.log "v11 게이트 뒤" (h7_eval.py와 같은 방식, 기록만)
    ref_log = ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log"
    sec = ref_log.read_text(encoding="utf-8").split("== v10 게이트 뒤 → v11 게이트 뒤")[1].split("== v10 test 경로")[0]
    mism = []
    for a, b in PAIRS:
        line = next(l for l in sec.splitlines() if l.startswith(f"| {a} · {b} |"))
        c = [x.strip() for x in line.strip("|").split("|")]
        ref = (int(c[1].split("→")[1].split("(")[0]), *map(int, c[2].split("→")[1].split("/")),
               float(c[3].split("→")[1]), float(c[4].split("→")[1]), float(c[5].split("→")[1].split("(")[0]))
        s = PS[("M2", "BASE", a, b)]
        mine = (s[0], s[1], s[2], round(s[3], 3), round(s[4], 3), round(s[5], 3))
        if mine != ref:
            mism.append((f"{a} · {b}", mine, ref))
    mt = re.search(r"쌍 8개 상호 오답 합 \d+ → (\d+) \| 전체 오답 \d+ → (\d+)", sec)
    ref_tot = (int(mt.group(1)), int(mt.group(2)))
    tot0 = (sum(PS[("M2", "BASE", a, b)][0] for a, b in PAIRS), int((PR[("H4", "BASE")]["M2"] != y).sum()))
    ok6 = not mism and ref_tot == tot0
    log(f"  R6 BASE 8쌍 줄(Sinkhorn 전) vs {ref_log.relative_to(ROOT)} 'v11 게이트 뒤' (8쌍 × 6개 값, 소수 셋째 자리) + "
        f"(8쌍 합, 전체 오답) {ref_tot} vs {tot0} (기대 (418, 966)) -> {'같음' if ok6 else '다름 (기록만)'}"
        + (f" | 다른 줄 {mism}" if mism else ""))

    # ------------------------------------------------------------ 10. recall
    log(f"\n== 10. 라벨별 SK recall (H4, BASE → RES_L → RES_S)과 변화(RES_S − BASE) {el()}")
    rec = lambda p, i: float((p[y == i] == i).mean())  # noqa: E731
    for i in range(K):
        v = [rec(PR[("H4", an)]["SK"], i) for an in ORD]
        log(f"  {LABELS[i]:22s} " + " → ".join(f"{x:.3f}" for x in v) + f" ({v[2] - v[0]:+.3f})")

    # ------------------------------------------------------------ 11. 문체 LR 계수
    log(f"\n== 11. 문체 LR 계수 (C {C_FIX}, 표준화 뒤): 회사별 |w| 클래스 평균의 fold 평균 상위 5개 (참고) {el()}")
    for F in FAM_ORDER:
        cf = np.mean([np.abs(c).mean(0) for c in ST["coef"][F]], axis=0)
        top = np.argsort(-cf)[:5]
        log(f"  {F}: " + ", ".join(f"{FEATS[j]} {cf[j]:.3f}" for j in top) + f" | 27개 평균 {cf.mean():.3f}")

    # ------------------------------------------------------------ 12. 저장
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sv = dict(ids=D["ids"], y=y, fold=fold, stylo=S, grid=np.array(A_GRID), c=np.array(C_FIX), quick=np.array(QUICK),
              selftest=np.array(SELF), fam_order=np.array(FAM_ORDER))
    for F in FAM_ORDER:
        sv[f"s_{F}"] = sF[F]
    for dn in ("H4", "C0", "v10"):
        sv[f"G_{dn}"] = G[dn]
    for dn, an in JOBS:
        pk = PK[(dn, an)]
        sv[f"alpha_folds_{an}_{dn}"] = np.array(pk["picks"])
        sv[f"alpha_full_{an}_{dn}"] = np.array(pk["full"])
        sv[f"R_nested_{an}_{dn}"] = pk["R_nested"]
    np.savez_compressed(OUT, **sv)
    log(f"\n== 12. 저장: {OUT} (키 {sorted(sv)}) {el()}")

    # ------------------------------------------------------------ 판정 입력
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){tag} {el()}")
    v1, lo1, hi1, p1 = NUM[("H4", "RES_S", "BASE", "SK")]
    f1 = int((FD[("H4", "RES_S", "BASE", "SK")] > 0).sum())
    c1 = v1 >= 0.0040 and p1 >= 0.90 and f1 >= 4
    v2 = NUM[("H4", "RES_S", "RES_L", "SK")][0]
    pre = [(PS[("M2", "BASE", a, b)][0], PS[("M2", "RES_S", a, b)][0]) for a, b in TARGET]
    red = sum(s < b0 for b0, s in pre)
    sb, ss = sum(b0 for b0, _ in pre), sum(s for _, s in pre)
    c5 = red >= 3 and ss < sb
    g1 = NUM[("C0", "RES_S", "BASE", "SK")][0]
    g2 = NUM[("v10", "RES_S", "BASE", "SK")][0]
    log(f"  C1 H4 Δ_SK(RES_S − BASE) {v1:+.4f} ({v1:+.6f}) [{lo1:+.4f}, {hi1:+.4f}] (≥ +0.0040), P(Δ>0) {p1:.3f} (≥ 0.90), "
        f"Δ>0 fold {f1}/5 (≥ 4/5) -> {tf(c1)}")
    log(f"  C2 H4 Δ_SK(RES_S − RES_L) {v2:+.4f} ({v2:+.6f}) (> 0) -> {tf(v2 > 0)}")
    log(f"  C5 목표 쌍 5개 중 Sinkhorn 전(R_nested) 상호 오답이 BASE보다 줄어든 쌍 {red}/5 ("
        + ", ".join(f"{a} · {b} {b0} → {s}" for (a, b), (b0, s) in zip(TARGET, pre))
        + f"), 5쌍 합 {sb} → {ss} (≥ 3/5 이고 합이 줄어듦) -> {tf(c5)}")
    log(f"  G1 C0 DeBERTa(블렌드·게이트·nested α 다시) Δ_SK(RES_S − BASE) {g1:+.4f} ({g1:+.6f}) (≥ 0) -> {tf(g1 >= 0)}")
    log(f"  G2 v10 DeBERTa(블렌드·게이트·nested α 다시) Δ_SK(RES_S − BASE) {g2:+.4f} ({g2:+.6f}) (≥ −0.0020) -> "
        f"{tf(g2 >= -0.0020)}")
    log(f"  (기각 규칙 확인용) Δ_SK(RES_S − BASE) ≤ 0 -> {tf(v1 <= 0)} | Δ_SK(RES_S − RES_L) ≤ 0 -> {tf(v2 <= 0)} | "
        f"H4 RES_S nested α가 모든 fold에서 모두 0 -> {tf(all(sum(c) == 0 for c in PK[('H4', 'RES_S')]['picks']))}. "
        f"C3·C4는 sim_h11.log")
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
