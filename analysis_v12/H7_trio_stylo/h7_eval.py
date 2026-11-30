"""실험 12-H7 OOF 평가 (design.md 3~6장, 재현 점검 R1~R3·R5~R7). CPU만, 분기 재학습 없음.

v11 회사 게이트 뒤 1순위가 claude-fable-5 · glm-5.3 · glm-5.3-flash(TRIO)인 지문에서, 세 라벨 분포를
3-way LR(분기 log 확률 9개 + 문체 통계량 27개) 쪽으로 α 0.5만큼 옮깁니다(세 라벨 질량 보존).
블렌드·회사 게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음).
3-way 게이트·문체 함수는 h7lib.py(sim_h7.py와 공통). BOOT 생성 순서는 h3_eval.py 178~182행,
PAIRS·pair_stats는 analysis_v12/pair_table/pair_v10_v11.py에서 옮겨 썼습니다(두 파일 모두 import하지 않음).

사용: .venv/bin/python -I -W ignore analysis_v12/H7_trio_stylo/h7_eval.py [--nboot 1000] [--out out/v12/H7/trio_oof.npz]
      --quick: 점검용(bootstrap 100회, 출력 out/v12/H7/quick/). 숫자는 bootstrap 구간·P만 참고용이고 나머지는 본 실행과 같음.
      --selftest: α = 0으로 TRI_S·TRI_L·STY와 가드를 만들어 모든 Δ(점 추정, fold별)가 정확히 0인지 확인(design 6장 끝).
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_blend_w"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "analysis_v11/H1_assign"))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, fmt, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h7lib import (ALPHA, C_FIX, MODES, OTHER, TRIO, TRIO_NAMES, apply_trio, load_features_module,  # noqa: E402
                   load_train_text, notebook_stylo_raw, stylo_from_features, trio_spec)
from common import _lsm  # noqa: E402  (H1 common.py: logsumexp 식, R2용. import만)

DONE, FAIL = "### H7 평가 끝", "### H7 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()
QUICK, SELF = args.quick, args.selftest
NBOOT = args.nboot if args.nboot is not None else (100 if (QUICK or SELF) else 1000)
OUT = Path(args.out) if args.out else ROOT / ("out/v12/H7/selftest/trio_oof.npz" if SELF else
                                              "out/v12/H7/quick/trio_oof.npz" if QUICK else "out/v12/H7/trio_oof.npz")
A_RUN = 0.0 if SELF else ALPHA          # 판정 α (selftest만 0)
TOL = 0.0005
K = len(LABELS)
A_TABLE = (0.25, 0.5, 0.75, 1.0)
C_TABLE = (0.1, 0.3, 1.0)
L2I = {l: i for i, l in enumerate(LABELS)}
# pair_v10_v11.py에서 옮김
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
TARGET = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash")]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, pid, folds, fold = D["y"], D["pid"], D["folds"], D["fold"]
    N = len(y)
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])  # noqa: E731
    per_fold = lambda pred: [ba(pred, b) for _, b in folds]  # noqa: E731
    pf_str = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731

    # BOOT: h4_eval.py와 같은 생성 순서 (h3_eval.py 178~182행에서 옮김. 프롬프트 150개 복원 추출, rng seed 0, 1,000회)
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

    tag = " — SELFTEST (α = 0)" if SELF else (" — QUICK 점검 (bootstrap 구간·P는 참고용)" if QUICK else "")
    log(f"== 0. 입력 {el()}{tag}")
    DEB = {"H4": load_deb(DEB_PATHS["H4"], D), "C0": load_deb(DEB_PATHS["C0"], D), "v10": D["deb_v10"]}
    log(f"  H4: {DEB_PATHS['H4']} | C0: {DEB_PATHS['C0']} | v10: analysis_v10/oof_v10.npz deb_logits")
    log(f"  n-gram·LoRA: analysis_v10/oof_v10.npz | fold: analysis_v4/oof_v4.npz | 지문 {N}개, 프롬프트 {len(prompts)}개 | "
        f"bootstrap {len(BOOT)}회 (seed 0){'' if len(BOOT) == 1000 else ' — 점검용'}")
    import sklearn
    log(f"  scikit-learn {sklearn.__version__} | TRIO {TRIO_NAMES} (번호 {TRIO}) | 3-way LR C {C_FIX}, max_iter 3000 | "
        f"판정 α {A_RUN} | 블렌드 {fmt(W_BASE)}")

    # ------------------------------------------------------------ 1. 문체 통계량과 R3
    log(f"\n== 1. 문체 통계량 27개와 R3 {el()}")
    train, csv = load_train_text(D["ids"], y, pid)
    F = load_features_module()
    S = stylo_from_features(train.text.tolist(), F)
    S_nb = notebook_stylo_raw()(train.text.tolist())
    r3 = float(np.abs(S.astype(np.float64) - S_nb.astype(np.float64)).max())
    ok3 = S.shape == (N, 27) and S_nb.shape == (N, 27) and r3 <= 1e-6
    FEATS = list(F.FEATURES)
    log(f"  text: {csv.relative_to(ROOT)} (v10 OOF ids 순서, {N}행) | 특성 {FEATS}")
    log(f"  R3 features.feats 27열(log1p) vs v11 노트북 셀 16 stylo_raw: 모양 {S.shape} / {S_nb.shape}, "
        f"최대 절대 차이 {r3:.3g} (기준 ≤ 1e-6) -> {'맞음' if ok3 else '틀림'}")

    # ------------------------------------------------------------ 2. BASE와 R1·R1b·R2
    log(f"\n== 2. BASE와 재현 점검 R1·R1b·R2 (허용 ±{TOL}) {el()}")
    BL = {dn: Blend(D["ng"], D["lora"], DEB[dn], y, folds) for dn in ("H4", "C0", "v10")}
    ok12 = True

    def chk(lab, v, ref):
        nonlocal ok12
        ok = abs(v - ref) <= TOL + 1e-12
        ok12 &= ok
        log(f"  {lab}: {v:.4f} (기대 {ref:.4f}) {'맞음' if ok else '틀림'}")
        return ok

    G = {dn: BL[dn].gate(BL[dn].blend(W_BASE)) for dn in BL}
    for rid, dn, refs in (("R1", "H4", (0.6342, 0.6420, 0.6446)), ("R1b", "v10", (0.6320, 0.6383, 0.6390))):
        b = BL[dn].blend(W_BASE)
        for lab, v, ref in zip(("M1 블렌드", "게이트 뒤(M2)", "게이트 + Sinkhorn(SK)"),
                               (ba(b.argmax(1)), ba(G[dn].argmax(1)), ba(sinkhorn_balance(G[dn]).argmax(1))), refs):
            chk(f"{rid} {dn} BASE {lab}", v, ref)
    for dn in BL:
        log(f"  온도 {dn}: {BL[dn].T}")
    # R2: docs/08 5.3절 (v10_followup.py 165~180행) — v10 DeBERTa, _lsm(logsumexp) Blend, TRI_L의 게이트 뒤 BA
    b10L = Blend(D["ng"], D["lora"], DEB["v10"], y, folds, lsm_fn=_lsm)
    G10L = b10L.gate(b10L.blend(W_BASE))
    sp10L = trio_spec(b10L.L, S, y, folds, pid, "TRI_L")["spec"]
    p0 = G10L.argmax(1)
    log(f"  R2 기준(_lsm) v10 게이트 뒤 BA {ba(p0):.4f} (v10_followup.log '게이트 뒤 0.6387')")
    for al, ref in zip(A_TABLE, (0.6390, 0.6379, 0.6398, 0.6383)):
        p = apply_trio(G10L, sp10L, al).argmax(1)
        chk(f"R2 v10 _lsm TRI_L α {al} 게이트 뒤", ba(p), ref)
        log(f"      바뀐 지문 {int((p != p0).sum())}, 고침 {int(((p == y) & (p0 != y)).sum())}, "
            f"망침 {int(((p != y) & (p0 == y)).sum())} (참고: v10_followup.log 50~53행)")
    if not (ok12 and ok3):
        log(f"  R1~R3: 틀림 있음\n{FAIL}: 재현 점검 어긋남 (R1·R1b·R2 {tf(ok12)}, R3 {tf(ok3)})")
        sys.exit(2)

    # ------------------------------------------------------------ 3. 3-way LR (fold 밖 학습)과 R5·R7
    log(f"\n== 3. 3-way LR (fold k 밖 TRIO 정답 행으로 학습, fold k에 predict_log_proba) {el()}")
    SP, G3 = {}, {}
    jobs = [("H4", m) for m in ("TRI_S", "TRI_L", "STY")] + [(dn, m) for dn in ("C0", "v10") for m in ("TRI_S", "TRI_L")]
    for dn, m in jobs:
        SP[(dn, m)] = trio_spec(BL[dn].L, S, y, folds, pid, m)
        G3[(dn, m)] = apply_trio(G[dn], SP[(dn, m)]["spec"], A_RUN)
        sp = SP[(dn, m)]["spec"]
        tr = np.isin(y, TRIO)
        nll = -sp[tr, np.searchsorted(TRIO, y[tr])].mean()
        acc = (sp[tr].argmax(1) == np.searchsorted(TRIO, y[tr])).mean()
        log(f"  [{dn} {m}] 입력 {MODES[m]} | fold별 학습 행 {SP[(dn, m)]['n_train']} | 정답 TRIO 행에서 spec NLL {nll:.4f}, "
            f"TRIO 안 정확도 {acc:.4f}")
    log(f"\n== 3b. 재현 점검 R5·R7 {el()}")
    leaks = [(k, f, n) for k, v in SP.items() for f, n in enumerate(v["leak"])]
    ok5 = all(n == 0 for *_, n in leaks)
    log(f"  R5 표준화·LR 학습 행과 예측 행의 prompt_id 교집합: 학습 {len(leaks)}번, 최대 {max(n for *_, n in leaks)}개 (기준 0) -> "
        f"{'맞음' if ok5 else '틀림'}")
    ok7 = True
    for key in jobs:
        g, g3 = G[key[0]], G3[key]
        app = np.isin(g.argmax(1), TRIO)
        dm = float(np.abs(logsumexp(g3[:, TRIO], 1) - logsumexp(g[:, TRIO], 1)).max())
        dn_ = float(np.abs(g3[~app] - g[~app]).max())
        do = float(np.abs(g3[:, OTHER] - g[:, OTHER]).max())
        ok = max(dm, dn_, do) <= 1e-9
        ok7 &= ok
        log(f"  R7 [{key[0]} {key[1]}] TRIO 질량(logsumexp) 차이 최대 {dm:.3g}, 적용 밖 행 차이 {dn_:.3g}, 다른 15열 차이 {do:.3g} "
            f"(기준 ≤ 1e-9) -> {'맞음' if ok else '틀림'}")
    log(f"  R1~R3·R5·R7: {'모두 맞음' if (ok5 and ok7) else '틀림 있음'}")
    if not (ok5 and ok7):
        log(f"{FAIL}: 재현 점검 어긋남 (R5 {tf(ok5)}, R7 {tf(ok7)})")
        sys.exit(2)

    # ------------------------------------------------------------ 4. 군별 BA
    log(f"\n== 4. 군별 OOF BA (M2 = 게이트 뒤 argmax, SK = 게이트 뒤 + Sinkhorn argmax (주)) {el()}")
    LP = {}
    for dn in BL:
        LP[(dn, "BASE")] = G[dn]
    for key in jobs:
        LP[key] = G3[key]
    PR = {k: dict(M2=v.argmax(1), SK=sinkhorn_balance(v).argmax(1)) for k, v in LP.items()}
    ARMS = {"H4": ["BASE", "TRI_S", "TRI_L", "STY"], "C0": ["BASE", "TRI_S"], "v10": ["BASE", "TRI_S"]}
    log(f"  {'DeBERTa':8s} {'군':6s} {'M2':>7s} {'SK':>7s} | M2 fold별 | SK fold별")
    for dn in ARMS:
        for an in ARMS[dn]:
            p = PR[(dn, an)]
            log(f"  {dn:8s} {an:6s} {ba(p['M2']):7.4f} {ba(p['SK']):7.4f} | {pf_str(per_fold(p['M2']))} | {pf_str(per_fold(p['SK']))}")
    log("  군별 95% 구간 (bootstrap):")
    for dn in ARMS:
        for an in ARMS[dn]:
            log(f"    {dn} {an}: M2 {ci(PR[(dn, an)]['M2'])} | SK {ci(PR[(dn, an)]['SK'])}")

    # ------------------------------------------------------------ 5. Δ
    log(f"\n== 5. 차이 Δ (같은 행에서 짝지은 BA 차이): 점 추정 [95% 구간] P(Δ>0) "
        f"(프롬프트 150개 paired bootstrap {len(BOOT)}회, seed 0) | fold별 Δ | Δ>0 fold 수 {el()}")
    NUM, FD = {}, {}
    DIFFS = [("H4", "TRI_S", "BASE"), ("H4", "TRI_L", "BASE"), ("H4", "TRI_S", "TRI_L"), ("H4", "STY", "BASE"),
             ("C0", "TRI_S", "BASE"), ("v10", "TRI_S", "BASE")]
    for dn, a, b in DIFFS:
        log(f"  [{dn}: {a} − {b}]")
        for key in ("SK", "M2"):
            pa, pb = PR[(dn, a)][key], PR[(dn, b)][key]
            v, lo, hi, p = NUM[(dn, a, b, key)] = paired_num(pa, pb)
            fd = FD[(dn, a, b, key)] = np.array(per_fold(pa)) - np.array(per_fold(pb))
            log(f"    {key}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | fold별 Δ "
                + " / ".join(f"{x:+.4f}" for x in fd) + f" | Δ>0 fold {int((fd > 0).sum())}/5")

    if SELF:
        log(f"\n== SELFTEST (α = 0): 모든 Δ가 정확히 0인지 {el()}")
        bad = [(k, NUM[k][0]) for k in NUM if NUM[k][0] != 0] + [(k, FD[k].tolist()) for k in FD if (FD[k] != 0).any()]
        same = all((PR[(dn, a)][m] == PR[(dn, "BASE")][m]).all() for dn, a, b in DIFFS if b == "BASE" for m in ("M2", "SK"))
        gmax = max(float(np.abs(G3[k] - G[k[0]]).max()) for k in jobs)
        log(f"  Δ 점 추정 {len(NUM)}개·fold별 Δ {len(FD)}줄 중 0 아님 {len(bad)}개 {bad[:5]} | 예측이 BASE와 모두 같음 {tf(same)} | "
            f"G3 − G 최대 절대 차이 {gmax:.3g}")
        if bad or not same:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
        log("  selftest 통과")

    # ------------------------------------------------------------ 6. 지문 단위 표 (H4)
    log(f"\n== 6. 지문 단위 표 (H4) {el()}")
    g = G["H4"]
    app = np.isin(g.argmax(1), TRIO)
    log(f"  적용 행(G 1순위가 TRIO) {int(app.sum())}개, 그중 정답이 TRIO {int((app & np.isin(y, TRIO)).sum())}개 | "
        f"정답이 TRIO인 행 {int(np.isin(y, TRIO).sum())}개")
    for an in ("TRI_S", "TRI_L", "STY"):
        for key in ("M2", "SK"):
            pb, pa = PR[("H4", "BASE")][key], PR[("H4", an)][key]
            ch = pa != pb
            okb, oka = pb == y, pa == y
            log(f"  [{an} {key}] 바뀐 지문 {int(ch.sum())}개: 고침(BASE 오답 → 정답) {int((ch & ~okb & oka).sum())}, "
                f"망침(BASE 정답 → 오답) {int((ch & okb & ~oka).sum())}, 둘 다 오답 {int((ch & ~okb & ~oka).sum())}"
                + (f" | 적용 밖 행에서 바뀐 지문 {int((ch & ~app).sum())}" if key == "M2" else ""))
    tr = np.isin(y, TRIO)
    yt = np.searchsorted(TRIO, y[tr])
    tacc = lambda lp: float((lp[tr][:, TRIO].argmax(1) == yt).mean())  # noqa: E731
    log(f"  TRIO 안 정확도(정답 TRIO {int(tr.sum())}행에서 세 열 argmax): 블렌드 {tacc(BL['H4'].blend(W_BASE)):.4f}, "
        f"G {tacc(g):.4f}, spec TRI_S {float((SP[('H4', 'TRI_S')]['spec'][tr].argmax(1) == yt).mean()):.4f} / "
        f"TRI_L {float((SP[('H4', 'TRI_L')]['spec'][tr].argmax(1) == yt).mean()):.4f} / "
        f"STY {float((SP[('H4', 'STY')]['spec'][tr].argmax(1) == yt).mean()):.4f}, "
        f"G3 TRI_S {tacc(G3[('H4', 'TRI_S')]):.4f} / TRI_L {tacc(G3[('H4', 'TRI_L')]):.4f}")
    log("  TRIO 안 정확도, 적용 행 중 정답 TRIO만: "
        + ", ".join(f"{nm} {float((lp[app & tr][:, TRIO].argmax(1) == np.searchsorted(TRIO, y[app & tr])).mean()):.4f}"
                    for nm, lp in (("G", g), ("G3 TRI_S", G3[("H4", "TRI_S")]), ("G3 TRI_L", G3[("H4", "TRI_L")]))))

    # ------------------------------------------------------------ 7. 쌍 표 (pair_v10_v11.py pair_stats 옮김)
    def pair_stats(lp, p, a, b):
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, ra, rb, auc

    log(f"\n== 7. 쌍 표 (H4, BASE → TRI_L → TRI_S): 상호 오답(A→B + B→A), A→B / B→A, recall A, recall B, "
        f"쌍 AUC(A·B 정답 행에서 log p(A) − log p(B)) {el()}")
    PS = {}
    SKLP = {an: sinkhorn_balance(LP[("H4", an)]) for an in ("BASE", "TRI_L", "TRI_S")}
    for key in ("M2", "SK"):
        lab = "게이트 뒤 (G 또는 G3, Sinkhorn 전)" if key == "M2" else "게이트 뒤 + Sinkhorn (참고)"
        for title, plist in (("목표 쌍 3개", TARGET), ("8쌍", PAIRS)):
            log(f"  [{key}: {lab}] {title}")
            log("  | 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
            log("  |---|---|---|---|---|---|")
            for a, b in plist:
                s = []
                for an in ("BASE", "TRI_L", "TRI_S"):
                    lp = LP[("H4", an)] if key == "M2" else SKLP[an]
                    s.append(PS.setdefault((key, an, a, b), pair_stats(lp, PR[("H4", an)][key], a, b)))
                log(f"  | {a} · {b} | {s[0][0]} → {s[1][0]} → {s[2][0]} ({s[2][0] - s[0][0]:+d}) | "
                    + " → ".join(f"{x[1]}/{x[2]}" for x in s) + " | " + " → ".join(f"{x[3]:.3f}" for x in s) + " | "
                    + " → ".join(f"{x[4]:.3f}" for x in s) + " | " + " → ".join(f"{x[5]:.3f}" for x in s)
                    + f" ({s[2][5] - s[0][5]:+.3f}) |")
            if plist is PAIRS:
                tot = [sum(PS[(key, an, a, b)][0] for a, b in PAIRS) for an in ("BASE", "TRI_L", "TRI_S")]
                wr = [int((PR[("H4", an)][key] != y).sum()) for an in ("BASE", "TRI_L", "TRI_S")]
                log(f"  8쌍 상호 오답 합 {' → '.join(map(str, tot))} | 전체 오답 {' → '.join(map(str, wr))}")

    # R6: BASE 8쌍 줄(게이트 뒤) vs pair_v10_v11.log "v11 게이트 뒤" (pair_h3.py 방식, 기록만)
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
    log(f"  R6 BASE 8쌍 줄(게이트 뒤) vs {ref_log.relative_to(ROOT)} 'v11 게이트 뒤' (8쌍 × 6개 값, 소수 셋째 자리) + "
        f"(8쌍 합, 전체 오답) {ref_tot} vs {tot0} -> {'같음' if ok6 else '다름 (기록만)'}" + (f" | 다른 줄 {mism}" if mism else ""))

    # ------------------------------------------------------------ 8. recall
    log(f"\n== 8. 라벨 recall (H4) {el()}")
    rec = lambda p, i: float((p[y == i] == i).mean())  # noqa: E731
    for i in TRIO:
        log(f"  {LABELS[i]:16s} M2 " + " → ".join(f"{rec(PR[('H4', an)]['M2'], i):.3f}" for an in ("BASE", "TRI_L", "TRI_S"))
            + " | SK " + " → ".join(f"{rec(PR[('H4', an)]['SK'], i):.3f}" for an in ("BASE", "TRI_L", "TRI_S"))
            + "  (BASE → TRI_L → TRI_S)")
    dr = {i: rec(PR[("H4", "TRI_S")]["SK"], i) - rec(PR[("H4", "BASE")]["SK"], i) for i in OTHER}
    dr_mean = float(np.mean(list(dr.values())))
    log(f"  TRIO 밖 15라벨 SK recall 변화(TRI_S − BASE) 평균 {dr_mean:+.4f} | 라벨별: "
        + ", ".join(f"{LABELS[i]} {v:+.3f}" for i, v in dr.items()))
    drL = float(np.mean([rec(PR[("H4", "TRI_L")]["SK"], i) - rec(PR[("H4", "BASE")]["SK"], i) for i in OTHER]))
    log(f"  참고: TRI_L − BASE 15라벨 SK recall 변화 평균 {drL:+.4f}")

    # ------------------------------------------------------------ 9. α 표, nested α, C 표 (참고)
    log(f"\n== 9. 참고 표 (판정에 안 씀) {el()}")
    base_sk, base_m2 = PR[("H4", "BASE")]["SK"], PR[("H4", "BASE")]["M2"]
    log(f"  α 표 (H4, C {C_FIX}): α, M2, SK, Δ_SK(− BASE) | BASE M2 {ba(base_m2):.4f}, SK {ba(base_sk):.4f}")
    ATAB = {}
    for m in ("TRI_S", "TRI_L"):
        for al in A_TABLE:
            g3 = apply_trio(g, SP[("H4", m)]["spec"], al)
            ATAB[(m, al)] = (g3, g3.argmax(1), sinkhorn_balance(g3).argmax(1))
            log(f"    {m} α {al:.2f}: M2 {ba(ATAB[(m, al)][1]):.4f}, SK {ba(ATAB[(m, al)][2]):.4f}, "
                f"Δ_SK {ba(ATAB[(m, al)][2]) - ba(base_sk):+.4f} | SK fold별 {pf_str(per_fold(ATAB[(m, al)][2]))}")
    log("  nested α: fold k를 뺀 4개 fold의 SK BA가 가장 높은 α(같으면 작은 α)를 fold k에 적용, 이어 붙인 G3 → M2, Sinkhorn → SK")
    for m in ("TRI_S", "TRI_L"):
        picks, nlp = [], np.zeros((N, K))
        for a, b in folds:
            i = int(np.argmax([ba(ATAB[(m, al)][2], a) for al in A_TABLE]))
            picks.append(A_TABLE[i])
            nlp[b] = ATAB[(m, A_TABLE[i])][0][b]
        nm2, nsk = nlp.argmax(1), sinkhorn_balance(nlp).argmax(1)
        log(f"    {m}: 고른 α fold별 {picks} | M2 {ba(nm2):.4f} (Δ {ba(nm2) - ba(base_m2):+.4f}), "
            f"SK {ba(nsk):.4f} (Δ {ba(nsk) - ba(base_sk):+.4f})")
    log(f"  C 표 (H4, α {ALPHA}): C, M2, SK, Δ_SK(− BASE)")
    for m in ("TRI_S", "TRI_L"):
        for C in C_TABLE:
            sp = SP[("H4", m)]["spec"] if C == C_FIX else trio_spec(BL["H4"].L, S, y, folds, pid, m, C=C)["spec"]
            g3 = apply_trio(g, sp, ALPHA)
            m2, sk = g3.argmax(1), sinkhorn_balance(g3).argmax(1)
            log(f"    {m} C {C}: M2 {ba(m2):.4f}, SK {ba(sk):.4f}, Δ_SK {ba(sk) - ba(base_sk):+.4f}")

    # ------------------------------------------------------------ 10. 문체 계수
    log(f"\n== 10. TRI_S LR 계수 (H4, C {C_FIX}): |w| 세 클래스 평균의 fold 평균 {el()}")
    cf = np.mean([np.abs(c).mean(0) for c in SP[("H4", "TRI_S")]["coef"]], axis=0)
    names = [f"{k}:{LABELS[i]}" for k in ("ng", "lora", "deb") for i in TRIO] + FEATS
    top = np.argsort(-cf[9:])[:5] + 9
    log("  문체 27개 상위 5개: " + ", ".join(f"{names[j]} {cf[j]:.3f}" for j in top))
    log("  참고 로짓 9개: " + ", ".join(f"{names[j]} {cf[j]:.3f}" for j in range(9)))
    log(f"  참고 문체 27개 |w| 평균 {cf[9:].mean():.3f}, 로짓 9개 |w| 평균 {cf[:9].mean():.3f} (문체는 표준화 뒤, 로짓은 원값)")

    # ------------------------------------------------------------ 11. 저장
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sv = dict(ids=D["ids"], y=y, fold=fold, stylo=S, trio=np.array(TRIO), alpha=np.array(A_RUN), c=np.array(C_FIX),
              quick=np.array(QUICK), selftest=np.array(SELF))
    for dn in ("H4", "C0", "v10"):
        sv[f"G_{dn}"] = G[dn]
        for m in ("TRI_S", "TRI_L", "STY"):
            if (dn, m) in SP:
                sv[f"spec_{m}_{dn}"] = SP[(dn, m)]["spec"]
                sv[f"G3_{m}_{dn}"] = G3[(dn, m)]
    np.savez_compressed(OUT, **sv)
    log(f"\n== 11. 저장: {OUT} (키 {sorted(sv)}) {el()}")

    # ------------------------------------------------------------ 판정 입력
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){tag} {el()}")
    v1, lo1, hi1, p1 = NUM[("H4", "TRI_S", "BASE", "SK")]
    f1 = int((FD[("H4", "TRI_S", "BASE", "SK")] > 0).sum())
    c1 = v1 >= 0.0030 and p1 >= 0.90 and f1 >= 4
    v2 = NUM[("H4", "TRI_S", "TRI_L", "SK")][0]
    red = sum(PS[("M2", "TRI_S", a, b)][0] < PS[("M2", "BASE", a, b)][0] for a, b in TARGET)
    g1 = NUM[("C0", "TRI_S", "BASE", "SK")][0]
    g2 = NUM[("v10", "TRI_S", "BASE", "SK")][0]
    log(f"  C1 H4 Δ_SK(TRI_S − BASE) {v1:+.4f} ({v1:+.6f}) [{lo1:+.4f}, {hi1:+.4f}] (≥ +0.0030), P(Δ>0) {p1:.3f} (≥ 0.90), "
        f"Δ>0 fold {f1}/5 (≥ 4/5) -> {tf(c1)}")
    log(f"  C2 H4 Δ_SK(TRI_S − TRI_L) {v2:+.4f} ({v2:+.6f}) (> 0) -> {tf(v2 > 0)}")
    log(f"  C5 목표 쌍 3개 중 게이트 뒤(G3) 상호 오답이 BASE보다 줄어든 쌍 {red}/3 ("
        + ", ".join(f"{a} · {b} {PS[('M2', 'BASE', a, b)][0]} → {PS[('M2', 'TRI_S', a, b)][0]}" for a, b in TARGET)
        + f") (≥ 2/3) -> {tf(red >= 2)}")
    log(f"  C6 TRIO 밖 15라벨 SK recall 평균 변화(TRI_S − BASE) {dr_mean:+.4f} ({dr_mean:+.6f}) (≥ −0.0030) -> "
        f"{tf(dr_mean >= -0.0030)}")
    log(f"  G1 C0 DeBERTa(블렌드·게이트·3-way LR 다시) Δ_SK(TRI_S − BASE) {g1:+.4f} ({g1:+.6f}) (≥ 0) -> {tf(g1 >= 0)}")
    log(f"  G2 v10 DeBERTa(블렌드·게이트·3-way LR 다시) Δ_SK(TRI_S − BASE) {g2:+.4f} ({g2:+.6f}) (≥ −0.0020) -> "
        f"{tf(g2 >= -0.0020)}")
    log(f"  (기각 규칙 확인용) Δ_SK(TRI_S − BASE) ≤ 0 -> {tf(v1 <= 0)} | Δ_SK(TRI_S − TRI_L) ≤ 0 -> {tf(v2 <= 0)}. "
        f"C3·C4는 sim_h7.log")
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
