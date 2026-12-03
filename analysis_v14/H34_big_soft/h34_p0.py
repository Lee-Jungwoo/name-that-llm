"""실험 14-H34 nested 선택(3.3) + m 18 OOF 표(5.3) + P0(6장) + 재현 점검 R1·R2·R4·R5·R6·R7. CPU만.

1. R1: v11 M1 / 게이트 뒤 / SK.
2. nested 선택 draw 0·1·2 → out/v14/H34/sel_d{0,1,2}.json. 로그에 군(SEL·HARD·SOFT_ALL·SEL_nc)마다 fold별 후보 표
   (학습 시나리오 11개 Δ_s, mean, min, 가능 여부), 고른 값, full.
3. R4: fold f 지문 y를 섞어(seed 100 + f) 다시 골라도 같은 후보 (SEL·HARD·SOFT_ALL·SEL_nc, 5 fold, draw 0).
4. m 18 G2 경로 OOF (5.3): 2,699행, 묶음 = fast_clusters(train text, 0.9). R5·R5b·R6·R7, selftest면 R2.
5. P0 (6장): P6(m18, m12, m9, m6, m3, mvar) + W0.3(merge_m6/m9/m12/m18_f0.3), 새 난수 default_rng([crc32("h29_" + 이름), seed]),
   R 40 (m18·merge_m18_f0.3은 1), 군 BASE·SEL·HARD. P0-a: W0.3 평균 Δ 최솟값 < −0.003, P0-b: P6 Δ̄ ≤ 0.
판정 숫자는 out/v14/H34/h34_p0.json (selftest는 out/v14/H34/selftest/). 로그 끝(끝 표시 앞)에 'P0 통과' 또는 'P0 거짓'.

사용: .venv/bin/python -I -W ignore analysis_v14/H34_big_soft/h34_p0.py [--selftest]
      --selftest: 모든 후보를 ZERO로 → 할당 군 = 짝 (R2)
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h34lib import (ALL_CANDS, ARMS_ALL, CLUSTER_DISTANCE, EVAL_R, GROUP_CANDS, GROUPS, K, LABELS, OUT, REF_OF,  # noqa: E402
                    SINKHORN, TRAIN_SCEN, Assigner, Sampler, Selector34, arm_preds, assign_one, bas, cluster_groups,
                    cname, eval_plain_sample, eval_rng, fast_clusters, load_all, load_h29_sel, path_lp, save_sel,
                    sinkhorn_balance, variant_pred)

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
SELF = args.selftest
ODIR = OUT / "selftest" if SELF else OUT
DONE, FAIL = "### H34 P0 끝", "### H34 P0 실패"
T0 = time.time()
TOL = 0.0005
P6 = ("m18", "m12", "m9", "m6", "m3", "mvar")
W03 = ("merge_m6_f0.3", "merge_m9_f0.3", "merge_m12_f0.3", "merge_m18_f0.3")
P0_SCEN = P6 + W03
P0_ARMS = ["BASE", "SEL", "HARD"]
R1_SCEN = ("m18", "merge_m18_f0.3")


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def fail(msg):
    log(f"{FAIL}: {msg}")
    sys.exit(2)


def log_table(tabs, g, f):
    lab = "full" if f is None else f"f{f}"
    log(f"    [{g} {lab}] 후보 | Δ_s (" + ", ".join(TRAIN_SCEN) + ") | mean | min | 가능")
    for c, d, m, mn, ok in tabs[(g, f)]:
        log(f"      {cname(c):12s} | " + " ".join(f"{x:+.4f}" for x in d) + f" | {m:+.5f} | {mn:+.5f} | {'가능' if ok else '불가'}")


def main():
    ODIR.mkdir(parents=True, exist_ok=True)
    log(f"== 0. 입력 {el()}{' — SELFTEST (모든 후보 ZERO)' if SELF else ''}")
    X = load_all()
    G, BL, y, fold, PROMPT, TEXT = X["G"], X["BL"], X["y"], X["fold"], X["PROMPT"], X["TEXT"]
    N = len(y)
    H29KA = load_h29_sel()
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개")
    for g in GROUPS:
        log(f"  {g} 후보 {len(GROUP_CANDS[g])}개 (순서 = 동률 우선순위): " + ", ".join(cname(c) for c in GROUP_CANDS[g]))
    log(f"  H29 SEL fold별 (k, a) (out/v14/H29/sel_d0.json): " + " / ".join(f"k{int(k)} a{a:g}" for k, a in H29KA))
    sk = lambda S: sinkhorn_balance(S, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])

    # ------------------------------------------------------------ R1
    log(f"\n== 1. 재현 점검 R1 {el()}")
    r1v = dict(M1=bas(y, BL.argmax(1)), gate=bas(y, G.argmax(1)), SK=bas(y, sk(G).argmax(1)))
    r1 = all(abs(r1v[k] - v) <= TOL for k, v in dict(M1=0.6342, gate=0.6420, SK=0.6446).items())
    log(f"  R1 v11 M1 / 게이트 뒤 / SK: {r1v['M1']:.4f} / {r1v['gate']:.4f} / {r1v['SK']:.4f} "
        f"(기대 0.6342 / 0.6420 / 0.6446 ± {TOL}) -> {'맞음' if r1 else '틀림'}")
    if not r1:
        fail("재현 점검 R1 어긋남")

    # ------------------------------------------------------------ 2. nested 선택
    sm = Sampler(y, PROMPT, TEXT)
    SELS, PD = {}, {}
    for draw in (0, 1, 2):
        log(f"\n== 2.{draw} nested 선택 draw {draw} (3.3·3.4: 학습 표본 default_rng([crc32('tr34_' + 이름), seed + 1000·{draw}])) {el()}")
        sel = Selector34(G, y, fold, sm, draw, selftest=SELF)
        nrow = {nm: int(np.mean([len(s["rows"]) for s in sel.samples if s["name"] == nm])) for nm in TRAIN_SCEN}
        log(f"  학습 표본 {len(sel.samples)}개, 지문 합 {sum(len(s['rows']) for s in sel.samples):,} (표본 평균 행 수: "
            + ", ".join(f"{k} {v}" for k, v in nrow.items()) + ")")
        sel.precompute()
        log(f"  후보 예측 계산 끝 (후보 {len(ALL_CANDS)}개 × 표본 {len(sel.samples)}개) {el()}")
        picks, full, tabs = sel.select()
        save_sel(ODIR / f"sel_d{draw}.json", draw, picks, full, tabs, SELF)
        SELS[draw], PD[draw] = sel, (picks, full, tabs)
        log(f"  후보 표: 칸 Δ_s(c) = BA_s(c) − BA_s(ZERO), 학습 시나리오 s의 fold ≠ f 지문 이어 붙인 BA. 가능 = min ≥ −0.002 (SEL_nc는 제약 없음)")
        for g in GROUPS:
            for f in list(range(5)) + [None]:
                log_table(tabs, g, f)
        for g in GROUPS:
            log(f"  고른 후보 {g} (draw {draw}): " + " / ".join(cname(c) for c in picks[g]) + f" | full {cname(full[g])}")
        log(f"  (k_big, τ)_full (SEL, 커널용, 판정 안 씀): {cname(full['SEL'])}")

    # ------------------------------------------------------------ R4
    log(f"\n== 3. 재현 점검 R4 (nested 누수: fold f 지문 y를 섞어(seed 100 + f) 다시 고름, draw 0) {el()}")
    sel0, (picks0, full0, _) = SELS[0], PD[0]
    diff = []
    for f in range(5):
        yv = y.copy()
        idx = np.where(fold == f)[0]
        yv[idx] = np.random.default_rng(100 + f).permutation(y[idx])
        for g in GROUPS:
            c, _ = sel0.pick(g, f, yv)
            if c != picks0[g][f]:
                diff.append((g, f, cname(c), cname(picks0[g][f])))
    r4 = not diff
    log(f"  다시 고른 후보가 다른 (군, fold): {diff if diff else '없음'} (군 {list(GROUPS)} × 5 fold, 기준 0개) -> {'맞음' if r4 else '틀림'}")
    if not r4:
        fail("재현 점검 R4 어긋남")
    PICKS = {g: picks0[g] for g in GROUPS}
    for d in (1, 2):
        PICKS[f"SEL_d{d}"] = PD[d][0]["SEL"]
    if SELF:
        nz = [(a, f) for a, v in PICKS.items() for f, c in enumerate(v) if c[0] != "Z"]
        log(f"  SELFTEST: ZERO가 아닌 고른 후보 {nz if nz else '없음'}")
        if nz:
            fail("재현 점검 R2 어긋남 (selftest인데 ZERO가 아닌 후보를 고름)")
    for a, v in PICKS.items():
        log(f"  {a:8s}: " + " / ".join(cname(c) for c in v))

    # ------------------------------------------------------------ 4. m 18 (5.3)
    cl18 = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    sz = pd.Series(cl18).value_counts()
    log(f"\n== 4. m 18 G2 경로 OOF (5.3): 2,699행, 묶음 {len(sz)}개 (크기 1 {(sz == 1).sum()}개, 2~11 {((sz >= 2) & (sz <= 11)).sum()}개, "
        f"12~14 {((sz >= 12) & (sz <= 14)).sum()}개, 15~17 {((sz >= 15) & (sz <= 17)).sum()}개, 18 {(sz == 18).sum()}개, "
        f"18 초과 {(sz > 18).sum()}개) {el()}")
    _, n18 = cluster_groups(cl18)
    log(f"  지문 수: n_c ≥ 12 {(n18 >= 12).sum()}개, ≥ 15 {(n18 >= 15).sum()}개, ≥ 18 {(n18 >= 18).sum()}개")
    preds, info = arm_preds(ARMS_ALL, G, fold, cl18, PROMPT, PICKS, H29KA, selftest=SELF)
    r2 = True
    if SELF:
        nz = {f"{a}−{b}": int((preds[a] != preds[b]).sum()) for a, b in REF_OF.items()}
        r2 = all(v == 0 for v in nz.values())
        log(f"  R2 SELFTEST (m18): 짝의 예측이 다른 지문 " + ", ".join(f"{k} {v}" for k, v in nz.items()) + f" (기준 모두 0) -> {'맞음' if r2 else '틀림'}")
        if not r2:
            fail("재현 점검 R2 어긋남 (m18)")
    prompts = np.unique(PROMPT)
    rows_of = {p: np.where(PROMPT == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)]
    folds = [np.where(fold == k)[0] for k in range(5)]

    def paired(pb, pa):  # h29_p0.py paired와 같음
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        fd = [bas(y[b], pb[b]) - bas(y[b], pa[b]) for b in folds]
        return dict(v=bas(y, pb) - bas(y, pa), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                    p=float(np.mean(d > 0)), fd=[float(x) for x in fd], npos=int(sum(x > 0 for x in fd)))

    def qline(q):
        return (f"{q['v']:+.4f} ({q['v']:+.6f}) [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 "
                + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5")

    log(f"  BASE BA {bas(y, preds['BASE']):.4f}, BASE_or BA {bas(y, preds['BASE_or']):.4f}, H29 BA {bas(y, preds['H29']):.4f}")
    log("  | 군 − 짝 | BA | Δ [95% 구간] P(Δ>0) fold별 Δ | 바뀜 | 고침 / 망침 |")
    PAIRS18 = [(a, "BASE") for a in ("SEL", "HARD", "SOFT_ALL", "V1", "SEL_nc", "SEL_d1", "SEL_d2", "H29", "H29+SEL")] \
        + [("SEL_or", "BASE_or"), ("BASE_or", "BASE"), ("H29+SEL", "H29"), ("SEL", "HARD"), ("SEL", "SOFT_ALL")]
    M18 = {}
    for a, b in PAIRS18:
        q = paired(preds[a], preds[b])
        ch = preds[a] != preds[b]
        okb = preds[b] == y
        q["chg"], q["fix"], q["brk"] = int(ch.sum()), int((ch & (preds[a] == y) & ~okb).sum()), int((ch & okb & (preds[a] != y)).sum())
        q["ba"] = bas(y, preds[a])
        M18[f"{a}-{b}"] = q
        log(f"  | {a} − {b} | {q['ba']:.4f} | {qline(q)} | {q['chg']} | {q['fix']} / {q['brk']} |")
    for a in ("SEL", "HARD"):
        if a in info:
            log(f"  {a} 켜진 지문 (n_c ≥ k_big_fold) {int(info[a]['on'].sum())}개 / {N}개 ({info[a]['on'].mean():.4f})")
    pB = preds["BASE"]
    ch = preds["SEL"] != pB
    cnt = pd.Series([(LABELS[t], LABELS[o], LABELS[n]) for t, o, n in zip(y[ch], pB[ch], preds["SEL"][ch])]).value_counts()
    log("  [SEL] 바뀐 지문 쌍별 (정답, BASE 예측 → SEL 예측) 상위 10개: "
        + "; ".join(f"({t}, {o} → {n}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt.head(10).items()))

    # R5: SOFT(2, τ 1) = V5, HARD(2) = V1 (m18)
    L18 = path_lp(G, cl18)
    g18, _ = cluster_groups(cl18)
    p_v5, p_v1 = variant_pred("V5", L18, G, cl18, TEXT), variant_pred("V1", L18, G, cl18, TEXT)
    d5 = int((assign_one(L18, g18, ("S", 2, 1.0)) != p_v5).sum())
    d1 = int((assign_one(L18, g18, ("H", 2, 0.0)) != p_v1).sum())
    r5 = d5 == 0 and d1 == 0
    log(f"  R5 m18: SOFT(k 2, τ 1) − 11-H1 variant_pred V5 예측 다른 지문 {d5}개, HARD(k 2) − V1 {d1}개 (기준 0) "
        f"[V5가 BASE와 다른 지문 {int((p_v5 != L18.argmax(1)).sum())}개, V1 {int((p_v1 != L18.argmax(1)).sum())}개] -> {'맞음' if r5 else '틀림'}")
    if not r5:
        fail("재현 점검 R5 어긋남")
    # R5b: 묶음 한꺼번에 계산(capped_sinkhorn_batch) = 묶음마다 원함수 capped_sinkhorn (SOFT 후보 전부, m18·merge_m12_f0.3 seed 0)
    rows_b, mg_b = eval_plain_sample(sm, "merge_m12_f0.3", eval_rng("merge_m12_f0.3", 0))
    cl_b = sm.apply_merge(sm.clusters(rows_b), rows_b, mg_b)
    Lb = path_lp(G[rows_b], cl_b)
    gb, _ = cluster_groups(cl_b)
    d5b = 0
    for c in ALL_CANDS:
        if c[0] == "S":
            d5b += int((assign_one(L18, g18, c) != assign_one(L18, g18, c, batch=False)).sum())
            d5b += int((assign_one(Lb, gb, c) != assign_one(Lb, gb, c, batch=False)).sum())
    r5b = d5b == 0
    log(f"  R5b 묶음 한꺼번에 계산 = 묶음마다 원함수 capped_sinkhorn: SOFT 후보 {sum(c[0] == 'S' for c in ALL_CANDS)}개 × (m18, merge_m12_f0.3 seed 0) "
        f"예측 다른 지문 합 {d5b}개 (기준 0) -> {'맞음' if r5b else '틀림'}")
    if not r5b:
        fail("재현 점검 R5b 어긋남")
    # R6
    perm = np.random.default_rng(0).permutation(N)
    clp = fast_clusters(TEXT[perm].tolist(), CLUSTER_DISTANCE)
    ct = pd.crosstab(cl18[perm], clp).astype(bool)
    same_part = bool(ct.sum(1).max() == 1 and ct.sum(0).max() == 1)
    pp, _ = arm_preds(["SEL"], G[perm], fold[perm], clp, PROMPT[perm], PICKS, H29KA, selftest=SELF)
    back = np.empty_like(pp["SEL"])
    back[perm] = pp["SEL"]
    d6 = int((back != preds["SEL"]).sum())
    r6 = d6 == 0
    log(f"  R6 순서 무관: m18 행 순서를 섞어(seed 0) 묶음을 다시 만들고(분할 같음: {same_part}) 계산한 SEL 예측을 되돌린 값 − 원래 값: "
        f"다른 지문 {d6}개 (기준 0) -> {'맞음' if r6 else '틀림'}")
    if not r6:
        fail("재현 점검 R6 어긋남")
    # R7 (m18)
    bad7 = 0
    for a in ("SEL",):
        chg = preds[a] != preds["BASE"]
        bad7 += int((chg & ~info[a]["on"]).sum())
    log(f"  R7 크기 제한 (m18): SEL이 바꾼 지문 {int((preds['SEL'] != pB).sum())}개 중 n_c < k_big_fold(i)인 지문 {bad7}개 (기준 0) -> {tf(bad7 == 0)}")
    if bad7:
        fail("재현 점검 R7 어긋남 (m18)")

    # ------------------------------------------------------------ 5. P0
    log(f"\n== 5. P0 (6장): {', '.join(P0_SCEN)} (R {EVAL_R}, m18·merge_m18_f0.3은 1, 새 난수 default_rng([crc32('h29_' + 이름), seed])), "
        f"군 {P0_ARMS} {el()}")
    recs = []
    bad7p = 0
    for name in P0_SCEN:
        for seed in range(1 if name in R1_SCEN else EVAL_R):
            rows, merge = eval_plain_sample(sm, name, eval_rng(name, seed))
            cl = sm.apply_merge(sm.clusters(rows), rows, merge)
            yy = y[rows]
            pr, inf = arm_preds(P0_ARMS, G[rows], fold[rows], cl, PROMPT[rows], PICKS, H29KA, selftest=SELF)
            r = dict(scen=name, seed=seed, n=len(rows), ba_BASE=bas(yy, pr["BASE"]))
            okb = pr["BASE"] == yy
            for a in P0_ARMS[1:]:
                ch = pr[a] != pr["BASE"]
                r[f"ba_{a}"] = bas(yy, pr[a])
                r[f"d_{a}"] = r[f"ba_{a}"] - r["ba_BASE"]
                r[f"chg_{a}"] = int(ch.sum())
                r[f"fix_{a}"] = int((ch & (pr[a] == yy) & ~okb).sum())
                r[f"brk_{a}"] = int((ch & okb & (pr[a] != yy)).sum())
                r[f"on_{a}"] = float(inf[a]["on"].mean())
            bad7p += int(((pr["SEL"] != pr["BASE"]) & ~inf["SEL"]["on"]).sum())
            recs.append(r)
        log(f"  {name} 끝 {el()}")
    df = pd.DataFrame(recs)
    df.to_csv(ODIR / "p0_runs.csv", index=False)
    r7 = bad7 == 0 and bad7p == 0
    log(f"  R7 크기 제한 (P0 표본 전체): SEL이 바꾼 지문 중 n_c < k_big_fold(i)인 지문 {bad7p}개 (기준 0) -> {'맞음' if r7 else '틀림'}")
    if not r7:
        fail("재현 점검 R7 어긋남 (P0 표본)")
    if SELF:
        nz = int((df[[f"{p}_{a}" for a in P0_ARMS[1:] for p in ("d", "chg")]] != 0).to_numpy().sum())
        ok = nz == 0
        r2 = r2 and ok
        log(f"  R2 SELFTEST (P0 표본): SEL·HARD의 Δ·바뀐 지문 0 아닌 값 {nz}개 (기준 0) -> {'맞음' if ok else '틀림'}")
        if not ok:
            fail("재현 점검 R2 어긋남 (P0 표본)")
    g = df.groupby("scen", sort=False)
    log("  칸: 평균 BA BASE | 평균 Δ(군 − BASE) [반복 최소, 최대] Δ>0 비율 | 바뀜 (고침/망침) 반복 평균 | 켜진 지문 비율")
    S0 = {}
    for s in P0_SCEN:
        gg = g.get_group(s)
        cells = []
        for a in P0_ARMS[1:]:
            S0[(s, a)] = dict(d=float(gg[f"d_{a}"].mean()), fix=float(gg[f"fix_{a}"].mean()), brk=float(gg[f"brk_{a}"].mean()),
                              chg=float(gg[f"chg_{a}"].mean()), on=float(gg[f"on_{a}"].mean()))
            cells.append(f"{a} {gg[f'd_{a}'].mean():+.4f} ({gg[f'd_{a}'].mean():+.6f}) [{gg[f'd_{a}'].min():+.4f}, {gg[f'd_{a}'].max():+.4f}] "
                         f"{np.mean(gg[f'd_{a}'] > 0):.2f} | {gg[f'chg_{a}'].mean():.1f} ({gg[f'fix_{a}'].mean():.2f}/{gg[f'brk_{a}'].mean():.2f}) "
                         f"| 켜짐 {gg[f'on_{a}'].mean():.4f}")
        log(f"  {s:15s} BASE {gg.ba_BASE.mean():.4f} || " + " || ".join(cells))

    # ------------------------------------------------------------ P0 판별
    log(f"\n== 판정 입력 P0 (design 6장, 실행 전 고정. 판정은 S2) {el()}")
    log("  SEL 고른 (k_big, τ)_f: " + " / ".join(cname(c) for c in PICKS["SEL"]) + f" | full {cname(full0['SEL'])}")
    dbar = float(np.mean([S0[(s, "SEL")]["d"] for s in P6]))
    wmin_s = min(W03, key=lambda s: S0[(s, "SEL")]["d"])
    wmin = S0[(wmin_s, "SEL")]["d"]
    pa = wmin < -0.003
    pb = dbar <= 0
    fx = sum(S0[(s, "SEL")]["fix"] for s in P0_SCEN)
    bk = sum(S0[(s, "SEL")]["brk"] for s in P0_SCEN)
    log(f"  P0-a W0.3 평균 Δ(SEL − BASE) " + ", ".join(f"{s} {S0[(s, 'SEL')]['d']:+.4f} ({S0[(s, 'SEL')]['d']:+.6f})" for s in W03)
        + f"의 최솟값 {wmin:+.4f} ({wmin:+.6f}, {wmin_s}) < −0.003 -> {tf(pa)}")
    log(f"  P0-b P6 Δ̄(SEL − BASE) = (" + ", ".join(f"{s} {S0[(s, 'SEL')]['d']:+.4f}" for s in P6) + f")의 평균 {dbar:+.4f} ({dbar:+.6f}) ≤ 0 -> {tf(pb)}")
    log(f"  (참고) SEL 반복 평균 고침 합 {fx:.3f} / 망침 합 {bk:.3f} (P6 + W0.3)")
    hd = float(np.mean([S0[(s, "HARD")]["d"] for s in P6]))
    log(f"  (참고) HARD − BASE: P6 Δ̄ {hd:+.4f} ({hd:+.6f}), W0.3 " + ", ".join(f"{s} {S0[(s, 'HARD')]['d']:+.4f}" for s in W03)
        + f", 최솟값 {min(S0[(s, 'HARD')]['d'] for s in W03):+.4f}")
    stop = pa or pb
    R = dict(R1=r1, R2=r2 if SELF else None, R4=r4, R5=r5, R5b=r5b, R6=r6, R7=r7)
    js = dict(selftest=SELF, P0=dict(passed=not stop, a=bool(pa), b=bool(pb), dbar=dbar, wmin=wmin, wmin_scen=wmin_s, fix=fx, brk=bk,
                                     hard_dbar=hd),
              picks={a: [cname(c) for c in v] for a, v in PICKS.items()}, full={g: cname(c) for g, c in full0.items()},
              M18=M18, S0={f"{s}|{a}": v for (s, a), v in S0.items()}, R=R, R1=r1v)
    (ODIR / "h34_p0.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {ODIR / 'h34_p0.json'}")
    log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2) if SELF else '(selftest에서 확인)'}, R4 {tf(r4)}, R5 {tf(r5)}, R5b {tf(r5b)}, R6 {tf(r6)}, R7 {tf(r7)}")
    log(f"\nP0 {'거짓' if stop else '통과'} (P0-a 또는 P0-b가 참이면 거짓)")
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
