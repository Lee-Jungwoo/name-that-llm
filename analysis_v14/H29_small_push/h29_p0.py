"""실험 14-H29 nested 선택(3.3) + P0(6장) + m 18 OOF 표(5.3) + 재현 점검 R1·R2·R4·R5·R6·R7. CPU만.

1. R1: v11 M1 / 게이트 뒤 / SK (보정 없음).
2. nested 선택 draw 0·1·2 → out/v14/H29/sel_d{0,1,2}.json. 로그에 fold별 후보 J_f 표(시나리오별 BA 포함), 고른 (k_f, a_f), (k, a)_full.
3. R4: fold f 지문 y를 섞어(seed 100 + f) 다시 골라도 (k_f, a_f)가 같음 (SEL·K3·K6·K9·ALLK·S24k).
4. m 18 G2 경로 OOF (5.3): 2,699행, 묶음 = fast_clusters(train text, 0.9). R5·R6·R7.
5. P0 짧은 실행 (6장): m6·m3·mvar, R 40, 새 난수 default_rng([crc32("h29_" + 이름), seed]), 군 BASE·SEL·ALLK·S24k.
판정 숫자는 out/v14/H29/h29_p0.json (selftest는 out/v14/H29/selftest/). 로그 끝(끝 표시 앞)에 'P0 통과' 또는 'P0 거짓'.

사용: .venv/bin/python -I -W ignore analysis_v14/H29_small_push/h29_p0.py [--selftest]
      --selftest: 모든 후보의 a를 0으로(= 모든 후보 ZERO) → 모든 보정 군 Ĝ = G, Δ·바뀐 지문 0 (R2)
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
from h29lib import (ARMS_ALL, CANDS, CLUSTER_DISTANCE, EVAL_R, GROUPS, K, LABELS, OUT, REF_OF, ROOT, SINKHORN,  # noqa: E402
                    TRAIN_SCEN, Sampler, Selector29, apply, arm_preds, bas, cname, correct, eval_rng, fast_clusters,
                    load_a24, load_all, save_sel, sinkhorn_balance, sizes)

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
SELF = args.selftest
ODIR = OUT / "selftest" if SELF else OUT
DONE, FAIL = "### H29 P0 끝", "### H29 P0 실패"
T0 = time.time()
TOL = 0.0005
P0_SCEN = ("m6", "m3", "mvar")
P0_ARMS = ["BASE", "SEL", "ALLK", "S24k"]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def fail(msg):
    log(f"{FAIL}: {msg}")
    sys.exit(2)


def main():
    ODIR.mkdir(parents=True, exist_ok=True)
    log(f"== 0. 입력 {el()}{' — SELFTEST (모든 후보 a = 0, 즉 모든 후보 ZERO)' if SELF else ''}")
    X = load_all()
    G, BL, y, fold, PROMPT, TEXT = X["G"], X["BL"], X["y"], X["fold"], X["PROMPT"], X["TEXT"]
    N = len(y)
    ALL = np.arange(N)
    a24 = load_a24()
    if SELF:
        a24 = np.zeros(5)
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개 | 후보 {len(CANDS)}개: " + ", ".join(cname(c) for c in CANDS))
    log(f"  S24k a_f (H24 fits_d0.npz A_S[f, 0, 0]{', selftest라 0' if SELF else ''}): " + " / ".join(f"{x:.4f}" for x in a24))
    sk = lambda S: sinkhorn_balance(S, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])

    # ------------------------------------------------------------ R1
    log(f"\n== 1. 재현 점검 R1 {el()}")
    r1v = dict(M1=bas(y, BL.argmax(1)), gate=bas(y, G.argmax(1)), SK=bas(y, sk(G).argmax(1)))
    r1 = all(abs(r1v[k] - v) <= TOL for k, v in dict(M1=0.6342, gate=0.6420, SK=0.6446).items())
    log(f"  R1 v11 M1 / 게이트 뒤 / SK (보정 없음): {r1v['M1']:.4f} / {r1v['gate']:.4f} / {r1v['SK']:.4f} "
        f"(기대 0.6342 / 0.6420 / 0.6446 ± {TOL}) -> {'맞음' if r1 else '틀림'}")
    if not r1:
        fail("재현 점검 R1 어긋남")

    # ------------------------------------------------------------ 2. nested 선택
    sm = Sampler(y, PROMPT, TEXT)
    SELS, PICKS_D = {}, {}
    for draw in (0, 1, 2):
        log(f"\n== 2.{draw} nested 선택 draw {draw} (3.3·3.4: 학습 표본 난수 default_rng([crc32('tr29_' + 이름), seed + 1000·{draw}])) {el()}")
        sel = Selector29(G, y, fold, sm, draw, a24, selftest=SELF)
        nrow = {nm: int(np.mean([len(s["rows"]) for s in sel.samples if s["name"] == nm])) for nm in TRAIN_SCEN}
        log(f"  학습 표본 {len(sel.samples)}개, 지문 합 {sum(len(s['rows']) for s in sel.samples):,} (표본 평균 행 수: "
            + ", ".join(f"{k} {v}" for k, v in nrow.items()) + ")")
        sel.precompute()
        log(f"  후보 예측 계산 끝 (후보 키 {len(sel.all_cands())}개 × 표본 {len(sel.samples)}개) {el()}")
        picks, full, tabs = sel.select()
        save_sel(ODIR / f"sel_d{draw}.json", draw, picks, full, tabs, a24, SELF)
        SELS[draw], PICKS_D[draw] = sel, (picks, full, tabs)
        log(f"  [SEL J_f 표] 칸: J_f (시나리오 {', '.join(TRAIN_SCEN)}의 fold ≠ f BA). 마지막 열 full = 모든 지문")
        for ci, c in enumerate(CANDS):
            cells = []
            for f in list(range(5)) + [None]:
                cc, j, bs = tabs[("SEL", f)][ci]
                assert cc == c
                cells.append(f"{'full' if f is None else f'f{f}'} {j:.5f} (" + " ".join(f"{b:.4f}" for b in bs) + ")")
            log(f"    {cname(c):10s} | " + " | ".join(cells))
        for g in GROUPS:
            if g == "SEL":
                continue
            log(f"  [{g} J_f 표] " + " || ".join(f"f{f}: " + ", ".join(f"{cname(c)} {j:.5f}" for c, j, _ in tabs[(g, f)]) for f in range(5)))
        for g in GROUPS:
            log(f"  고른 (k_f, a_f) {g}: " + " / ".join(cname(c) for c in picks[g]))
        log(f"  (k, a)_full (SEL, 커널용, 판정 안 씀): {cname(full)}")

    # ------------------------------------------------------------ R4
    log(f"\n== 3. 재현 점검 R4 (nested 누수: fold f 지문 y를 섞어(seed 100 + f) 다시 고름, draw 0) {el()}")
    sel0, (picks0, full0, _) = SELS[0], PICKS_D[0]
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
    log(f"  다시 고른 (k_f, a_f)가 다른 (군, fold): {diff if diff else '없음'} (군 {list(GROUPS)} × 5 fold, 기준 0개) -> {'맞음' if r4 else '틀림'}")
    if not r4:
        fail("재현 점검 R4 어긋남")
    PICKS = {g: picks0[g] for g in GROUPS}
    for d in (1, 2):
        PICKS[f"SEL_d{d}"] = PICKS_D[d][0]["SEL"]

    # ------------------------------------------------------------ 4. m 18 (5.3)
    cl18 = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    sz = pd.Series(cl18).value_counts()
    n18 = sizes(cl18)
    log(f"\n== 4. m 18 G2 경로 OOF (5.3): 2,699행, 묶음 {len(sz)}개 (크기 1 {(sz == 1).sum()}개, 2~3 {((sz >= 2) & (sz <= 3)).sum()}개, "
        f"4~6 {((sz >= 4) & (sz <= 6)).sum()}개, 7~9 {((sz >= 7) & (sz <= 9)).sum()}개, 10~17 {((sz >= 10) & (sz <= 17)).sum()}개, "
        f"18 {(sz == 18).sum()}개, 18 초과 {(sz > 18).sum()}개) {el()}")
    log(f"  지문 수: n_i ≤ 3 {(n18 <= 3).sum()}개, ≤ 6 {(n18 <= 6).sum()}개, ≤ 9 {(n18 <= 9).sum()}개 (n_i = 1 {(n18 == 1).sum()}개)")
    preds, dev = arm_preds(ARMS_ALL, G, fold, cl18, PROMPT, PICKS)
    r2 = True
    if SELF:
        mx = max(dev.values())
        nz = {a: int((preds[a] != preds[b]).sum()) for a, b in REF_OF.items()}
        r2 = mx == 0.0 and all(v == 0 for v in nz.values())
        log(f"  R2 SELFTEST (m18): 보정 군 {sorted(dev)}의 max|Ĝ − G| {mx:.3g} (기준 정확히 0) | 짝의 예측이 다른 지문 "
            + ", ".join(f"{a}−{b} {v}" for (a, b), v in zip(REF_OF.items(), nz.values())) + f" -> {'맞음' if r2 else '틀림'}")
        if not r2:
            fail("재현 점검 R2 어긋남 (m18)")
    prompts = np.unique(PROMPT)
    rows_of = {p: np.where(PROMPT == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)]
    folds = [np.where(fold == k)[0] for k in range(5)]

    def paired(pb, pa):  # h24_p0.py paired와 같음
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        fd = [bas(y[b], pb[b]) - bas(y[b], pa[b]) for b in folds]
        return dict(v=bas(y, pb) - bas(y, pa), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                    p=float(np.mean(d > 0)), fd=[float(x) for x in fd], npos=int(sum(x > 0 for x in fd)))

    def qline(q):
        return (f"{q['v']:+.4f} ({q['v']:+.6f}) [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 "
                + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5")

    pB = preds["BASE"]
    okB = pB == y
    log(f"  BASE BA {bas(y, pB):.4f} (2.2 표 m18 0.6783), BASE_or BA {bas(y, preds['BASE_or']):.4f}")
    log("  | 군 | BA | Δ(군 − 짝) [95% 구간] P(Δ>0) fold별 Δ | 바뀜 | 고침 / 망침 |  (짝: SEL_or는 BASE_or, 나머지 BASE)")
    M18 = {}
    for a in ARMS_ALL[1:]:
        b = REF_OF.get(a, "BASE")
        q = paired(preds[a], preds[b])
        ch = preds[a] != preds[b]
        okb = preds[b] == y
        q["chg"], q["fix"], q["brk"] = int(ch.sum()), int((ch & (preds[a] == y) & ~okb).sum()), int((ch & okb & (preds[a] != y)).sum())
        q["ba"] = bas(y, preds[a])
        M18[f"{a}-{b}"] = q
        log(f"  | {a} − {b} | {q['ba']:.4f} | {qline(q)} | {q['chg']} | {q['fix']} / {q['brk']} |")
    for a, b in (("SEL", "ALLK"), ("SEL", "S24k")):
        q = paired(preds[a], preds[b])
        M18[f"{a}-{b}"] = q
        log(f"  [{a} − {b}] {qline(q)}")
    ch = preds["SEL"] != pB
    cnt = pd.Series([(LABELS[t], LABELS[o], LABELS[n]) for t, o, n in zip(y[ch], pB[ch], preds["SEL"][ch])]).value_counts()
    log("  [SEL] 바뀐 지문 쌍별 (정답, BASE 예측 → SEL 예측) 상위 10개: "
        + "; ".join(f"({t}, {o} → {n}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt.head(10).items()))

    # R5
    r5d = 0.0
    for av in (1.0, 2.0):
        Gk = correct(G, cl18, fold, [(np.inf, av)] * 5)
        Ga = apply(G, cl18, fold, np.stack([av * np.eye(K)] * 5))
        r5d = max(r5d, float(np.abs(Gk - Ga).max()))
    r5 = r5d <= 1e-12
    log(f"  R5 보정 식: (∞, a) 후보의 Ĝ − h24lib.apply(G, cl, fold, a·I) 최대 절대 차이 (m18, a = 1.0, 2.0) {r5d:.3g} (기준 ≤ 1e-12) "
        f"-> {'맞음' if r5 else '틀림'}")
    if not r5:
        fail("재현 점검 R5 어긋남")
    # R6
    Gh = correct(G, cl18, fold, PICKS["SEL"])
    perm = np.random.default_rng(0).permutation(N)
    clp = fast_clusters(TEXT[perm].tolist(), CLUSTER_DISTANCE)
    ct = pd.crosstab(cl18[perm], clp).astype(bool)
    same_part = ct.sum(1).max() == 1 and ct.sum(0).max() == 1
    Ghp = correct(G[perm], clp, fold[perm], PICKS["SEL"])
    back = np.empty_like(Ghp)
    back[perm] = Ghp
    r6d = float(np.abs(back - Gh).max())
    r6 = r6d <= 1e-10
    log(f"  R6 순서 무관: m18 행 순서를 섞어(seed 0) 묶음을 다시 만들고(분할 같음: {same_part}) 계산한 SEL Ĝ를 되돌린 값 − 원래 값 "
        f"최대 절대 차이 {r6d:.3g} (기준 ≤ 1e-10) -> {'맞음' if r6 else '틀림'}")
    if not r6:
        fail("재현 점검 R6 어긋남")
    # R7
    kf = np.array([float(PICKS["SEL"][f][0]) for f in range(5)])[fold]
    chg = np.abs(Gh - G).max(1) > 0
    bad = int((chg & ~((n18 <= kf) & (n18 >= 2))).sum())
    r7 = bad == 0
    log(f"  R7 크기 제한: m18에서 SEL이 바꾼 지문(Ĝ ≠ G) {int(chg.sum())}개 중 n_i ≤ k_fold(i)이고 n_i ≥ 2가 아닌 지문 {bad}개 "
        f"(기준 0) -> {'맞음' if r7 else '틀림'}")
    if not r7:
        fail("재현 점검 R7 어긋남")
    if SELF and int(chg.sum()) != 0:
        fail("재현 점검 R2 어긋남 (m18 SEL Ĝ ≠ G)")

    # ------------------------------------------------------------ 5. P0 짧은 실행
    log(f"\n== 5. P0 짧은 실행 (6장): {', '.join(P0_SCEN)} (R {EVAL_R}, 새 난수 default_rng([crc32('h29_' + 이름), seed])), 군 {P0_ARMS} {el()}")
    recs = []
    for name in P0_SCEN:
        for seed in range(EVAL_R):
            rng = eval_rng(name, seed)
            rows = sm.sub_m(rng, (lambda r: int(r.integers(2, 19))) if name == "mvar" else int(name[1:]))
            cl = sm.clusters(rows)
            yy = y[rows]
            pr, dv = arm_preds(P0_ARMS, G[rows], fold[rows], cl, PROMPT[rows], PICKS)
            r = dict(scen=name, seed=seed, n=len(rows), ba_BASE=bas(yy, pr["BASE"]))
            okb = pr["BASE"] == yy
            for a in P0_ARMS[1:]:
                ch = pr[a] != pr["BASE"]
                r[f"ba_{a}"] = bas(yy, pr[a])
                r[f"d_{a}"] = r[f"ba_{a}"] - r["ba_BASE"]
                r[f"chg_{a}"] = int(ch.sum())
                r[f"fix_{a}"] = int((ch & (pr[a] == yy) & ~okb).sum())
                r[f"brk_{a}"] = int((ch & okb & (pr[a] != yy)).sum())
            r["dev"] = max(dv.values())
            recs.append(r)
        log(f"  {name} 끝 {el()}")
    df = pd.DataFrame(recs)
    df.to_csv(ODIR / "p0_runs.csv", index=False)
    if SELF:
        nz = int((df[[f"{p}_{a}" for a in P0_ARMS[1:] for p in ("d", "chg")]] != 0).to_numpy().sum())
        ok = nz == 0 and float(df.dev.max()) == 0.0
        r2 = r2 and ok
        log(f"  R2 SELFTEST (짧은 실행): SEL·ALLK·S24k의 Δ·바뀐 지문 0 아닌 값 {nz}개, max|Ĝ − G| {float(df.dev.max()):.3g} -> {'맞음' if ok else '틀림'}")
        if not ok:
            fail("재현 점검 R2 어긋남 (짧은 실행)")
    g = df.groupby("scen", sort=False)
    log("  시나리오별 평균 BA: " + " | ".join(f"{s}: " + ", ".join(f"{a} {g.get_group(s)[f'ba_{a}'].mean():.4f}" for a in P0_ARMS)
                                          for s in P0_SCEN))
    log("  평균 Δ(군 − BASE) [반복 최소, 최대] Δ>0 비율 | 바뀜 (고침/망침) 반복 평균:")
    S3 = {}
    for s in P0_SCEN:
        gg = g.get_group(s)
        cells = []
        for a in P0_ARMS[1:]:
            S3[(s, a)] = dict(d=float(gg[f"d_{a}"].mean()), fix=float(gg[f"fix_{a}"].mean()), brk=float(gg[f"brk_{a}"].mean()),
                              chg=float(gg[f"chg_{a}"].mean()))
            cells.append(f"{a} {gg[f'd_{a}'].mean():+.4f} [{gg[f'd_{a}'].min():+.4f}, {gg[f'd_{a}'].max():+.4f}] {np.mean(gg[f'd_{a}'] > 0):.2f} "
                         f"| {gg[f'chg_{a}'].mean():.1f} ({gg[f'fix_{a}'].mean():.2f}/{gg[f'brk_{a}'].mean():.2f})")
        log(f"  {s:4s} " + " || ".join(cells))

    # ------------------------------------------------------------ P0 판별
    log(f"\n== 판정 입력 P0 (design 6장, 실행 전 고정. 판정은 S2) {el()}")
    log("  SEL 고른 (k_f, a_f): " + " / ".join(cname(c) for c in PICKS["SEL"]))
    nle = sum(S3[(s, "SEL")]["d"] <= 0 for s in P0_SCEN)
    pa = nle >= 2
    fx = sum(S3[(s, "SEL")]["fix"] for s in P0_SCEN)
    bk = sum(S3[(s, "SEL")]["brk"] for s in P0_SCEN)
    pb = fx <= bk
    log(f"  P0-a m6·m3·mvar 평균 Δ(SEL − BASE) " + ", ".join(f"{s} {S3[(s, 'SEL')]['d']:+.4f} ({S3[(s, 'SEL')]['d']:+.6f})" for s in P0_SCEN)
        + f" 중 ≤ 0인 것 {nle}개 (둘 이상이면 참) -> {tf(pa)}")
    log(f"  P0-b Σ_(m6, m3, mvar) 반복 평균 고침 {fx:.3f} ≤ Σ 반복 평균 망침 {bk:.3f} -> {tf(pb)}")
    for a in ("ALLK", "S24k"):
        log(f"  (참고) {a} − BASE: " + ", ".join(f"{s} {S3[(s, a)]['d']:+.4f} ({S3[(s, a)]['fix']:.2f}/{S3[(s, a)]['brk']:.2f})" for s in P0_SCEN))
    stop = pa or pb
    R = dict(R1=r1, R2=r2 if SELF else None, R4=r4, R5=r5, R6=r6, R7=r7)
    js = dict(selftest=SELF, P0=dict(pass_=not stop, a=bool(pa), b=bool(pb), n_le0=int(nle), fix=fx, brk=bk),
              picks={g: [cname(c) for c in v] for g, v in PICKS.items()}, full_SEL=cname(full0),
              M18=M18, S3={f"{s}|{a}": v for (s, a), v in S3.items()}, R=R, R1=r1v)
    js["P0"]["pass"] = js["P0"].pop("pass_")
    (ODIR / "h29_p0.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {ODIR / 'h29_p0.json'}")
    log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2) if SELF else '(selftest에서 확인)'}, R4 {tf(r4)}, R5 {tf(r5)}, R6 {tf(r6)}, R7 {tf(r7)}")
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
