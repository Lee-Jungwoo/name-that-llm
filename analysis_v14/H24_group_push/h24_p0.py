"""실험 14-H24 P0 (design.md 6장) + m 18 G2 경로 OOF 표(5.1, C1) + 참고(5.4) + 재현 점검 R1·R2·R3(41개)·R6·R7·R8. CPU만.

m 18 G2 경로: 2,699행, 묶음 = fast_clusters(train text, 0.9), 점수 → [보정] → G2 → Sinkhorn → argmax.
5.3 짧은 실행: 시나리오 m18(R 1), m6(R 20), m3(R 20), 군 BASE·SEL·S·F·V1·HUNG_or (sim_h1se.py와 같은 표본 난수).
판정 숫자는 out/v14/H24/h24_p0.json(selftest는 out/v14/H24/selftest/)에 씁니다. 로그 끝(끝 표시 앞)에 'P0 통과' 또는 'P0 거짓'.

사용: .venv/bin/python -I -W ignore analysis_v14/H24_group_push/h24_p0.py [--selftest]
"""
import argparse
import json
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h24lib import (ARMS_ALL, CANDS, CLUSTER_DISTANCE, K, LABELS, OUT, REF_OF, ROOT, SINKHORN, Sampler, apply,  # noqa: E402
                    arm_preds, bas, cname, fast_clusters, load_all, load_fits, sinkhorn_balance)

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
SELF = args.selftest
ODIR = OUT / "selftest" if SELF else OUT
DONE, FAIL = "### H24 P0 끝", "### H24 P0 실패"
T0 = time.time()
TOL = 0.0005
REF_CSV = ROOT / "out/v12/H12/sim_runs.csv"
PAIRS8 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
          ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # h19_eval.py PAIRS8
P0_ARMS = ["BASE", "SEL", "S", "F", "V1", "HUNG_or"]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    ODIR.mkdir(parents=True, exist_ok=True)
    log(f"== 0. 입력 {el()}{' — SELFTEST (모든 fold A = 0)' if SELF else ''}")
    X = load_all()
    G, GC4, BL, y, fold, PROMPT, TEXT = X["G"], X["GC4"], X["BL"], X["y"], X["fold"], X["PROMPT"], X["TEXT"]
    N = len(y)
    ALL = np.arange(N)
    FITS, z0 = load_fits(SELF)
    if z0 is not None:
        log(f"  보정 A: {OUT / 'fits_d0.npz'} (수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((OUT / 'fits_d0.npz').stat().st_mtime))}), "
            f"fits_d1.npz, fits_d2.npz")
        for n in ("SEL", "S", "B", "F", "H24n", "C4SEL"):
            log(f"    {n}: fold별 후보 " + ", ".join(cname(CANDS[i]) for i in z0[f"pick_{n}"]))
    sk = lambda S: sinkhorn_balance(S, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])

    # ------------------------------------------------------------ R1·R7·R8
    log(f"\n== 1. 재현 점검 R1·R7·R8 {el()}")
    r1v = dict(M1=bas(y, BL.argmax(1)), gate=bas(y, G.argmax(1)), SK=bas(y, sk(G).argmax(1)))
    r1ref = dict(M1=0.6342, gate=0.6420, SK=0.6446)
    r1 = all(abs(r1v[k] - r1ref[k]) <= TOL for k in r1v)
    log(f"  R1 v11 M1 / 게이트 뒤 / SK (보정 없음): {r1v['M1']:.4f} / {r1v['gate']:.4f} / {r1v['SK']:.4f} "
        f"(기대 0.6342 / 0.6420 / 0.6446 ± {TOL}) -> {'맞음' if r1 else '틀림'}")
    c4sk = bas(y, sk(GC4).argmax(1))
    r7 = abs(c4sk - 0.6468) <= TOL
    log(f"  R7 C4(D4P G′) 묶음 정보 없는 SK {c4sk:.4f} (기대 0.6468 ± {TOL}) -> {'맞음' if r7 else '틀림'}")
    from common import base_lp, variant_pred
    cl18 = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    v1_10 = bas(y, variant_pred("V1", base_lp(X["G_v10"], cl18), X["G_v10"], cl18, TEXT.tolist()))
    r8 = abs(v1_10 - 0.7679) <= TOL
    log(f"  R8 v10 G·v10 BASE(center 0.5 + Sinkhorn)로 m18 V1 BA {v1_10:.4f} (기대 0.7679 ± {TOL}) -> {'맞음' if r8 else '틀림'}")
    if not (r1 and r7 and r8):
        log(f"{FAIL}: 재현 점검 R1·R7·R8 어긋남 (R1 {tf(r1)}, R7 {tf(r7)}, R8 {tf(r8)})")
        sys.exit(2)

    # ------------------------------------------------------------ 2. m 18 G2 경로 (5.1)
    sz = pd.Series(cl18).value_counts()
    log(f"\n== 2. m 18 G2 경로 OOF (5.1): 2,699행, 묶음 {len(sz)}개 (크기 18 {(sz == 18).sum()}개, 18 초과 {(sz > 18).sum()}개, "
        f"1 {(sz == 1).sum()}개) {el()}")
    preds, dev = arm_preds(ARMS_ALL, G, GC4, fold, cl18, PROMPT, TEXT.tolist(), FITS)
    # R2 (selftest): Ĝ = 입력, 짝 Δ 0
    r2 = True
    if SELF:
        mx = max(dev.values())
        nz = {a: int((preds[a] != preds[b]).sum()) for a, b in REF_OF.items()}
        r2 = mx == 0.0 and all(v == 0 for v in nz.values())
        log(f"  R2 SELFTEST: 보정 군 {sorted(dev)}의 max|Ĝ − 입력| 최대 {mx:.3g} (기준 정확히 0) | A = 0 짝의 예측이 다른 지문 "
            + ", ".join(f"{a}−{b} {v}" for (a, b), v in zip(REF_OF.items(), nz.values())) + f" -> {'맞음' if r2 else '틀림'}")
        if not r2:
            log(f"{FAIL}: 재현 점검 R2 어긋남")
            sys.exit(2)
    prompts = np.unique(PROMPT)
    rows_of = {p: np.where(PROMPT == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)]
    folds = [np.where(fold == k)[0] for k in range(5)]

    def paired(pb, pa):  # h19_eval.py paired와 같음
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        fd = [bas(y[b], pb[b]) - bas(y[b], pa[b]) for b in folds]
        return dict(v=bas(y, pb) - bas(y, pa), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                    p=float(np.mean(d > 0)), fd=[float(x) for x in fd], npos=int(sum(x > 0 for x in fd)))

    def qline(q):
        return (f"{q['v']:+.4f} ({q['v']:+.6f}) [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 "
                + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5")

    pB = preds["BASE"]
    okB = pB == y
    log(f"  BASE BA {bas(y, pB):.4f} (2.2 표 m18 0.6783)")
    log("  | 군 | BA | Δ(군 − BASE) [95% 구간] P(Δ>0) fold별 Δ | 바뀜 | 고침 / 망침 |")
    C1 = {}
    for a in ARMS_ALL[1:]:
        q = paired(preds[a], pB)
        ch = preds[a] != pB
        q["chg"], q["fix"], q["brk"] = int(ch.sum()), int((ch & (preds[a] == y) & ~okB).sum()), int((ch & okB & (preds[a] != y)).sum())
        q["ba"] = bas(y, preds[a])
        C1[f"{a}-BASE"] = q
        log(f"  | {a} | {q['ba']:.4f} | {qline(q)} | {q['chg']} | {q['fix']} / {q['brk']} |")
    for a, b in (("SEL", "V1"), ("C4+SEL", "C4"), ("SEL_or", "SEL"), ("SEL", "C4+SEL")):
        q = paired(preds[a], preds[b])
        C1[f"{a}-{b}"] = q
        log(f"  [{a} − {b}] {qline(q)}")
    for a in ("SEL", "S", "B", "F"):
        ch = preds[a] != pB
        cnt = pd.Series([(LABELS[t], LABELS[o], LABELS[n]) for t, o, n in zip(y[ch], pB[ch], preds[a][ch])]).value_counts()
        log(f"  [{a}] 바뀐 지문 쌍별 (정답, BASE 예측 → {a} 예측) 상위 10개: "
            + "; ".join(f"({t}, {o} → {n}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt.head(10).items()))

    # 5.4 참고
    log(f"\n-- 2-1. 참고 (5.4, 판정 안 함) {el()}")
    q = paired(preds["H24n"], sk(G).argmax(1))
    log(f"  묶음 정보 없는 SK(스펙 문구): BASE(게이트 → Sinkhorn) {bas(y, sk(G).argmax(1)):.4f} 대 H24n(train {len(sz)}묶음으로 보정 → "
        f"Sinkhorn) {bas(y, preds['H24n']):.4f}, Δ {qline(q)}")
    C1["H24n-SKnoclu"] = q
    Gh = apply(G, cl18, fold, FITS["SEL"])
    log(f"  게이트 뒤 BA (보정만, G2·Sinkhorn 없이): BASE {bas(y, G.argmax(1)):.4f} → SEL {bas(y, Gh.argmax(1)):.4f} "
        f"(Δ {bas(y, Gh.argmax(1)) - bas(y, G.argmax(1)):+.4f})")
    L2I = {l: i for i, l in enumerate(LABELS)}
    ORD = ["BASE", "SEL", "C4", "C4+SEL"]
    log("  8쌍 상호 오답 (m18 G2 경로 예측) BASE → SEL → C4 → C4+SEL:")
    tot = {a: 0 for a in ORD}
    for a_, b_ in PAIRS8:
        ia, ib = L2I[a_], L2I[b_]
        c = {a: (int(((y == ia) & (preds[a] == ib)).sum()), int(((y == ib) & (preds[a] == ia)).sum())) for a in ORD}
        for a in ORD:
            tot[a] += sum(c[a])
        log(f"    {a_} · {b_}: " + " → ".join(str(sum(c[a])) for a in ORD) + " (A→B / B→A " + " → ".join(f"{c[a][0]}/{c[a][1]}" for a in ORD) + ")")
    log("    합 " + " → ".join(str(tot[a]) for a in ORD) + " | 전체 오답 " + " → ".join(str(int((preds[a] != y).sum())) for a in ORD))
    rec = lambda p: np.array([(p[y == k] == k).mean() for k in range(K)])
    rB, rS = rec(pB), rec(preds["SEL"])
    log("  라벨별 recall BASE → SEL (Δ): " + ", ".join(f"{LABELS[k]} {rB[k]:.3f}→{rS[k]:.3f} ({rS[k] - rB[k]:+.3f})" for k in range(K)))

    # R6
    perm = np.random.default_rng(0).permutation(N)
    clp = fast_clusters(TEXT[perm].tolist(), CLUSTER_DISTANCE)
    same_part = pd.crosstab(cl18[perm], clp).astype(bool).sum(1).max() == 1 and pd.crosstab(cl18[perm], clp).astype(bool).sum(0).max() == 1
    Ghp = apply(G[perm], clp, fold[perm], FITS["SEL"])
    back = np.empty_like(Ghp)
    back[perm] = Ghp
    r6d = float(np.abs(back - Gh).max())
    r6 = r6d <= 1e-10
    log(f"  R6 순서 무관: m18 행 순서를 섞어(seed 0) 묶음을 다시 만들고(분할 같음: {same_part}) 계산한 SEL Ĝ를 되돌린 값 − 원래 값 "
        f"최대 절대 차이 {r6d:.3g} (기준 ≤ 1e-10) -> {'맞음' if r6 else '틀림'}")
    if not r6:
        log(f"{FAIL}: 재현 점검 R6 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 3. 5.3 짧은 실행 m18·m6·m3
    log(f"\n== 3. P0 짧은 실행 (5.3): m18(R 1), m6(R 20), m3(R 20), 군 {P0_ARMS} {el()}")
    sm = Sampler(y, PROMPT, TEXT)
    recs = []
    for name, R in (("m18", 1), ("m6", 20), ("m3", 20)):
        for seed in range(R):
            rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
            rows = ALL.copy() if name == "m18" else sm.sub_m(rng, int(name[1:]))
            cl = sm.clusters(rows)
            yy = y[rows]
            pr, dv = arm_preds(P0_ARMS, G[rows], GC4[rows], fold[rows], cl, PROMPT[rows], TEXT[rows].tolist(), FITS)
            r = dict(scen=name, seed=seed, n=len(rows), ba_BASE=bas(yy, pr["BASE"]))
            okb = pr["BASE"] == yy
            for a in P0_ARMS[1:]:
                ch = pr[a] != pr["BASE"]
                r[f"ba_{a}"] = bas(yy, pr[a])
                r[f"d_{a}"] = r[f"ba_{a}"] - r["ba_BASE"]
                r[f"chg_{a}"] = int(ch.sum())
                r[f"fix_{a}"] = int((ch & (pr[a] == yy) & ~okb).sum())
                r[f"brk_{a}"] = int((ch & okb & (pr[a] != yy)).sum())
            r["d_SEL-V1"] = r["ba_SEL"] - r["ba_V1"]
            if SELF:
                r["dev"] = max(dv.values())
            recs.append(r)
        log(f"  {name} 끝 {el()}")
    df = pd.DataFrame(recs)
    df.to_csv(ODIR / "p0_runs.csv", index=False)
    ref = pd.read_csv(REF_CSV)[["scen", "seed", "n", "ba_BASE"]].rename(columns={"ba_BASE": "ref", "n": "ref_n"})
    mg = df[["scen", "seed", "n", "ba_BASE"]].merge(ref, on=["scen", "seed"], how="left")
    d3 = float((mg.ba_BASE - mg.ref).abs().max())
    r3 = len(mg) == 41 and int(mg.ref.isna().sum()) == 0 and int((mg.n != mg.ref_n).sum()) == 0 and d3 <= 1e-9
    log(f"  R3 BASE (scen, seed)별 BA vs {REF_CSV.relative_to(ROOT)} ba_BASE: {len(mg)}개 (기대 41), 최대 절대 차이 {d3:.3g} "
        f"(기준 ≤ 1e-9) -> {'맞음' if r3 else '틀림'}")
    if not r3:
        log(f"{FAIL}: 재현 점검 R3 어긋남")
        sys.exit(2)
    if SELF:
        nz = int((df[["d_SEL", "d_S", "d_F", "chg_SEL", "chg_S", "chg_F"]] != 0).to_numpy().sum())
        ok = nz == 0 and float(df.dev.max()) == 0.0
        log(f"  R2 SELFTEST (짧은 실행): SEL·S·F의 Δ·바뀐 지문 0 아닌 값 {nz}개, max|Ĝ − G| {float(df.dev.max()):.3g} -> {'맞음' if ok else '틀림'}")
        if not ok:
            log(f"{FAIL}: 재현 점검 R2 어긋남")
            sys.exit(2)
    g = df.groupby("scen", sort=False)
    log("  시나리오별 평균 BA: " + " | ".join(f"{s}: " + ", ".join(f"{a} {g.get_group(s)[f'ba_{a}'].mean():.4f}" for a in P0_ARMS)
                                          for s in ("m18", "m6", "m3")))
    log("  평균 Δ(군 − BASE) [반복 최소, 최대] Δ>0 비율 | 바뀜 (고침/망침) 반복 평균:")
    S3 = {}
    for s in ("m18", "m6", "m3"):
        gg = g.get_group(s)
        cells = []
        for a in P0_ARMS[1:]:
            S3[(s, a)] = dict(d=float(gg[f"d_{a}"].mean()), fix=float(gg[f"fix_{a}"].mean()), brk=float(gg[f"brk_{a}"].mean()))
            cells.append(f"{a} {gg[f'd_{a}'].mean():+.4f} [{gg[f'd_{a}'].min():+.4f}, {gg[f'd_{a}'].max():+.4f}] {np.mean(gg[f'd_{a}'] > 0):.2f} "
                         f"| {gg[f'chg_{a}'].mean():.1f} ({gg[f'fix_{a}'].mean():.2f}/{gg[f'brk_{a}'].mean():.2f})")
        log(f"  {s:4s} " + " || ".join(cells))
        log(f"       Δ(SEL − V1) 평균 {gg['d_SEL-V1'].mean():+.4f}")

    # ------------------------------------------------------------ P0 판별
    log(f"\n== 판정 입력 P0 (design 6장, 실행 전 고정. 판정은 S2) {el()}")
    p0 = {}
    for v in ("SEL", "S", "F"):
        a = C1[f"{v}-BASE"]["v"] <= 0
        fx = sum(S3[(s, v)]["fix"] for s in ("m18", "m6", "m3"))
        bk = sum(S3[(s, v)]["brk"] for s in ("m18", "m6", "m3"))
        b = fx <= bk
        p0[v] = dict(a=bool(a), b=bool(b), fix=fx, brk=bk, d18=C1[f"{v}-BASE"]["v"], d6=S3[("m6", v)]["d"], d3=S3[("m3", v)]["d"])
        log(f"  {v}: P0-a m18 G2 경로 Δ({v} − BASE) {C1[f'{v}-BASE']['v']:+.4f} ({C1[f'{v}-BASE']['v']:+.6f}) ≤ 0 -> {tf(a)} | "
            f"P0-b Σ_(m18, m6, m3) 평균 고침 {fx:.2f} ≤ 평균 망침 {bk:.2f} -> {tf(b)} | m6 Δ {S3[('m6', v)]['d']:+.4f}, m3 Δ {S3[('m3', v)]['d']:+.4f} "
            f"| (P0-a 또는 P0-b) -> {tf(a or b)}")
    for v in ("V1", "HUNG_or"):
        log(f"  (참고) {v} − BASE: m18 {C1[f'{v}-BASE']['v']:+.4f}, m6 {S3[('m6', v)]['d']:+.4f}, m3 {S3[('m3', v)]['d']:+.4f}")
    log(f"  (참고) SEL − V1: m18 {C1['SEL-V1']['v']:+.4f}, m6 {g.get_group('m6')['d_SEL-V1'].mean():+.4f}, "
        f"m3 {g.get_group('m3')['d_SEL-V1'].mean():+.4f}")
    stop = all(p0[v]["a"] or p0[v]["b"] for v in p0)
    js = dict(selftest=SELF, P0=dict(pass_=not stop, by_plate=p0), C1=C1, S3={f"{s}|{a}": v for (s, a), v in S3.items()},
              R=dict(R1=r1, R2=r2, R3=r3, R6=r6, R7=r7, R8=r8), R1=r1v, R7=c4sk, R8=v1_10)
    js["P0"]["pass"] = js["P0"].pop("pass_")
    (ODIR / "h24_p0.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {ODIR / 'h24_p0.json'}")
    log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2)}{'' if SELF else '(selftest에서 확인)'}, R3 {tf(r3)}, R6 {tf(r6)}, R7 {tf(r7)}, R8 {tf(r8)}")
    log(f"\nP0 {'거짓' if stop else '통과'} (세 판 SEL·S·F 모두에서 P0-a 또는 P0-b가 참이면 거짓)")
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
