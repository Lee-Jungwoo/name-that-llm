"""실험 14-H29 test 경로 시뮬레이션 (design.md 5.1 G2 test 경로, 5.2 옛 표본 비교, 재현 점검 R2·R3, 끝에 7장 C2·C3·C5·C6과 종합). CPU만.

analysis_v14/H24_group_push/sim_h24.py를 복사해(import하지 않음) 바꿨습니다:
  - 군 = 설계 4장: BASE, SEL, K3, K6, K9, ALLK, S24k, SEL_d1, SEL_d2, SEL_or, BASE_or (h29lib.arm_preds, h29_p0.py와 같은 함수).
    경로: 점수 → (보정 Ĝ_i = G_i − a·S_i, n_i ≤ k일 때, (k, a)_{fold(src_i)}) → G2 → 지문 200개 이상이면 Sinkhorn → argmax.
    SEL_or·BASE_or는 묶음 = 참 prompt_id(merge 없음). (k, a)는 h29_p0.py가 쓴 out/v14/H29/sel_d{0,1,2}.json.
  - 난수 = 3.4 평가 표본 default_rng([crc32("h29_" + 이름), seed]), seed 0~39 (m18·merge_m18_f0.3은 R 1).
  - 시나리오 = sim_h24의 17개 + merge_m6_f0.3·merge_m3_f0.3 (그룹 H).
  - 5.1 그룹 값: P 6개 Δ̄와 bootstrap P(Δ̄ > 0)·2.5/97.5, P 7개 최솟값, 작은 묶음 평균 Δ(m6·m3·m2)와 bootstrap, H 6개 최솟값,
    추가 차이(SEL_or − BASE_or, SEL − ALLK, SEL − S24k), m6·m3 쌍별 상위 10, 라벨별 recall Δ.
  - --oldseed: 옛 난수 default_rng([crc32(이름), seed]), seed 0~19, 원래 17시나리오 → R3(BASE 302개 = out/v12/H12/sim_runs.csv)와 5.2.
  - --selftest: 모든 후보 ZERO → 보정 군의 Ĝ = G, 짝 Δ·바뀐 지문 0 (R2).
G는 h24lib.load_all()의 v11 G입니다. H1 common.py·h1lib.py는 import만, H6 gamma_cell.py는 exec만 합니다(h24lib 안에서).
P0는 h29_p0.py가 쓴 out/v14/H29/h29_p0.json에서 읽습니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H29_small_push/sim_h29.py [--oldseed] [--selftest] [--R n] [--scen a,b] [--csv 경로]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h29lib import (ARMS_ALL, CLUSTER_DISTANCE, EVAL_R, K, LABELS, OUT, REF_OF, ROOT, _lsm, arm_preds, bas,  # noqa: E402
                    cname, eval_rng, fast_clusters, load_all, load_picks)
from h1lib import W_BASE, Blend, fmt  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=None)
ap.add_argument("--scen", default="")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--oldseed", action="store_true")
ap.add_argument("--csv", default=None)
args = ap.parse_args()
SELF, OLD = args.selftest, args.oldseed
R_FULL = 20 if OLD else EVAL_R
if args.R is None:
    args.R = R_FULL
TAG = "_oldseed" if OLD else ""
SUB = OUT / "selftest" if SELF else OUT
if args.csv is None:
    args.csv = str((SUB / "quick" if (args.scen or args.R != R_FULL) else SUB) / f"sim_runs{TAG}.csv")
P0_JSON = SUB / "h29_p0.json"

REF_CSV = ROOT / "out/v12/H12/sim_runs.csv"   # R3 기준 (design 2.1)
FAIL = "### H29 시뮬레이션 실패"
DONE = "### H29 시뮬레이션 끝"
COMP = [a for a in ARMS_ALL if a != "BASE"]
# 추가 차이 (design 5.1): (군, 기준)
EXTRA = [("SEL_or", "BASE_or"), ("SEL", "ALLK"), ("SEL", "S24k")]
REPORT = ["SEL", "K3", "K6", "K9", "ALLK", "S24k", "SEL_d1", "SEL_d2", "SEL_or__BASE_or", "SEL__ALLK", "SEL__S24k"]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    # ------------------------------------------------------------ 0. 입력
    log(f"== 0. 입력 {el()} | 난수 {'옛(crc32(이름), seed 0~19, 17시나리오)' if OLD else '새(crc32(\"h29_\" + 이름), seed 0~39)'}"
        f"{' — SELFTEST (모든 후보 ZERO)' if SELF else ''}")
    X = load_all()
    G, y, fold, train, D = X["G"], X["y"], X["fold"], X["train"], X["D"]
    G_v10 = X["G_v10"]
    TEXT = train.text.values
    PROMPT = train.prompt_id.values
    N = len(y)
    ALL = np.arange(N)
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개 | 군 {ARMS_ALL}")

    # ------------------------------------------------------------ 1. 게이트 재현 (sim_h1se.py R6과 같음)
    log(f"\n== 1. 게이트 재현 점검 (sim_h1se.py 1장과 같음) {el()}")
    b10 = Blend(D["ng"], D["lora"], D["deb_v10"], y, D["folds"], lsm_fn=_lsm)
    G_mine = b10.gate(b10.blend(W_BASE))
    r6 = float(np.abs(G_mine - G_v10).max())
    ok6 = r6 <= 1e-9
    log(f"  h1lib 게이트(v10 DeBERTa, {fmt(W_BASE)})의 G − H1 load_oof()의 G 최대 절대 차이 {r6:.3g} (기준 ≤ 1e-9) -> "
        f"{'맞음' if ok6 else '틀림'}")
    if not ok6:
        log(f"{FAIL}: 게이트 재현 점검 어긋남")
        sys.exit(2)
    PICKS = load_picks(SELF)
    if not SELF:
        log(f"  (k, a): {OUT / 'sel_d0.json'} (수정 시각 "
            f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((OUT / 'sel_d0.json').stat().st_mtime))}), sel_d1.json, sel_d2.json")
    for a, v in PICKS.items():
        log(f"    {a:7s}: fold별 " + " / ".join(cname(c) for c in v))
    log(f"  OOF 게이트 뒤 argmax BA BASE {bas(y, G.argmax(1)):.4f}")

    # ------------------------------------------------------------ 시나리오 (sim_h24.py와 같은 코드 + 그룹 H 2개)
    SCEN = {}

    def scen(name, group, R1=False):
        def deco(f):
            SCEN[name] = (group, f, R1)
            return f
        return deco

    PROMPTS = np.unique(PROMPT)
    P_ROWS = {p: np.where(PROMPT == p)[0] for p in PROMPTS}
    L_ROWS = {k: np.where(y == k)[0] for k in range(K)}

    def sub_m(rng, m):
        keep = []
        for p in PROMPTS:
            mm = m(rng) if callable(m) else m
            r = P_ROWS[p]
            keep.append(rng.choice(r, min(mm, len(r)), replace=False))
        return np.sort(np.concatenate(keep))

    def plain(rows):
        return dict(rows=rows, src=rows.copy(), yy=y[rows], merge=None)

    def with_merge(d, rng, f):
        pr = np.unique(PROMPT[d["rows"]])
        n_pairs = int(f * len(pr) / 2 + 0.5)
        ch = rng.choice(pr, 2 * n_pairs, replace=False)
        d["merge"] = list(zip(ch[0::2], ch[1::2]))
        return d

    def with_dup(d, rng, f):
        rows, src, yy = d["rows"], d["src"].copy(), d["yy"].copy()
        pr = np.unique(PROMPT[rows])
        ch = rng.choice(pr, int(f * len(pr) + 0.5), replace=False)
        for p in ch:
            loc = np.where(PROMPT[rows] == p)[0]
            if len(loc) < 2:
                continue
            r = rng.choice(loc)
            others = np.unique(yy[loc][yy[loc] != yy[r]])
            if not len(others):
                continue
            a = rng.choice(others)
            cand = L_ROWS[a][PROMPT[L_ROWS[a]] != p]
            donor = rng.choice(cand)
            src[r], yy[r] = donor, a          # sim_h6.py: S[r], yy[r] = G[donor], a
        d.update(src=src, yy=yy)
        return d

    for m in (12, 9, 6, 3):
        scen(f"m{m}", "P")(lambda rng, m=m: plain(sub_m(rng, m)))
    scen("m18", "P", R1=True)(lambda rng: plain(ALL.copy()))
    scen("mvar", "P")(lambda rng: plain(sub_m(rng, lambda r: int(r.integers(2, 19)))))

    @scen("imb", "P")
    def _imb(rng):
        q = rng.uniform(0.4, 1.0, K)
        return plain(np.where(rng.random(N) < q[y])[0])

    scen("m2", "H")(lambda rng: plain(sub_m(rng, 2)))
    scen("merge_m18_f0.3", "H", R1=True)(lambda rng: with_merge(plain(ALL.copy()), rng, 0.3))
    scen("merge_m9_f0.1", "H")(lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.1))
    scen("dup_f0.25", "H")(lambda rng: with_dup(plain(ALL.copy()), rng, 0.25))
    if not OLD:   # design 5.1 새 2개 (그룹 H)
        scen("merge_m6_f0.3", "H")(lambda rng: with_merge(plain(sub_m(rng, 6)), rng, 0.3))
        scen("merge_m3_f0.3", "H")(lambda rng: with_merge(plain(sub_m(rng, 3)), rng, 0.3))
    scen("m1", "S")(lambda rng: plain(sub_m(rng, 1)))
    scen("merge_m9_f0.3", "S")(lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.3))
    scen("merge_m9_f0.5", "S")(lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.5))
    scen("dup_f1.0", "S")(lambda rng: with_dup(plain(ALL.copy()), rng, 1.0))
    scen("dup_m6_f0.5", "S")(lambda rng: with_dup(plain(sub_m(rng, 6)), rng, 0.5))

    @scen("iid", "S")
    def _iid(rng):
        src, yy = ALL.copy(), y.copy()
        for p in PROMPTS:
            r = P_ROWS[p]
            used = set()
            for slot in r:
                k = int(rng.integers(K))
                own = [i for i in r if y[i] == k and i not in used]
                if own:
                    s = own[0]
                    used.add(s)
                else:
                    cand = L_ROWS[k][PROMPT[L_ROWS[k]] != p]
                    s = rng.choice(cand)
                src[slot], yy[slot] = s, k     # sim_h6.py: S[slot], yy[slot] = G[src], k
        return dict(rows=ALL.copy(), src=src, yy=yy, merge=None)

    ORDER = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25"] \
        + ([] if OLD else ["merge_m6_f0.3", "merge_m3_f0.3"]) \
        + ["m1", "merge_m9_f0.3", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid"]
    assert set(ORDER) == set(SCEN)
    if args.scen:
        want = args.scen.split(",")
        assert all(s in SCEN for s in want), f"모르는 시나리오: {want}"
        ORDER = [s for s in ORDER if s in want]
    FULL = len(ORDER) == len(SCEN) and args.R == R_FULL

    _CACHE = {}

    def clusters_for(rows, dist):
        key = (dist, zlib.crc32(rows.astype(np.int64).tobytes()), len(rows))
        if key not in _CACHE:
            _CACHE[key] = fast_clusters(TEXT[rows].tolist(), dist)
        return _CACHE[key]

    def apply_merge(cl, rows, merge):
        cl = cl.copy()
        if merge:
            pr = PROMPT[rows]
            for p1, p2 in merge:
                c1 = pd.Series(cl[pr == p1]).mode().iloc[0]
                cl[pr == p2] = c1
        return cl

    def make(name, seed):
        return SCEN[name][1](eval_rng(name, seed, old=OLD))

    def boot(yy, pr, pa, pb, n=1000, seed=0):
        """sim_h6.py와 같은 프롬프트 단위 paired bootstrap: BA(pb) − BA(pa)의 95% 구간."""
        rng = np.random.default_rng(seed)
        ups = np.unique(pr)
        rws = {u: np.where(pr == u)[0] for u in ups}
        dd = []
        for _ in range(n):
            idx = np.concatenate([rws[u] for u in rng.choice(ups, len(ups))])
            dd.append(bas(yy[idx], pb[idx]) - bas(yy[idx], pa[idx]))
        return np.percentile(dd, 2.5), np.percentile(dd, 97.5)

    # ------------------------------------------------------------ 2. 본 실행
    log(f"\n== 2. 시나리오 × 군 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18·merge_m18_f0.3은 R = 1) {el()}")
    recs, BOOT, STORE = [], {}, {}
    max_dev = 0.0
    STORE_SCEN = {"m18", "m12", "m9", "m6", "m3", "mvar", "m2"}
    PAIR_CNT = {s: {} for s in ("m6", "m3")}
    RECALL = {s: [] for s in ("m6", "m3")}
    for name in ORDER:
        group, _, r1 = SCEN[name]
        R = 1 if r1 else args.R
        for seed in range(R):
            d = make(name, seed)
            rows, src, yy = d["rows"], d["src"], d["yy"]
            cl = apply_merge(clusters_for(rows, CLUSTER_DISTANCE), rows, d["merge"])
            # 행 단위: 지문 i의 보정에는 (k, a)_{fold(src_i)}, 점수는 src 지문, 묶음은 rows의 text (dup은 빌려 온 지문의 fold)
            preds, dev = arm_preds(ARMS_ALL, G[src], fold[src], cl, PROMPT[rows], PICKS)
            if dev:
                max_dev = max(max_dev, max(dev.values()))
            rec = dict(scen=name, group=group, seed=seed, n=len(rows))
            rec["ba_BASE"] = bas(yy, preds["BASE"])
            okb = preds["BASE"] == yy
            for a in COMP:
                rec[f"ba_{a}"] = bas(yy, preds[a])
                rec[f"d_{a}"] = rec[f"ba_{a}"] - rec["ba_BASE"]
                ch = preds[a] != preds["BASE"]
                oka = preds[a] == yy
                rec[f"chg_{a}"] = int(ch.sum())
                rec[f"fix_{a}"] = int((ch & oka & ~okb).sum())
                rec[f"brk_{a}"] = int((ch & okb & ~oka).sum())
            for a, b in EXTRA:
                rec[f"d_{a}__{b}"] = rec[f"ba_{a}"] - rec[f"ba_{b}"]
            if SELF:
                rec["self_nz"] = sum(int((preds[a] != preds[b]).sum()) for a, b in REF_OF.items())
            recs.append(rec)
            if name in STORE_SCEN:
                STORE[(name, seed)] = (yy, PROMPT[rows], preds)
            if name in PAIR_CNT:
                ch = preds["SEL"] != preds["BASE"]
                for t, o, n in zip(yy[ch], preds["BASE"][ch], preds["SEL"][ch]):
                    PAIR_CNT[name][(t, o, n)] = PAIR_CNT[name].get((t, o, n), 0) + 1
                rB = np.array([(preds["BASE"][yy == k] == k).mean() if (yy == k).any() else np.nan for k in range(K)])
                rS = np.array([(preds["SEL"][yy == k] == k).mean() if (yy == k).any() else np.nan for k in range(K)])
                RECALL[name].append(rS - rB)
            if r1:
                BOOT[name] = {a: boot(yy, PROMPT[rows], preds["BASE"], preds[a]) for a in COMP}
                for a, b in EXTRA:
                    BOOT[name][f"{a}__{b}"] = boot(yy, PROMPT[rows], preds[b], preds[a])
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)

    # ------------------------------------------------------------ 3. R3 / R2
    ref = pd.read_csv(REF_CSV)[["scen", "seed", "n", "ba_BASE"]].rename(columns={"ba_BASE": "ref_BASE", "n": "ref_n"})
    if OLD:
        log(f"\n== 3. 재현 점검 R3: BASE의 (scen, seed)별 BA vs {REF_CSV.relative_to(ROOT)} BASE 줄(ba_BASE) {el()}")
        mg = df[["scen", "seed", "n", "ba_BASE"]].merge(ref, on=["scen", "seed"], how="left")
        miss = int(mg.ref_BASE.isna().sum())
        d4 = float((mg.ba_BASE - mg.ref_BASE).abs().max())
        nn = int((mg.n != mg.ref_n).sum())
        ok4 = miss == 0 and nn == 0 and d4 <= 1e-9 and (not FULL or len(mg) == 302)
        log(f"  R3 (scen, seed) {len(mg)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 {d4:.3g}, 지문 수 다른 표본 {nn}개, "
            f"기준 csv에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if ok4 else '틀림'}")
        if not ok4:
            log(f"{FAIL}: 재현 점검 R3 어긋남")
            sys.exit(2)
    else:
        log(f"\n== 3. 참고 점검 (새 난수라 R3 대상 아님) {el()}")
        if "m18" in ORDER:
            v = float(df[df.scen == "m18"].ba_BASE.iloc[0])
            rv = float(ref[(ref.scen == "m18") & (ref.seed == 0)].ref_BASE.iloc[0])
            log(f"  m18(결정적, H24·sim_h1se와 같은 표본) BASE BA {v:.10f} vs 기준 csv {rv:.10f}, 차이 {abs(v - rv):.3g}")
    if SELF:
        dcols = [f"d_{a}" for a, b in REF_OF.items() if b == "BASE"] + [f"chg_{a}" for a, b in REF_OF.items() if b == "BASE"] \
            + ["d_SEL_or__BASE_or"]
        nz = int((df[dcols] != 0).to_numpy().sum()) + int(df.self_nz.sum())
        ok = nz == 0 and max_dev == 0.0
        log(f"  R2 SELFTEST (모든 후보 ZERO): 보정 군의 max|Ĝ − G| {max_dev:.3g} (기준 정확히 0) | 짝 {list(REF_OF.items())}의 Δ·바뀐 지문 "
            f"0 아닌 값 {nz}개 (기준 0) -> {'통과' if ok else '어긋남'}")
        if not ok:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 4. 평균 BA
    COLS = ["BASE", *COMP]
    log("\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = v11 (게이트 → G2 → Sinkhorn), 군은 설계 4장")
    log(f"  {'시나리오':15s} {'':3s} " + " ".join(f"{c:>8s}" for c in COLS))
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{c}'].mean():8.4f}" for c in COLS))

    # ------------------------------------------------------------ 5. Δ
    log("\n-- 5. 평균 Δ = BA(군) − BA(BASE), 같은 시나리오·seed에서 짝지음. 칸: 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 "
        "| 달라진 지문 (고침/망침) 반복 평균")
    log("        m18·merge_m18_f0.3은 R = 1이라 칸: Δ (프롬프트 단위 paired bootstrap 1,000회 95% 구간, 참고)")
    MEAN_D = {}
    for a in COMP:
        log(f"  [{a} − BASE]")
        for name in ORDER:
            g = agg.get_group(name)
            dv = g[f"d_{a}"]
            MEAN_D[(name, a)] = dv.mean()
            if name in BOOT:
                lo, hi = BOOT[name][a]
                c = f"{dv.mean():+.4f} ({lo:+.4f}, {hi:+.4f})"
            else:
                c = f"{dv.mean():+.4f} [{dv.min():+.4f}, {dv.max():+.4f}] {np.mean(dv > 0):.2f}"
            c += f" | {g[f'chg_{a}'].mean():6.1f} ({g[f'fix_{a}'].mean():5.1f}/{g[f'brk_{a}'].mean():5.1f})"
            log(f"    {name:15s} [{SCEN[name][0]}] {c}")

    log("\n-- 5-1. 추가 차이 (design 5.1): 시나리오별 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 (R 1 시나리오는 bootstrap 95% 구간)")
    for a, b in EXTRA:
        log(f"  [{a} − {b}]")
        for name in ORDER:
            dv = agg.get_group(name)[f"d_{a}__{b}"]
            MEAN_D[(name, f"{a}__{b}")] = dv.mean()
            if name in BOOT:
                lo, hi = BOOT[name][f"{a}__{b}"]
                log(f"    {name:15s} [{SCEN[name][0]}] {dv.mean():+.4f} ({lo:+.4f}, {hi:+.4f})")
            else:
                log(f"    {name:15s} [{SCEN[name][0]}] {dv.mean():+.4f} [{dv.min():+.4f}, {dv.max():+.4f}] {np.mean(dv > 0):.2f}")

    # 쌍별 상위 10, 라벨별 recall Δ
    for s in ("m6", "m3"):
        if s not in ORDER:
            continue
        cnt = sorted(PAIR_CNT[s].items(), key=lambda kv: -kv[1])[:10]
        log(f"\n-- 5-2. [{s}] SEL이 바꾼 지문 쌍별 (정답, BASE 예측 → SEL 예측) 상위 10개 (반복 {args.R}개 합): "
            + "; ".join(f"({LABELS[t]}, {LABELS[o]} → {LABELS[n]}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt))
        rd = np.nanmean(np.stack(RECALL[s]), axis=0)
        log(f"   [{s}] 라벨별 recall Δ(SEL − BASE), 반복 평균: " + ", ".join(f"{LABELS[k]} {rd[k]:+.4f}" for k in range(K)))
        log(f"   [{s}] gpt-5.5 {rd[LABELS.index('gpt-5.5')]:+.4f}, kimi-k3 {rd[LABELS.index('kimi-k3')]:+.4f}")

    # ------------------------------------------------------------ 6. 그룹 요약
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    SM = [s for s in ("m6", "m3", "m2") if s in ORDER]
    HG = [s for s in ORDER if SCEN[s][0] == "H"]
    SG = [s for s in ORDER if SCEN[s][0] == "S"]
    log(f"\n== 6. 그룹 요약{'' if FULL else ' — 일부 시나리오 또는 R이 기본값이 아니라 참고용'} {el()}")
    log(f"  P 6개 {P6}, P 7개 {P7}, 작은 묶음 {SM}, H {HG}")
    for a in REPORT:
        log(f"  [{a}] H: " + ", ".join(f"{s} {MEAN_D[(s, a)]:+.4f}" for s in HG)
            + (f" | 최솟값 {min(MEAN_D[(s, a)] for s in HG):+.4f}" if HG else ""))
        log(f"  [{a}] S(참고): " + ", ".join(f"{s} {MEAN_D[(s, a)]:+.4f}" for s in SG))

    # Δ̄ bootstrap: sim_h24.py와 같은 프롬프트 가중치 w_p (1,000회, seed 0)
    NB = 1000
    pidx = {p: i for i, p in enumerate(PROMPTS)}
    rng = np.random.default_rng(0)
    CHOICE = np.stack([rng.choice(len(PROMPTS), len(PROMPTS)) for _ in range(NB)])
    W = np.stack([np.bincount(c, minlength=len(PROMPTS)) for c in CHOICE]).astype(float)

    def tabs(yy, pr, pred):
        pi = np.array([pidx[p] for p in pr])
        sup = np.zeros((len(PROMPTS), K))
        hit = np.zeros((len(PROMPTS), K))
        np.add.at(sup, (pi, yy), 1.0)
        np.add.at(hit, (pi[pred == yy], yy[pred == yy]), 1.0)
        return hit, sup

    def wba(hit, sup, Wm):
        h, s = Wm @ hit, Wm @ sup
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(s > 0, h / s, np.nan)
        return np.nanmean(r, axis=1)

    chk_rng = np.random.default_rng(123)
    keys = list(STORE)
    if keys:
        for _ in range(3):
            key = keys[chk_rng.integers(len(keys))]
            arm = ARMS_ALL[chk_rng.integers(len(ARMS_ALL))]
            b = int(chk_rng.integers(NB))
            yy, pr, preds = STORE[key]
            w_ba = float(wba(*tabs(yy, pr, preds[arm]), W[b:b + 1])[0])
            rws = {p: np.where(pr == p)[0] for p in PROMPTS}
            idx = np.concatenate([rws[PROMPTS[c]] for c in CHOICE[b]])
            c_ba = bas(yy[idx], preds[arm][idx])
            assert abs(w_ba - c_ba) < 1e-12, (key, arm, b, w_ba, c_ba)
            log(f"  가중 BA 확인: {key[0]} seed {key[1]} {arm} 반복 {b}: 가중 {w_ba:.10f} = 이어 붙임 {c_ba:.10f}")

    def boot_group(scens, a, b0):
        per = []
        for s in scens:
            seeds = sorted(k[1] for k in STORE if k[0] == s)
            per.append(np.mean([wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][a]), W)
                                - wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][b0]), W) for sd in seeds], axis=0))
        return np.mean(per, axis=0) if per else np.full(NB, np.nan)

    RES = {}
    PAIRS = [(a, "BASE") for a in COMP] + EXTRA
    for a, b0 in PAIRS:
        kk = a if b0 == "BASE" else f"{a}__{b0}"
        bd = boot_group(P6, a, b0)
        bs = boot_group(SM, a, b0)
        dbar = float(np.mean([MEAN_D[(s, kk)] for s in P6])) if P6 else np.nan
        small = float(np.mean([MEAN_D[(s, kk)] for s in SM])) if SM else np.nan
        p7 = {s: MEAN_D[(s, kk)] for s in P7}
        hmin = min(MEAN_D[(s, kk)] for s in HG) if HG else np.nan
        RES[kk] = dict(dbar=dbar, p7=p7, p7min=min(p7.values()) if p7 else np.nan, bd=bd, P=float(np.mean(bd > 0)),
                       lo=float(np.percentile(bd, 2.5)), hi=float(np.percentile(bd, 97.5)), small=small,
                       slo=float(np.percentile(bs, 2.5)), shi=float(np.percentile(bs, 97.5)), hmin=hmin,
                       sc={s: MEAN_D[(s, kk)] for s in ORDER})
        log(f"  [{a} − {b0}] P 6개 Δ̄ {dbar:+.4f} ({dbar:+.6f}), bootstrap P(Δ̄ > 0) {RES[kk]['P']:.3f}, 2.5 / 97.5 백분위수 "
            f"{RES[kk]['lo']:+.4f} / {RES[kk]['hi']:+.4f} | P 7개 평균 Δ: " + ", ".join(f"{s} {v:+.4f}" for s, v in p7.items())
            + f" (최솟값 {RES[kk]['p7min']:+.4f}) | 작은 묶음 평균 Δ(" + "·".join(SM) + f") {small:+.4f} ({small:+.6f}) "
            f"[bootstrap {RES[kk]['slo']:+.4f}, {RES[kk]['shi']:+.4f}] | H {len(HG)}개 최솟값 {hmin:+.4f}")
    res_js = {k: {kk: v for kk, v in r.items() if kk != "bd"} for k, r in RES.items()}
    (Path(args.csv).parent / f"sim_res{TAG}.json").write_text(json.dumps(res_js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # ------------------------------------------------------------ 5.2 옛 표본 비교
    if OLD:
        log(f"\n== 5.2 옛 표본 비교 (참고, 판정 안 함): 옛 난수(crc32(이름), seed 0~19)의 평균 Δ(군 − BASE) {el()}")
        newp = OUT / "sim_runs.csv"
        newdf = pd.read_csv(newp) if (newp.exists() and not SELF) else None
        if newdf is not None:
            log(f"  새 표본 값: {newp} (수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(newp.stat().st_mtime))})")
        for s in ("m6", "m3", "mvar", "m2"):
            if s not in ORDER:
                continue
            cells = []
            for a in ("SEL", "ALLK", "S24k"):
                c = f"{a} 옛 {MEAN_D[(s, a)]:+.4f}"
                if newdf is not None:
                    c += f" / 새 {newdf[newdf.scen == s][f'd_{a}'].mean():+.4f}"
                cells.append(c)
            log(f"  {s:5s} " + " | ".join(cells))
        log(f"\n{DONE} {el()}")
        return

    # ------------------------------------------------------------ 판정 입력 (design 7장)
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){'' if FULL and not SELF else ' — 참고용 실행'} {el()}")
    r = RES["SEL"]
    c2 = r["dbar"] > 0 and r["P"] >= 0.90
    c3 = r["p7min"] >= -0.0030
    c5 = r["small"] >= 0.0040
    c6 = r["hmin"] >= -0.0030
    log(f"  C2 (주) G2 test 경로 P 6개 Δ̄ (SEL − BASE) {r['dbar']:+.4f} ({r['dbar']:+.6f}) (기준 > 0) -> {tf(r['dbar'] > 0)} | "
        f"P(Δ̄ > 0) {r['P']:.3f} (기준 ≥ 0.90) -> {tf(r['P'] >= 0.90)} | 2.5 / 97.5 {r['lo']:+.4f} / {r['hi']:+.4f} | C2 -> {tf(c2)}")
    log(f"  C3 P 7개 시나리오 평균 Δ(SEL − BASE)의 최솟값 {r['p7min']:+.4f} ({r['p7min']:+.6f}) (기준 ≥ −0.0030) -> {tf(c3)}")
    log(f"  C5 (주) 작은 묶음 평균 Δ(SEL − BASE) = " + ", ".join(f"{s} {MEAN_D[(s, 'SEL')]:+.4f}" for s in SM)
        + f"의 평균 {r['small']:+.4f} ({r['small']:+.6f}) (기준 ≥ +0.0040) -> {tf(c5)}")
    log(f"  C6 묶음 틀림 H {len(HG)}개 평균 Δ(SEL − BASE) " + ", ".join(f"{s} {MEAN_D[(s, 'SEL')]:+.4f}" for s in HG)
        + f", 최솟값 {r['hmin']:+.4f} ({r['hmin']:+.6f}) (기준 ≥ −0.0030) -> {tf(c6)}")
    e = json.loads(P0_JSON.read_text(encoding="utf-8"))
    p0 = bool(e["P0"]["pass"])
    log(f"  P0 ({P0_JSON}): {'통과' if p0 else '거짓'}")
    log("  함께 보고 (판정 안 함): 군 − 짝의 Δ̄ · P(Δ̄ > 0) · P7 최솟값 · 작은 묶음 평균 Δ · H 최솟값")
    for kk in REPORT:
        ra = RES[kk]
        log(f"    {kk:16s} Δ̄ {ra['dbar']:+.4f} P {ra['P']:.3f} | P7 최솟값 {ra['p7min']:+.4f} | 작은 묶음 {ra['small']:+.4f} | "
            f"m6 {ra['sc'].get('m6', np.nan):+.4f}, m3 {ra['sc'].get('m3', np.nan):+.4f}, m2 {ra['sc'].get('m2', np.nan):+.4f} | H 최솟값 {ra['hmin']:+.4f}")
    dr = {d: (RES[a]["dbar"], RES[a]["small"]) for d, a in ((0, "SEL"), (1, "SEL_d1"), (2, "SEL_d2"))}
    log("  SEL draw 0·1·2 잡음: Δ̄ " + " / ".join(f"{dr[d][0]:+.4f}" for d in dr) + " | 작은 묶음 평균 Δ " + " / ".join(f"{dr[d][1]:+.4f}" for d in dr)
        + f" | 범위 Δ̄ {max(v[0] for v in dr.values()) - min(v[0] for v in dr.values()):.4f}, 작은 묶음 "
        f"{max(v[1] for v in dr.values()) - min(v[1] for v in dr.values()):.4f}")
    rej = [("P0 거짓", not p0), ("C2 Δ̄ ≤ 0", r["dbar"] <= 0), ("P(Δ̄ > 0) < 0.70", r["P"] < 0.70), ("작은 묶음 평균 Δ ≤ 0", r["small"] <= 0)]
    adopt = p0 and c2 and c3 and c5 and c6
    concl = "채택(LB 후보)" if adopt else "기각" if any(v for _, v in rej) else "보류"
    log(f"  기각 규칙: " + ", ".join(f"{n} -> {tf(v)}" for n, v in rej))
    log(f"  종합 (design 7장 결론 규칙): P0 {'통과' if p0 else '거짓'}, C2 {tf(c2)}, C3 {tf(c3)}, C5 {tf(c5)}, C6 {tf(c6)} "
        f"-> 규칙상 {concl} (판정은 S2)")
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
