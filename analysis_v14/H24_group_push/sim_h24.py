"""실험 14-H24 test 경로 시뮬레이션 (design.md 5.2 G2 test 경로, 재현 점검 R3(302개), 끝에 7장 C1·C2·C3·C5·C6과 종합). CPU만 씁니다.

analysis_v14/H1_style_emb/sim_h1se.py를 복사해(import하지 않음) 군을 설계 4장 전부로 바꿨습니다:
  BASE, SEL, S, B, F, H24n, SEL_d1, SEL_d2, SEL_or, V1, HUNG_or, C4, C4+SEL.
군의 경로: 점수 → (보정 Ĝ = G − S·A_{fold(src)}, S는 그 표본의 묶음으로) → G2 → 지문 200개 이상이면 Sinkhorn → argmax
(H24n은 G2 없이, SEL_or는 묶음 = 참 prompt_id, V1은 BASE 최종 lp 뒤 묶음별 Hungarian, HUNG_or는 prompt_id Hungarian,
C4·C4+SEL은 D4P G′). 계산은 h24lib.arm_preds (h24_p0.py와 같은 함수).
G는 h24lib.load_all()의 v11 G(h1lib Blend, DeBERTa H4, common._lsm; sim_h1se.py의 G_BASE와 같은 식)입니다.
시나리오 17개, 난수 규칙 default_rng([crc32(이름), seed]), Δ̄와 그 bootstrap은 sim_h1se.py 그대로입니다.
H1 common.py·h1lib.py는 import만, H6 gamma_cell.py는 읽어서 exec만 합니다(h24lib 안에서).
C1과 P0는 h24_p0.py가 쓴 out/v14/H24/h24_p0.json에서 읽습니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H24_group_push/sim_h24.py
      옵션: --R 20 (반복 수), --scen m6,m3 (일부 시나리오만, 점검용), --csv out/v14/H24/sim_runs.csv,
            --selftest (모든 fold A = 0, out/v14/H24/selftest/: A로 보정하는 군의 Ĝ = 입력, 짝 Δ·바뀐 지문이 정확히 0인지 확인)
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
from h24lib import (ARMS_ALL, CLUSTER_DISTANCE, K, OUT, REF_OF, ROOT, _lsm, arm_preds, bas,  # noqa: E402
                    fast_clusters, load_all, load_fits)
from h1lib import W_BASE, Blend, fmt  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--csv", default=None)
args = ap.parse_args()
SELF = args.selftest
if args.csv is None:
    args.csv = str(OUT / ("selftest/sim_runs.csv" if SELF else "quick/sim_runs.csv" if (args.scen or args.R != 20) else "sim_runs.csv"))
P0_JSON = OUT / ("selftest/h24_p0.json" if SELF else "h24_p0.json")

REF_CSV = ROOT / "out/v12/H12/sim_runs.csv"   # R3 기준 (design 2.1)
FAIL = "### H24 시뮬레이션 실패"
DONE = "### H24 시뮬레이션 끝"
# 추가 차이 (design 5.2): (군, 기준)
EXTRA = [("SEL", "V1"), ("SEL_or", "SEL"), ("C4+SEL", "C4")]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    # ------------------------------------------------------------ 0. 입력
    log(f"== 0. 입력 {el()}{' — SELFTEST (모든 fold A = 0)' if SELF else ''}")
    X = load_all()
    G, GC4, y, fold, train, D = X["G"], X["GC4"], X["y"], X["fold"], X["train"], X["D"]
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
    FITS, z0 = load_fits(SELF)
    if z0 is not None:
        log(f"  보정 A: {OUT / 'fits_d0.npz'} (수정 시각 "
            f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((OUT / 'fits_d0.npz').stat().st_mtime))}), fits_d1.npz, fits_d2.npz")
    ARMS = list(ARMS_ALL)
    COMP = [a for a in ARMS if a != "BASE"]
    for a in ("BASE", "C4"):
        log(f"  OOF 게이트 뒤 argmax BA {a} {bas(y, (G if a == 'BASE' else GC4).argmax(1)):.4f}")

    # ------------------------------------------------------------ 시나리오 (sim_h1se.py와 같은 코드)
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

    ORDER = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25",
             "m1", "merge_m9_f0.3", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid"]
    assert set(ORDER) == set(SCEN)
    if args.scen:
        want = args.scen.split(",")
        assert all(s in SCEN for s in want), f"모르는 시나리오: {want}"
        ORDER = [s for s in ORDER if s in want]
    FULL = len(ORDER) == len(SCEN) and args.R == 20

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
        rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
        return SCEN[name][1](rng)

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
    for name in ORDER:
        group, _, r1 = SCEN[name]
        R = 1 if r1 else args.R
        for seed in range(R):
            d = make(name, seed)
            rows, src, yy = d["rows"], d["src"], d["yy"]
            cl = apply_merge(clusters_for(rows, CLUSTER_DISTANCE), rows, d["merge"])
            # 행 단위: 지문 i의 보정에는 A_{fold(src_i)}, 점수는 src 지문, 묶음은 rows의 text (dup은 빌려 온 지문의 fold)
            preds, dev = arm_preds(ARMS, G[src], GC4[src], fold[src], cl, PROMPT[rows], TEXT[rows].tolist(), FITS)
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
            for a, b in EXTRA + [(a, b) for a, b in REF_OF.items() if b != "BASE"]:
                rec[f"d_{a}__{b}"] = rec[f"ba_{a}"] - rec[f"ba_{b}"]
            if SELF:
                rec["self_nz"] = sum(int((preds[a] != preds[b]).sum()) for a, b in REF_OF.items())
            recs.append(rec)
            if group == "P":
                STORE[(name, seed)] = (yy, PROMPT[rows], preds)
            if r1:
                BOOT[name] = {a: boot(yy, PROMPT[rows], preds["BASE"], preds[a]) for a in COMP}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)

    # ------------------------------------------------------------ 3. R3
    log(f"\n== 3. 재현 점검 R3: BASE의 (scen, seed)별 BA vs {REF_CSV.relative_to(ROOT)} BASE 줄(ba_BASE) {el()}")
    ref = pd.read_csv(REF_CSV)[["scen", "seed", "n", "ba_BASE"]].rename(columns={"ba_BASE": "ref_BASE", "n": "ref_n"})
    mg = df[["scen", "seed", "n", "ba_BASE"]].merge(ref, on=["scen", "seed"], how="left")
    miss = int(mg.ref_BASE.isna().sum())
    d4 = float((mg.ba_BASE - mg.ref_BASE).abs().max())
    nn = int((mg.n != mg.ref_n).sum())
    ok4 = miss == 0 and nn == 0 and d4 <= 1e-9 and (not FULL or len(mg) == 302)
    log(f"  (scen, seed) {len(mg)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 {d4:.3g}, 지문 수 다른 표본 {nn}개, "
        f"기준 csv에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if ok4 else '틀림'}")
    if not ok4:
        log(f"{FAIL}: 재현 점검 R3 어긋남")
        sys.exit(2)
    if SELF:
        dcols = [f"d_{a}" for a, b in REF_OF.items() if b == "BASE"] + [f"chg_{a}" for a, b in REF_OF.items() if b == "BASE"] \
            + [f"d_{a}__{b}" for a, b in REF_OF.items() if b != "BASE"]
        nz = int((df[dcols] != 0).to_numpy().sum()) + int(df.self_nz.sum())
        ok = nz == 0 and max_dev == 0.0
        log(f"  R2 SELFTEST (A = 0): 보정 군의 max|Ĝ − 입력| {max_dev:.3g} (기준 정확히 0) | A = 0 짝 {list(REF_OF.items())}의 Δ·바뀐 지문 "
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

    # 5.2 추가 차이
    log("\n-- 5-1. 추가 차이 (design 5.2): 시나리오별 평균 Δ [반복 최소, 최대] Δ>0 반복 비율")
    for a, b in EXTRA:
        log(f"  [{a} − {b}]")
        for name in ORDER:
            dv = agg.get_group(name)[f"d_{a}__{b}"]
            MEAN_D[(name, f"{a}__{b}")] = dv.mean()
            log(f"    {name:15s} [{SCEN[name][0]}] {dv.mean():+.4f} [{dv.min():+.4f}, {dv.max():+.4f}] {np.mean(dv > 0):.2f}")

    # ------------------------------------------------------------ 6. 그룹 요약과 판정 입력
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    HG = [s for s in ORDER if SCEN[s][0] == "H"]
    SG = [s for s in ORDER if SCEN[s][0] == "S"]
    log(f"\n== 6. 그룹 요약{'' if FULL else ' — 일부 시나리오 또는 R ≠ 20이라 참고용'} {el()}")
    log(f"  P 6개 {P6}, P 7개 {P7}, H {HG}")
    KEYS = COMP + [f"{a}__{b}" for a, b in EXTRA]
    for a in KEYS:
        log(f"  [{a}] H: " + ", ".join(f"{s} {MEAN_D[(s, a)]:+.4f}" for s in HG)
            + (f" | 최솟값 {min(MEAN_D[(s, a)] for s in HG):+.4f}" if HG else ""))
        log(f"  [{a}] S(참고): " + ", ".join(f"{s} {MEAN_D[(s, a)]:+.4f}" for s in SG))

    # Δ̄ bootstrap (참고): sim_h6.py (5)와 같은 프롬프트 가중치 w_p (1,000회, seed 0)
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
            arm = ARMS[chk_rng.integers(len(ARMS))]
            b = int(chk_rng.integers(NB))
            yy, pr, preds = STORE[key]
            w_ba = float(wba(*tabs(yy, pr, preds[arm]), W[b:b + 1])[0])
            rws = {p: np.where(pr == p)[0] for p in PROMPTS}
            idx = np.concatenate([rws[PROMPTS[c]] for c in CHOICE[b]])
            c_ba = bas(yy[idx], preds[arm][idx])
            assert abs(w_ba - c_ba) < 1e-12, (key, arm, b, w_ba, c_ba)
            log(f"  가중 BA 확인: {key[0]} seed {key[1]} {arm} 반복 {b}: 가중 {w_ba:.10f} = 이어 붙임 {c_ba:.10f}")

    RES = {}
    PAIRS = [(a, "BASE") for a in COMP] + EXTRA
    for a, b0 in PAIRS:
        kk = a if b0 == "BASE" else f"{a}__{b0}"
        per_scen = []
        for s in P6:
            seeds = sorted(k[1] for k in STORE if k[0] == s)
            per_scen.append(np.mean([wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][a]), W)
                                     - wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][b0]), W) for sd in seeds], axis=0))
        bd = np.mean(per_scen, axis=0) if per_scen else np.full(NB, np.nan)
        dbar = float(np.mean([MEAN_D[(s, kk)] for s in P6])) if P6 else np.nan
        p7 = {s: MEAN_D[(s, kk)] for s in P7}
        hmin = min(MEAN_D[(s, kk)] for s in HG) if HG else np.nan
        RES[kk] = dict(dbar=dbar, p7=p7, p7min=min(p7.values()) if p7 else np.nan, bd=bd, hmin=hmin,
                       m6=MEAN_D.get(("m6", kk), np.nan), m3=MEAN_D.get(("m3", kk), np.nan))
        log(f"  [{a} − {b0}] P 6개 Δ̄ {dbar:+.4f} | P 7개 평균 Δ: " + ", ".join(f"{s} {v:+.4f}" for s, v in p7.items())
            + f" (최솟값 {RES[kk]['p7min']:+.4f}) | H 최솟값 {hmin:+.4f} | Δ̄ bootstrap(참고) 2.5 / 97.5 백분위수 "
            f"{np.percentile(bd, 2.5):+.4f} / {np.percentile(bd, 97.5):+.4f} (평균 {np.mean(bd):+.4f})")

    # ------------------------------------------------------------ 판정 입력 (design 7장)
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2). 보고 순서: G2 test 경로(C2·C3·C5·C6) → m 18 SK(C1)"
        f"{'' if FULL and not SELF else ' — 참고용 실행'} {el()}")
    r = RES["SEL"]
    c2 = r["dbar"] > 0
    c3 = r["p7min"] >= -0.0030
    c5 = r["m6"] > 0 and r["m3"] > 0
    c6 = r["hmin"] >= -0.0030
    log(f"  C2 test 경로 P 6개 Δ̄ (SEL − BASE, m18·m12·m9·m6·m3·mvar 평균 Δ의 같은 가중 평균) {r['dbar']:+.4f} "
        f"({r['dbar']:+.6f}) (기준 > 0) -> {tf(c2)}")
    log(f"  C3 test 경로 P 7개(+ imb) 시나리오 평균 Δ(SEL − BASE)의 최솟값 {r['p7min']:+.4f} ({r['p7min']:+.6f}) "
        f"(기준 ≥ −0.0030) -> {tf(c3)}")
    log(f"  C5 작은 묶음 m6 평균 Δ(SEL − BASE) {r['m6']:+.4f} ({r['m6']:+.6f}), m3 {r['m3']:+.4f} ({r['m3']:+.6f}) (기준 둘 다 > 0) -> {tf(c5)}")
    log(f"  C6 묶음 틀림 H 4개 평균 Δ(SEL − BASE) " + ", ".join(f"{s} {MEAN_D[(s, 'SEL')]:+.4f}" for s in HG)
        + f", 최솟값 {r['hmin']:+.4f} ({r['hmin']:+.6f}) (기준 ≥ −0.0030) -> {tf(c6)}")
    e = json.loads(P0_JSON.read_text(encoding="utf-8"))
    q = e["C1"]["SEL-BASE"]
    p0 = bool(e["P0"]["pass"])
    c1 = q["v"] >= 0.004 - 1e-12 and q["p"] >= 0.90 and q["npos"] >= 4
    log(f"  C1 (주, {P0_JSON.name}) m 18 G2 경로 Δ(SEL − BASE) {q['v']:+.4f} ({q['v']:+.6f}) (기준 ≥ +0.004) -> {tf(q['v'] >= 0.004 - 1e-12)} | "
        f"P(Δ>0) {q['p']:.3f} (기준 ≥ 0.90) -> {tf(q['p'] >= 0.90)} | Δ>0 fold {q['npos']}/5 (기준 ≥ 4) -> {tf(q['npos'] >= 4)} | "
        f"95% 구간 [{q['lo']:+.4f}, {q['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | C1 -> {tf(c1)}")
    # 함께 보고 (판정 안 함)
    log("  함께 보고 (판정 안 함): 군 − BASE의 C1(m18 Δ, P, fold) · C2(Δ̄) · C3(P7 최솟값) · C5(m6, m3) · C6(H 최솟값)")
    for a in COMP:
        qa = e["C1"].get(f"{a}-BASE")
        ra = RES[a]
        c1s = f"C1 {qa['v']:+.4f} P {qa['p']:.3f} fold {qa['npos']}/5" if qa else "C1 -"
        log(f"    {a:7s} {c1s} | Δ̄ {ra['dbar']:+.4f} | P7 최솟값 {ra['p7min']:+.4f} | m6 {ra['m6']:+.4f}, m3 {ra['m3']:+.4f} | H 최솟값 {ra['hmin']:+.4f}")
    for a, b0 in EXTRA:
        kk = f"{a}__{b0}"
        qa = e["C1"].get(f"{a}-{b0}")
        ra = RES[kk]
        log(f"    {a} − {b0}: C1 {qa['v']:+.4f} P {qa['p']:.3f} fold {qa['npos']}/5 | Δ̄ {ra['dbar']:+.4f} | P7 최솟값 {ra['p7min']:+.4f} | "
            f"m6 {ra['m6']:+.4f}, m3 {ra['m3']:+.4f} | H 최솟값 {ra['hmin']:+.4f}")
    dr = {d: (e["C1"][f"{a}-BASE"]["v"], RES[a]["dbar"], RES[a]["m3"]) for d, a in ((0, "SEL"), (1, "SEL_d1"), (2, "SEL_d2"))}
    log("  SEL draw 0·1·2 잡음: C1 Δ " + " / ".join(f"{dr[d][0]:+.4f}" for d in dr) + " | Δ̄ " + " / ".join(f"{dr[d][1]:+.4f}" for d in dr)
        + " | m3 Δ " + " / ".join(f"{dr[d][2]:+.4f}" for d in dr)
        + f" | 범위 C1 {max(v[0] for v in dr.values()) - min(v[0] for v in dr.values()):.4f}, Δ̄ "
        f"{max(v[1] for v in dr.values()) - min(v[1] for v in dr.values()):.4f}, m3 {max(v[2] for v in dr.values()) - min(v[2] for v in dr.values()):.4f}")
    rej = [("P0 거짓", not p0), ("C1 Δ ≤ 0", q["v"] <= 0), ("P(Δ>0) < 0.70", q["p"] < 0.70), ("C2 Δ̄ < −0.0020", r["dbar"] < -0.0020),
           ("m6·m3 평균 Δ 둘 다 ≤ 0", r["m6"] <= 0 and r["m3"] <= 0)]
    adopt = p0 and c1 and c2 and c3 and c5 and c6
    concl = "채택(LB 후보)" if adopt else "기각" if any(v for _, v in rej) else "보류"
    log(f"  기각 규칙: " + ", ".join(f"{n} -> {tf(v)}" for n, v in rej))
    log(f"  종합 (design 7장 결론 규칙): P0 {'통과' if p0 else '거짓'}, C1 {tf(c1)}, C2 {tf(c2)}, C3 {tf(c3)}, C5 {tf(c5)}, C6 {tf(c6)} "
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
