"""실험 14-H42 G2 test 경로 시뮬레이션 (design.md 5.5, 재현 점검 R2·R3, 끝에 8장 C2·C3 입력). CPU만.

analysis_v14/H40_typo/sim_h40.py(sim_h29.py 복사본)를 복사해(import하지 않음) 바꿨습니다:
  - 군 = 설계 4장의 11개: BASE, SEL, RA, RB, SELP, END, PUB_a, PUB_b, SOV4, BASE_D, SEL_D (h42lib.arm_lps, h42_p0.py SK 표와 같은 함수).
    경로 (게이트 뒤 군 SEL·RA·RB·SELP): G[src] → 형제 잔차 단계(행 i: c_{fold(src_i)}, q_oof[src_i]) → G2(추정 묶음) → 200행 이상이면
    Sinkhorn → argmax. END·PUB_a·PUB_b·SOV4: G[src] → G2 → Sinkhorn → 단계 → argmax. BASE_D·SEL_D: GC4[src]에서 같은 경로.
    c_f·SELP 끈 쌍은 h42_p0.py가 쓴 out/v14/H42/sel.json.
  - 난수 = H29와 같은 평가 표본 default_rng([crc32("h29_" + 이름), seed]), seed 0~39 (m18·merge_m18_f0.3은 R 1), 19시나리오 682표본.
  - 그룹 값(H29 sim과 같은 방식): P6 Δ̄와 bootstrap(프롬프트 가중치 1,000회, seed 0) P(Δ̄ > 0)·2.5/97.5, P7 시나리오 평균 Δ 최솟값,
    H 6개 최솟값, 시나리오별 평균 Δ [반복 최소, 최대]·고침·망침. Δ = 군 − 기준 (SEL_D는 BASE_D, 나머지는 BASE; BASE_D − BASE는 참고).
  - SEL 형제 쌍별 바뀜/고침/망침: m18·m6·m3 반복 합 (같은 회사면 형제 쌍 27개, 아니면 회사 밖).
  - R3: BASE (시나리오, seed)별 BA = out/v14/H29/sim_runs.csv ba_BASE, BASE_D = out/v14/H31/sim_runs.csv ba_D4P (682개, ≤ 1e-9).
  - --selftest: 모든 c = ZERO, SELP 끈 쌍 없음, PUB_a·PUB_b·SOV4 ZERO → 모든 군 예측 = BASE(SEL_D는 BASE_D), max|lp′ − lp| = 0 (R2).
8장 줄은 h42_verdict.py가 p0.json과 sim_res.json을 함께 읽어 찍습니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H42_sibres/sim_h42.py [--selftest] [--R n] [--scen a,b] [--csv 경로]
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
from h42lib import (ARMS, CLUSTER_DISTANCE, K, LABELS, OUT, PAIRS, REF, ROOT, Models, _lsm, arm_lps, bas, cname,  # noqa: E402
                    fast_clusters, load_all, load_picks, load_v4, pair_name, pair_of, path_lp, text_features)
from h1lib import W_BASE, Blend, fmt  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=None)
ap.add_argument("--scen", default="")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--csv", default=None)
args = ap.parse_args()
SELF = args.selftest
EVAL_R = 40
R_FULL = EVAL_R
if args.R is None:
    args.R = R_FULL
SUB = OUT / "selftest" if SELF else OUT
if args.csv is None:
    args.csv = str((SUB / "quick" if (args.scen or args.R != R_FULL) else SUB) / "sim_runs.csv")
SEL_JSON = OUT / "sel.json"

REF_CSV = ROOT / "out/v14/H29/sim_runs.csv"   # R3 기준 (design 6장)
REF_CSV_D = ROOT / "out/v14/H31/sim_runs.csv"  # R3 BASE_D 기준 (ba_D4P)
FAIL = "### H42 시뮬레이션 실패"
DONE = "### H42 시뮬레이션 끝"
COMP = [a for a in ARMS if a != "BASE"]
R2REF = {a: ("BASE_D" if a in ("BASE_D", "SEL_D") else "BASE") for a in ARMS}
REPORT = COMP


def eval_rng(name, seed):
    """H29 평가 표본 난수 (h29lib.eval_rng 새 난수와 같음): default_rng([crc32("h29_" + 이름), seed])."""
    return np.random.default_rng([zlib.crc32(("h29_" + name).encode()), seed])


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    # ------------------------------------------------------------ 0. 입력
    log(f"== 0. 입력 {el()} | 난수 새(crc32(\"h29_\" + 이름), seed 0~39){' — SELFTEST (모든 c = ZERO, SELP 끈 쌍 없음, PUB_a·PUB_b·SOV4 ZERO)' if SELF else ''}")
    X = load_all()
    G, y, fold, train, D = X["G"], X["y"], X["fold"], X["train"], X["D"]
    G_v10 = X["G_v10"]
    TEXT = train.text.fillna("").astype(str).values
    PROMPT = train.prompt_id.values
    N = len(y)
    ALL = np.arange(N)
    GC4 = X["GC4"]
    M = Models(text_features(TEXT), y, fold)
    QO = M.q_oof
    V4 = load_v4(y, fold)
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개 | 군 {ARMS}")

    # ------------------------------------------------------------ 1. 게이트 재현 (sim_h29.py와 같음)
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
    PICKS, c_full = load_picks(SEL_JSON, SELF)
    if not SELF:
        log(f"  c_f: {SEL_JSON} (수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(SEL_JSON.stat().st_mtime))})")
    for a, v in PICKS.items():
        if a == "SELP_E":
            continue
        log(f"    {a:4s}: fold별 " + " / ".join(cname(c) for c in v))
    log(f"    c_full (커널용, 시뮬레이션에 안 씀): {cname(c_full)}")
    log(f"    SELP 끈 쌍: " + " / ".join(f"f{f} " + (", ".join(pair_name(p) for p in sorted(PICKS['SELP_E'][f])) or "없음") for f in range(5)))
    log(f"  OOF 게이트 뒤 argmax BA BASE {bas(y, G.argmax(1)):.4f}, D4P {bas(y, GC4.argmax(1)):.4f}")

    # ------------------------------------------------------------ 시나리오 (sim_h29.py와 같은 코드)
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

    ORDER = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25",
             "merge_m6_f0.3", "merge_m3_f0.3", "m1", "merge_m9_f0.3", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid"]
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
        return SCEN[name][1](eval_rng(name, seed))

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
    SIBP = {p: [0, 0, 0] for p in PAIRS + ["회사 밖"]}     # SEL 형제 쌍별 바뀜/고침/망침, m18·m6·m3 반복 합
    RECALL = {s: [] for s in ("m6", "m3")}
    for name in ORDER:
        group, _, r1 = SCEN[name]
        R = 1 if r1 else args.R
        for seed in range(R):
            d = make(name, seed)
            rows, src, yy = d["rows"], d["src"], d["yy"]
            cl = apply_merge(clusters_for(rows, CLUSTER_DISTANCE), rows, d["merge"])
            # 행 단위: 지문 i의 단계에는 c_{fold(src_i)}, q_oof[src_i](= M_{fold(src_i)}, 본문 TEXT[src_i]), v4[src_i] (dup·iid는 빌려 온 지문)
            Gs = G[src]
            LP = arm_lps(Gs, GC4[src], QO[src], V4[src], fold[src], cl, PICKS, selftest=SELF)
            preds = {a: LP[a].argmax(1) for a in ARMS}
            if SELF:
                max_dev = max(max_dev, max(float(np.abs(LP[a] - LP[R2REF[a]]).max()) for a in COMP if a != "BASE_D"))
            rec = dict(scen=name, group=group, seed=seed, n=len(rows))
            rec["ba_BASE"] = bas(yy, preds["BASE"])
            for a in COMP:
                rec[f"ba_{a}"] = bas(yy, preds[a])
            for a in COMP:
                r0 = REF[a]
                rec[f"d_{a}"] = rec[f"ba_{a}"] - rec[f"ba_{r0}"]
                ch = preds[a] != preds[r0]
                oka, okb = preds[a] == yy, preds[r0] == yy
                rec[f"chg_{a}"] = int(ch.sum())
                rec[f"fix_{a}"] = int((ch & oka & ~okb).sum())
                rec[f"brk_{a}"] = int((ch & okb & ~oka).sum())
            if name in ("m18", "m6", "m3"):
                pb, pa = preds["SEL"], preds["BASE"]
                for i in np.where(pb != pa)[0]:
                    pp = pair_of(pa[i], pb[i])
                    v = SIBP[pp if pp is not None else "회사 밖"]
                    v[0] += 1
                    v[1] += int(pb[i] == yy[i])
                    v[2] += int(pa[i] == yy[i])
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
                BOOT[name] = {a: boot(yy, PROMPT[rows], preds[REF[a]], preds[a]) for a in COMP}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)

    # ------------------------------------------------------------ 3. R3 / R2
    log(f"\n== 3. 재현 점검 R3: BASE의 (scen, seed)별 BA vs {REF_CSV.relative_to(ROOT)} ba_BASE {el()}")
    ref = pd.read_csv(REF_CSV)[["scen", "seed", "n", "ba_BASE"]].rename(columns={"ba_BASE": "ref_BASE", "n": "ref_n"})
    mg = df[["scen", "seed", "n", "ba_BASE"]].merge(ref, on=["scen", "seed"], how="left")
    miss = int(mg.ref_BASE.isna().sum())
    d3 = float((mg.ba_BASE - mg.ref_BASE).abs().max())
    nn = int((mg.n != mg.ref_n).sum())
    refd = pd.read_csv(REF_CSV_D)[["scen", "seed", "n", "ba_D4P"]].rename(columns={"ba_D4P": "ref_D", "n": "ref_nD"})
    mgd = df[["scen", "seed", "n", "ba_BASE_D"]].merge(refd, on=["scen", "seed"], how="left")
    missd = int(mgd.ref_D.isna().sum())
    d3d = float((mgd.ba_BASE_D - mgd.ref_D).abs().max())
    nnd = int((mgd.n != mgd.ref_nD).sum())
    ok3 = (miss == 0 and nn == 0 and d3 <= 1e-9 and missd == 0 and nnd == 0 and d3d <= 1e-9 and (not FULL or len(mg) == 682))
    log(f"  R3 (scen, seed) {len(mg)}개{' (기대 682)' if FULL else ' (일부 실행)'} | BASE vs H29 ba_BASE 최대 절대 차이 {d3:.3g}, 지문 수 다른 표본 {nn}개, "
        f"기준 csv에 없는 표본 {miss}개 | BASE_D vs {REF_CSV_D.relative_to(ROOT)} ba_D4P 최대 절대 차이 {d3d:.3g}, 지문 수 다른 표본 {nnd}개, "
        f"없는 표본 {missd}개 (기준 ≤ 1e-9) -> {'맞음' if ok3 else '틀림'}")
    if not ok3:
        log(f"{FAIL}: 재현 점검 R3 어긋남")
        sys.exit(2)
    if SELF:
        dcols = [f"d_{a}" for a in COMP if a != "BASE_D"] + [f"chg_{a}" for a in COMP if a != "BASE_D"]
        nz = int((df[dcols] != 0).to_numpy().sum())
        ok = nz == 0 and max_dev == 0.0
        log(f"  R2 SELFTEST (모든 c = ZERO, SELP 끈 쌍 없음, PUB·SOV4 ZERO): 군 {[a for a in COMP if a != 'BASE_D']}의 max|lp′ − 기준 lp| "
            f"(SEL_D는 BASE_D, 나머지 BASE) {max_dev:.3g} (기준 정확히 0) | "
            f"Δ·바뀐 지문 0 아닌 값 {nz}개 (기준 0), 표본 {len(df)}개 -> {'통과' if ok else '어긋남'}")
        if not ok:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 4. 평균 BA
    COLS = ["BASE", *COMP]
    log("\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = v11 (게이트 → G2 → Sinkhorn), BASE_D = D4P, 군은 설계 4장")
    log(f"  {'시나리오':15s} {'':3s} " + " ".join(f"{c:>9s}" for c in COLS))
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{c}'].mean():9.4f}" for c in COLS))

    # ------------------------------------------------------------ 5. Δ
    log("\n-- 5. 평균 Δ = BA(군) − BA(기준), 같은 시나리오·seed에서 짝지음 (기준: SEL_D는 BASE_D, 나머지 BASE). 칸: 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 "
        "| 달라진 지문 (고침/망침) 반복 평균")
    log("        m18·merge_m18_f0.3은 R = 1이라 칸: Δ (프롬프트 단위 paired bootstrap 1,000회 95% 구간, 참고)")
    MEAN_D = {}
    for a in COMP:
        log(f"  [{a} − {REF[a]}]")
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

    # SEL 형제 쌍별 (m18·m6·m3 합)
    if all(s in ORDER for s in ("m18", "m6", "m3")):
        nzp = [(k, v) for k, v in SIBP.items() if v[0] > 0]
        log("\n-- 5-1. SEL 형제 쌍별 바뀜/고침/망침 (m18·m6·m3 반복 합, (BASE 예측, SEL 예측)이 같은 회사면 형제 쌍): "
            + ("; ".join(f"{pair_name(k) if k != '회사 밖' else k} {v[0]}/{v[1]}/{v[2]}" for k, v in nzp) if nzp else "바뀐 지문 없음"))
        tot = np.sum([v for v in SIBP.values()], axis=0)
        log(f"   합계 바뀜 {tot[0]}, 고침 {tot[1]}, 망침 {tot[2]}")

    # 쌍별 상위 10, 라벨별 recall Δ
    for s in ("m6", "m3"):
        if s not in ORDER:
            continue
        cnt = sorted(PAIR_CNT[s].items(), key=lambda kv: -kv[1])[:10]
        log(f"\n-- 5-2. [{s}] SEL이 바꾼 지문 쌍별 (정답, BASE 예측 → SEL 예측) 상위 10개 (반복 {args.R}개 합): "
            + ("; ".join(f"({LABELS[t]}, {LABELS[o]} → {LABELS[n]}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt)
               if cnt else "없음"))
        rd = np.nanmean(np.stack(RECALL[s]), axis=0)
        log(f"   [{s}] 라벨별 recall Δ(SEL − BASE), 반복 평균: " + ", ".join(f"{LABELS[k]} {rd[k]:+.4f}" for k in range(K)))

    # ------------------------------------------------------------ 6. 그룹 요약
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    HG = [s for s in ORDER if SCEN[s][0] == "H"]
    SG = [s for s in ORDER if SCEN[s][0] == "S"]
    log(f"\n== 6. 그룹 요약{'' if FULL else ' — 일부 시나리오 또는 R이 기본값이 아니라 참고용'} {el()}")
    log(f"  P 6개 {P6}, P 7개 {P7}, H {HG}")
    for a in REPORT:
        log(f"  [{a}] H: " + ", ".join(f"{s} {MEAN_D[(s, a)]:+.4f}" for s in HG)
            + (f" | 최솟값 {min(MEAN_D[(s, a)] for s in HG):+.4f}" if HG else ""))
        log(f"  [{a}] S(참고): " + ", ".join(f"{s} {MEAN_D[(s, a)]:+.4f}" for s in SG))

    # Δ̄ bootstrap: sim_h29.py와 같은 프롬프트 가중치 w_p (1,000회, seed 0)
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

    def boot_group(scens, a, b0):
        per = []
        for s in scens:
            seeds = sorted(k[1] for k in STORE if k[0] == s)
            per.append(np.mean([wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][a]), W)
                                - wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][b0]), W) for sd in seeds], axis=0))
        return np.mean(per, axis=0) if per else np.full(NB, np.nan)

    RES = {}
    for a in COMP:
        bd = boot_group(P6, a, REF[a])
        dbar = float(np.mean([MEAN_D[(s, a)] for s in P6])) if P6 else np.nan
        p7 = {s: MEAN_D[(s, a)] for s in P7}
        hm = {s: MEAN_D[(s, a)] for s in HG}
        p7min_s = min(p7, key=p7.get) if p7 else None
        RES[a] = dict(dbar=dbar, p7=p7, p7min=p7[p7min_s] if p7 else np.nan, p7min_scen=p7min_s, P=float(np.mean(bd > 0)),
                      lo=float(np.percentile(bd, 2.5)), hi=float(np.percentile(bd, 97.5)),
                      hmin=min(hm.values()) if hm else np.nan, hmin_scen=min(hm, key=hm.get) if hm else None,
                      sc={s: MEAN_D[(s, a)] for s in ORDER},
                      fix={s: float(agg.get_group(s)[f"fix_{a}"].mean()) for s in ORDER},
                      brk={s: float(agg.get_group(s)[f"brk_{a}"].mean()) for s in ORDER},
                      chg={s: float(agg.get_group(s)[f"chg_{a}"].mean()) for s in ORDER})
        r = RES[a]
        log(f"  [{a} − {REF[a]}] P 6개 Δ̄ {dbar:+.4f} ({dbar:+.6f}), bootstrap P(Δ̄ > 0) {r['P']:.3f}, 2.5 / 97.5 백분위수 "
            f"{r['lo']:+.4f} / {r['hi']:+.4f} | P 7개 평균 Δ: " + ", ".join(f"{s} {v:+.4f}" for s, v in p7.items())
            + f" (최솟값 {r['p7min']:+.4f}, {p7min_s}) | H {len(HG)}개 최솟값 {r['hmin']:+.4f} ({r['hmin_scen']})")
    sibp = {(pair_name(k) if k != "회사 밖" else k): v for k, v in SIBP.items()}
    res_js = dict(full=FULL, selftest=SELF, R3=dict(n=len(mg), maxdiff=d3, maxdiff_D=d3d, ok=ok3), arms=RES, ref=REF, sel_pairs_m18_m6_m3=sibp)
    (Path(args.csv).parent / "sim_res.json").write_text(json.dumps(res_js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  저장: {Path(args.csv).parent / 'sim_res.json'}")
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
