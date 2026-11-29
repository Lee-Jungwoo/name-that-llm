"""실험 11-H6 시뮬레이션 (design.md 3~5장). CPU만 씁니다.

묶음 크기 n_c에 따른 중심화 강도 γ(n_c). 군: BASE(H1 base_lp), G1, G2(판정군), R0, R25, R100(참고 줄).
시나리오 17개는 H1 sim.py와 같은 코드(옮겨 씀)와 같은 난수 규칙 default_rng([crc32(이름), seed])입니다.
H1 common.py는 import만 합니다(노트북 셀 30·32의 함수를 읽기만 함).

사용: .venv/bin/python -I -W ignore analysis_v11/H6_gamma_nc/sim_h6.py
      옵션: --R 20 (반복 수), --scen m6,m3 (일부 시나리오만, 점검용)
"""
import argparse
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_assign"))
from common import (CLUSTER_DISTANCE, K, ROOT, SINKHORN, SINKHORN_MIN_ROWS, bas, base_lp, center_by_cluster,  # noqa: E402
                    fast_clusters, load_oof, same_partition, sinkhorn_balance, topic_clusters)

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--csv", default=str(ROOT / "out/v11/H6/sim_runs.csv"))
args = ap.parse_args()

H1_LOG = ROOT / "analysis_v11/H1_assign/logs/sim.log"
H1_CSV = ROOT / "out/v11_H1/sim_runs.csv"
FAIL = "### H6 시뮬레이션 실패"
DONE = "### H6 시뮬레이션 끝"


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- γ(n_c) 셀 (노트북에 들어갈 코드 그대로)
GAMMA_CELL_SRC = (HERE / "gamma_cell.py").read_text(encoding="utf-8")
_ns = dict(np=np)
exec(compile(GAMMA_CELL_SRC, "gamma_cell.py", "exec"), _ns)
GAMMA_FNS, center_by_cluster_gamma = _ns["GAMMA_FNS"], _ns["center_by_cluster_gamma"]

ARMS = {"G1": GAMMA_FNS["G1"], "G2": GAMMA_FNS["G2"],
        "R0": lambda n: 0.0, "R25": lambda n: 0.25, "R100": lambda n: 1.0}
JUDGE = ("G1", "G2")
ARM_NAMES = list(ARMS)


def arm_lp(S, cl, fn):
    lp = center_by_cluster_gamma(S, cl, fn)
    if len(S) >= SINKHORN_MIN_ROWS:
        lp = sinkhorn_balance(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
    return lp


def main():
    # ------------------------------------------------------------ 입력
    log(f"== 0. 입력과 γ(n_c) {el()}")
    G, y, train = load_oof()
    TEXT = train.text.values
    PROMPT = train.prompt_id.values
    N = len(y)
    ALL = np.arange(N)
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개")
    log("  γ(n_c) n_c = 2 / 3 / 6 / 9 / 18: " + " | ".join(
        f"{a} " + " / ".join(f"{fn(n):.3f}" for n in (2, 3, 6, 9, 18)) for a, fn in [("BASE", GAMMA_FNS["const"]), *ARMS.items()]))

    # ------------------------------------------------------------ 시나리오 (H1 sim.py와 같은 코드)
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
        return dict(rows=rows, S=G[rows], yy=y[rows], merge=None)

    def with_merge(d, rng, f):
        pr = np.unique(PROMPT[d["rows"]])
        n_pairs = int(f * len(pr) / 2 + 0.5)
        ch = rng.choice(pr, 2 * n_pairs, replace=False)
        d["merge"] = list(zip(ch[0::2], ch[1::2]))
        return d

    def with_dup(d, rng, f):
        rows, S, yy = d["rows"], d["S"].copy(), d["yy"].copy()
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
            S[r], yy[r] = G[donor], a
        d.update(S=S, yy=yy)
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
        S, yy = G.copy(), y.copy()
        for p in PROMPTS:
            r = P_ROWS[p]
            used = set()
            for slot in r:
                k = int(rng.integers(K))
                own = [i for i in r if y[i] == k and i not in used]
                if own:
                    src = own[0]
                    used.add(src)
                else:
                    cand = L_ROWS[k][PROMPT[L_ROWS[k]] != p]
                    src = rng.choice(cand)
                S[slot], yy[slot] = G[src], k
        return dict(rows=ALL.copy(), S=S, yy=yy, merge=None)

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

    def size_stats(cl, pr):
        s = pd.Series(cl).value_counts()
        nc = pd.Series(cl).map(s).values  # 지문마다 자기 묶음 크기
        return dict(n_clusters=len(s), n_sz1=int((s == 1).sum()), n_sz2_5=int(((s >= 2) & (s <= 5)).sum()),
                    n_sz6_17=int(((s >= 6) & (s <= 17)).sum()), n_sz18=int((s == 18).sum()), n_gt18=int((s > 18).sum()),
                    purity=pd.crosstab(cl, pr).max(1).sum() / len(cl),
                    rows_nc2_5=int(((nc >= 2) & (nc <= 5)).sum()), rows_nc6_17=int(((nc >= 6) & (nc <= 17)).sum()),
                    rows_nc18=int((nc == 18).sum()))

    def boot(yy, pr, pa, pb, n=1000, seed=0):
        """H1 sim.py와 같은 프롬프트 단위 paired bootstrap: BA(pb) − BA(pa)의 95% 구간."""
        rng = np.random.default_rng(seed)
        ups = np.unique(pr)
        rws = {u: np.where(pr == u)[0] for u in ups}
        dd = []
        for _ in range(n):
            idx = np.concatenate([rws[u] for u in rng.choice(ups, len(ups))])
            dd.append(bas(yy[idx], pb[idx]) - bas(yy[idx], pa[idx]))
        return np.percentile(dd, 2.5), np.percentile(dd, 97.5)

    # ------------------------------------------------------------ 재현 점검 1·2 (design 3.1)
    log(f"\n== 1. 재현 점검 (design 3.1) {el()}")
    ba_g = bas(y, G.argmax(1))
    cl_full = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    n_cl = len(np.unique(cl_full))
    slow = topic_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    same = same_partition(slow, cl_full)
    ok1 = abs(ba_g - 0.6387) < 5e-5 and n_cl == 197 and same
    log(f"  점검 1: 게이트 뒤 argmax OOF BA {ba_g:.4f} (기대 0.6387 ±5e-5), 전체 행 거리 0.9 묶음 {n_cl}개 (기대 197), "
        f"fast_clusters와 노트북 topic_clusters(2,699행) 분할이 같음 {same} -> {'통과' if ok1 else '실패'}")
    d6 = make("m6", 0)
    cl6 = apply_merge(clusters_for(d6["rows"], CLUSTER_DISTANCE), d6["rows"], d6["merge"])
    diff_full = float(np.abs(center_by_cluster_gamma(G, cl_full, GAMMA_FNS["const"]) - center_by_cluster(G, cl_full, 0.5)).max())
    diff_m6 = float(np.abs(center_by_cluster_gamma(d6["S"], cl6, GAMMA_FNS["const"]) - center_by_cluster(d6["S"], cl6, 0.5)).max())
    ok2 = diff_full == 0.0 and diff_m6 == 0.0
    log(f"  점검 2: center_by_cluster_gamma(상수 0.5) − 노트북 center_by_cluster(0.5) 최대 절대 차이: "
        f"전체 2,699행 {diff_full:.3g}, m6 seed 0 ({len(d6['rows'])}행) {diff_m6:.3g} (기대 0) -> {'통과' if ok2 else '실패'}")
    if not (ok1 and ok2):
        log(f"{FAIL}: 재현 점검")
        sys.exit(2)

    # ------------------------------------------------------------ 본 실행
    log(f"\n== 2. 시나리오 × 군 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18·merge_m18_f0.3은 R = 1) {el()}")
    recs, BOOT, STORE = [], {}, {}
    for name in ORDER:
        group, _, r1 = SCEN[name]
        R = 1 if r1 else args.R
        for seed in range(R):
            d = make(name, seed)
            rows, S, yy = d["rows"], d["S"], d["yy"]
            cl = apply_merge(clusters_for(rows, CLUSTER_DISTANCE), rows, d["merge"])
            preds = {"BASE": base_lp(S, cl).argmax(1)}
            for a, fn in ARMS.items():
                preds[a] = arm_lp(S, cl, fn).argmax(1)
            rec = dict(scen=name, group=group, seed=seed, n=len(rows), **size_stats(cl, PROMPT[rows]))
            rec["ba_BASE"] = bas(yy, preds["BASE"])
            okb = preds["BASE"] == yy
            for a in ARM_NAMES:
                rec[f"ba_{a}"] = bas(yy, preds[a])
                rec[f"d_{a}"] = rec[f"ba_{a}"] - rec["ba_BASE"]
                ch = preds[a] != preds["BASE"]
                oka = preds[a] == yy
                rec[f"chg_{a}"] = int(ch.sum())
                rec[f"fix_{a}"] = int((ch & oka & ~okb).sum())
                rec[f"brk_{a}"] = int((ch & okb & ~oka).sum())
            recs.append(rec)
            if group == "P":
                STORE[(name, seed)] = (yy, PROMPT[rows], preds)
            if r1:
                BOOT[name] = {a: boot(yy, PROMPT[rows], preds["BASE"], preds[a]) for a in ARM_NAMES}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 재현 점검 3
    log(f"\n== 3. 재현 점검 3: BASE vs H1 (sim.log 1-2절 BASE 열, out/v11_H1/sim_runs.csv의 ba_BASE) {el()}")
    lines = H1_LOG.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, s in enumerate(lines) if s.startswith("-- 1-2."))
    i1 = next(i for i, s in enumerate(lines) if s.startswith("-- 1-3."))
    ref = {}
    for s in lines[i0 + 1:i1]:
        t = s.split()
        if len(t) >= 3 and t[1] in ("[P]", "[H]", "[S]"):
            ref[t[0]] = t[2]
    log_ok, n_cmp = True, 0
    for name in ORDER:
        mine = f"{agg.get_group(name).ba_BASE.mean():.4f}"
        if SCEN[name][2] or args.R == 20:
            n_cmp += 1
            same = mine == ref.get(name)
            log_ok &= same
            log(f"  {name:15s} BASE 평균 BA {mine} | sim.log {ref.get(name)} | {'같음' if same else '다름'}")
        else:
            log(f"  {name:15s} BASE 평균 BA {mine} | sim.log {ref.get(name)} | R = {args.R}라 비교 안 함")
    h1 = pd.read_csv(H1_CSV)[["scen", "seed", "ba_BASE"]].rename(columns={"ba_BASE": "h1"})
    mg = df[["scen", "seed", "ba_BASE"]].merge(h1, on=["scen", "seed"], how="left")
    miss = int(mg.h1.isna().sum())
    csv_diff = float((mg.ba_BASE - mg.h1).abs().max())
    csv_ok = miss == 0 and csv_diff <= 1e-9
    log(f"  sim.log 비교 {n_cmp}개 시나리오: {'모두 같음' if log_ok else '어긋남'}")
    log(f"  CSV 비교 (scen, seed) {len(mg)}개: 최대 절대 차이 {csv_diff:.3g}, H1에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> "
        f"{'같음' if csv_ok else '어긋남 (멈추지 않음, 보고에 적음)'}")
    if not log_ok:
        log(f"{FAIL}: 재현 점검")
        sys.exit(2)

    # ------------------------------------------------------------ 5장 2. 묶음 크기 분포
    log("\n-- 4. 시나리오별 묶음 (반복 평균): 지문 수, 묶음 수, 크기 1 / 2~5 / 6~17 / 18 / 18 초과 묶음 수, 순도 | "
        "중심화 대상 지문 수 n_c 2~5 / 6~17 / 18")
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]}] n {g.n.mean():7.1f} | 묶음 {g.n_clusters.mean():6.1f} | "
            f"{g.n_sz1.mean():6.1f} / {g.n_sz2_5.mean():5.1f} / {g.n_sz6_17.mean():5.1f} / {g.n_sz18.mean():5.1f} / "
            f"{g.n_gt18.mean():4.1f} | 순도 {g.purity.mean():.3f} | 지문 {g.rows_nc2_5.mean():7.1f} / "
            f"{g.rows_nc6_17.mean():7.1f} / {g.rows_nc18.mean():7.1f}")

    # ------------------------------------------------------------ 5장 3. 평균 BA
    log("\n-- 5. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). G1·G2 판정군, R0·R25·R100 참고 줄")
    COLS = ["BASE", *ARM_NAMES]
    log(f"  {'시나리오':15s} {'':3s} " + " ".join(f"{c:>8s}" for c in COLS))
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{c}'].mean():8.4f}" for c in COLS))

    # ------------------------------------------------------------ 5장 4. Δ
    log("\n-- 6. 평균 Δ = BA(군) − BA(BASE), 같은 표본에서 짝지음. 칸: 평균 Δ [반복 최소, 최대] Δ>0 반복 비율")
    log("        m18·merge_m18_f0.3은 R = 1이라 칸: Δ (프롬프트 단위 paired bootstrap 1,000회 95% 구간, 판정에 안 씀)")
    log(f"  {'시나리오':15s} {'':3s} " + " | ".join(f"{a:^28s}" for a in ARM_NAMES))
    MEAN_D = {}
    for name in ORDER:
        g = agg.get_group(name)
        cells = []
        for a in ARM_NAMES:
            dv = g[f"d_{a}"]
            MEAN_D[(name, a)] = dv.mean()
            if name in BOOT:
                lo, hi = BOOT[name][a]
                cells.append(f"{dv.mean():+.4f} ({lo:+.4f}, {hi:+.4f})  ")
            else:
                cells.append(f"{dv.mean():+.4f} [{dv.min():+.3f},{dv.max():+.3f}] {np.mean(dv > 0):.2f}")
        log(f"  {name:15s} [{SCEN[name][0]}] " + " | ".join(f"{c:28s}" for c in cells))

    # ------------------------------------------------------------ 5장 5. 달라진 지문
    log("\n-- 7. 예측이 BASE와 달라진 지문 수 (반복 평균): 달라짐 (고침 = BASE 틀림 → 군 맞음 / 망침 = BASE 맞음 → 군 틀림)")
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} " + " | ".join(
            f"{a} {g[f'chg_{a}'].mean():6.1f} ({g[f'fix_{a}'].mean():5.1f}/{g[f'brk_{a}'].mean():5.1f})" for a in ARM_NAMES))

    # ------------------------------------------------------------ 5장 6. 판정 조건 (design 4장)
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    H4 = [s for s in ("m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25") if s in ORDER]
    log(f"\n== 8. 판정 조건 (design 4장, 실행 전 고정){'' if FULL else ' — 일부 시나리오 또는 R ≠ 20이라 참고용'} {el()}")
    log(f"  P 6개 {P6}, P 7개 {P7}, H 4개 {H4}")

    # bootstrap (5): 프롬프트 가중치 w_p (프롬프트 150개 복원 추출 1,000회, seed 0)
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

    # 가중 BA = 이어 붙인 BA 확인 (무작위 3회)
    chk_rng = np.random.default_rng(123)
    keys = list(STORE)
    if keys:
        for _ in range(3):
            key = keys[chk_rng.integers(len(keys))]
            arm = ["BASE", *ARM_NAMES][chk_rng.integers(len(ARM_NAMES) + 1)]
            b = int(chk_rng.integers(NB))
            yy, pr, preds = STORE[key]
            hit, sup = tabs(yy, pr, preds[arm])
            w_ba = float(wba(hit, sup, W[b:b + 1])[0])
            rws = {p: np.where(pr == p)[0] for p in PROMPTS}
            idx = np.concatenate([rws[PROMPTS[c]] for c in CHOICE[b]])
            c_ba = bas(yy[idx], preds[arm][idx])
            assert abs(w_ba - c_ba) < 1e-12, (key, arm, b, w_ba, c_ba)
            log(f"  가중 BA 확인: {key[0]} seed {key[1]} {arm} 반복 {b}: 가중 {w_ba:.10f} = 이어 붙임 {c_ba:.10f}")

    BOOT_DBAR = {}
    for a in JUDGE:
        per_scen = []
        for s in P6:
            seeds = sorted(k[1] for k in STORE if k[0] == s)
            ds = []
            for sd in seeds:
                yy, pr, preds = STORE[(s, sd)]
                ds.append(wba(*tabs(yy, pr, preds[a]), W) - wba(*tabs(yy, pr, preds["BASE"]), W))
            per_scen.append(np.mean(ds, axis=0))
        BOOT_DBAR[a] = np.mean(per_scen, axis=0) if per_scen else np.full(NB, np.nan)

    res = {}
    for a in JUDGE:
        dbar = float(np.mean([MEAN_D[(s, a)] for s in P6])) if P6 else np.nan
        p7 = {s: MEAN_D[(s, a)] for s in P7}
        if "mvar" in ORDER:
            dv = agg.get_group("mvar")[f"d_{a}"]
            mv_ratio, mv_cnt, mv_n = float(np.mean(dv > 0)), int((dv > 0).sum()), len(dv)
        else:
            mv_ratio, mv_cnt, mv_n = np.nan, 0, 0
        hmin = min(MEAN_D[(s, a)] for s in H4) if H4 else np.nan
        hmin_s = min(H4, key=lambda s: MEAN_D[(s, a)]) if H4 else "-"
        q = float(np.percentile(BOOT_DBAR[a], 1.25))
        c = [dbar >= 0.0020, bool(p7) and min(p7.values()) >= -0.0030, mv_ratio >= 0.80, hmin >= -0.0050, q > 0]
        res[a] = dict(dbar=dbar, c=c)
        tf = lambda v: "참" if v else "거짓"  # noqa: E731
        log(f"\n  [{a}]")
        log(f"   (1) P 평균 Δ̄ (P 6개 시나리오 평균 Δ의 같은 가중 평균) {dbar:+.4f} ≥ +0.0020 -> {tf(c[0])}")
        log(f"   (2) P 7개 평균 Δ 모두 ≥ −0.0030: " + ", ".join(f"{s} {v:+.4f}" for s, v in p7.items())
            + f" (최소 {min(p7.values()) if p7 else np.nan:+.4f}) -> {tf(c[1])}")
        log(f"   (3) mvar Δ > 0 반복 비율 {mv_ratio:.2f} ({mv_cnt}/{mv_n}) ≥ 0.80 -> {tf(c[2])}")
        log(f"   (4) H 4개 평균 Δ 최솟값 {hmin:+.4f} ({hmin_s}) ≥ −0.0050: "
            + ", ".join(f"{s} {MEAN_D[(s, a)]:+.4f}" for s in H4) + f" -> {tf(c[3])}")
        log(f"   (5) Δ̄의 프롬프트 단위 paired bootstrap (1,000회, seed 0, 가중치 w_p) 1.25 백분위수 {q:+.4f} > 0 -> {tf(c[4])}"
            f"  (참고: 평균 {np.mean(BOOT_DBAR[a]):+.4f}, 2.5 / 97.5 백분위수 {np.percentile(BOOT_DBAR[a], 2.5):+.4f} / "
            f"{np.percentile(BOOT_DBAR[a], 97.5):+.4f})")
        log(f"   (1)~(4) {'모두 참' if all(c[:4]) else '거짓 있음'}, (1)~(5) {'모두 참' if all(c) else '거짓 있음'}")

    adopt = [a for a in JUDGE if all(res[a]["c"])]
    hold = [a for a in JUDGE if all(res[a]["c"][:4])]
    if len(adopt) == 2:
        d1, d2 = res["G1"]["dbar"], res["G2"]["dbar"]
        pick = "G1" if abs(d1 - d2) < 0.0005 else max(adopt, key=lambda a: res[a]["dbar"])
        concl = f"채택 {pick} (G1·G2 모두 (1)~(5) 참, Δ̄ G1 {d1:+.4f} / G2 {d2:+.4f}, 차이 0.0005 미만이면 G1)"
    elif adopt:
        concl = f"채택 {adopt[0]} ((1)~(5) 모두 참)"
    elif hold:
        concl = f"보류 ({', '.join(hold)}가 (1)~(4)는 참이지만 (5) 거짓)"
    else:
        concl = "기각 (G1·G2 모두 (1)~(4) 가운데 거짓이 있음)"
    log(f"\n  결론 후보 (design 4장 규칙, 판정은 S2): {concl}{'' if FULL else ' — 참고용 실행'}")
    if not csv_ok:
        log(f"  주의: 재현 점검 3의 CSV 비교가 어긋남 (최대 절대 차이 {csv_diff:.3g}, 없는 표본 {miss}개)")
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
