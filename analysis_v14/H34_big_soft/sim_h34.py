"""실험 14-H34 test 경로 시뮬레이션 (design.md 5.1 G2 test 경로, 5.2 옛 표본, 재현 점검 R2·R3·R7·R8, 끝에 7장 C2·C3·C4와 종합). CPU만.

analysis_v14/H29_small_push/sim_h29.py를 복사해(import하지 않음) 바꿨습니다:
  - 군 = 설계 4장: BASE, SEL, HARD, SOFT_ALL, V1, SEL_nc, SEL_d1, SEL_d2, SEL_or, BASE_or, H29, H29+SEL (h34lib.arm_preds, h34_p0.py와 같은 함수).
    경로: 점수 → (H29 보정, H29·H29+SEL만) → G2 → 지문 200개 이상이면 Sinkhorn → (n_c ≥ k_big 묶음 안 할당, 할당 군만) → argmax.
    후보는 h34_p0.py가 쓴 out/v14/H34/sel_d{0,1,2}.json, H29 (k, a)는 out/v14/H29/sel_d0.json.
  - 난수 = 3.4 평가 표본 default_rng([crc32("h29_" + 이름), seed]) (H29와 같음), seed 0~39 (m18·merge_m18_f0.3은 R 1).
  - 시나리오 = sim_h29의 19개 + merge_m6_f0.1·merge_m12_f0.1·merge_m12_f0.3. 그룹 P(7)·H(6)·W(7)·S(5) (design 5.1 표).
  - 5.1 그룹 값: P6 Δ̄와 bootstrap P(Δ̄ > 0)·2.5/97.5, P7·H·W0.3·W0.1·판정 전체 17 최솟값, 켜진 지문 비율, 켜진 묶음 중 섞인 묶음 비율,
    짝 차이, 쌍별 상위 10(m12·mvar·merge_m9_f0.3·merge_m12_f0.3), 라벨별 recall Δ.
  - R7: 모든 평가 표본에서 SEL이 바꾼 지문은 n_c ≥ k_big_fold(i). R8: H29와 같은 19시나리오 BASE·H29 = out/v14/H29/sim_runs.csv ba_BASE·ba_SEL.
  - --oldseed: 옛 난수 default_rng([crc32(이름), seed]), seed 0~19, 원래 17시나리오 → R3(BASE 302개 = out/v12/H12/sim_runs.csv)와 5.2.
  - --selftest: 모든 후보 ZERO → 할당 군 = 짝 (R2).
G는 h24lib.load_all()의 v11 G입니다. P0는 h34_p0.py가 쓴 out/v14/H34/h34_p0.json에서 읽습니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H34_big_soft/sim_h34.py [--oldseed] [--selftest] [--R n] [--scen a,b] [--csv 경로]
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
from h34lib import (ARMS_ALL, CLUSTER_DISTANCE, EVAL_R, H29_OUT, K, LABELS, OUT, REF_OF, ROOT, _lsm, arm_preds, bas,  # noqa: E402
                    cname, eval_rng, fast_clusters, load_all, load_h29_sel, load_picks)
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
P0_JSON = SUB / "h34_p0.json"

REF_CSV = ROOT / "out/v12/H12/sim_runs.csv"   # R3 기준
H29_CSV = H29_OUT / "sim_runs.csv"            # R8 기준
FAIL = "### H34 시뮬레이션 실패"
DONE = "### H34 시뮬레이션 끝"
COMP = [a for a in ARMS_ALL if a != "BASE"]
# 짝 (design 5.1): (군, 기준)
PAIRS = [(a, "BASE") for a in ("SEL", "HARD", "SOFT_ALL", "V1", "SEL_nc", "SEL_d1", "SEL_d2", "H29", "H29+SEL", "BASE_or", "SEL_or")] \
    + [("SEL_or", "BASE_or"), ("H29+SEL", "H29"), ("SEL", "HARD"), ("SEL", "SOFT_ALL")]
ON_ARMS = ("SEL", "HARD", "SOFT_ALL", "SEL_nc", "SEL_or", "H29+SEL")
MIX_ARMS = ("SEL", "HARD", "SOFT_ALL")
PAIR_SCEN = ("m12", "mvar", "merge_m9_f0.3", "merge_m12_f0.3")


def pk(a, b):
    return a if b == "BASE" else f"{a}__{b}"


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

    # ------------------------------------------------------------ 1. 게이트 재현 (sim_h29.py 1장과 같음)
    log(f"\n== 1. 게이트 재현 점검 (sim_h29.py 1장과 같음) {el()}")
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
    H29KA = load_h29_sel()
    if not SELF:
        log(f"  후보: {OUT / 'sel_d0.json'} (수정 시각 "
            f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((OUT / 'sel_d0.json').stat().st_mtime))}), sel_d1.json, sel_d2.json")
    for a, v in PICKS.items():
        log(f"    {a:8s}: fold별 " + " / ".join(cname(c) for c in v))
    log(f"    H29 (k, a): fold별 " + " / ".join(f"k{int(k)} a{a:g}" for k, a in H29KA))
    log(f"  OOF 게이트 뒤 argmax BA BASE {bas(y, G.argmax(1)):.4f}")

    # ------------------------------------------------------------ 시나리오 (sim_h29.py와 같은 코드 + 새 W 3개)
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
    scen("merge_m18_f0.3", "H·W", R1=True)(lambda rng: with_merge(plain(ALL.copy()), rng, 0.3))
    scen("merge_m9_f0.1", "H·W")(lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.1))
    scen("dup_f0.25", "H")(lambda rng: with_dup(plain(ALL.copy()), rng, 0.25))
    if not OLD:   # H29 5.1의 그룹 H 2개 + design 5.1 새 W 3개
        scen("merge_m6_f0.3", "H·W")(lambda rng: with_merge(plain(sub_m(rng, 6)), rng, 0.3))
        scen("merge_m3_f0.3", "H")(lambda rng: with_merge(plain(sub_m(rng, 3)), rng, 0.3))
        scen("merge_m6_f0.1", "W")(lambda rng: with_merge(plain(sub_m(rng, 6)), rng, 0.1))
        scen("merge_m12_f0.1", "W")(lambda rng: with_merge(plain(sub_m(rng, 12)), rng, 0.1))
        scen("merge_m12_f0.3", "W")(lambda rng: with_merge(plain(sub_m(rng, 12)), rng, 0.3))
    scen("merge_m9_f0.3", "W")(lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.3))
    scen("m1", "S")(lambda rng: plain(sub_m(rng, 1)))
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

    H29_SCEN = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25",
                "merge_m6_f0.3", "merge_m3_f0.3", "m1", "merge_m9_f0.3", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid"]
    if OLD:
        ORDER = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25",
                 "m1", "merge_m9_f0.3", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid"]
    else:
        ORDER = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25",
                 "merge_m6_f0.3", "merge_m3_f0.3", "merge_m6_f0.1", "merge_m12_f0.1", "merge_m9_f0.3", "merge_m12_f0.3",
                 "m1", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid"]
    assert set(ORDER) == set(SCEN), (set(ORDER) ^ set(SCEN))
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
        """sim_h29.py와 같은 프롬프트 단위 paired bootstrap: BA(pb) − BA(pa)의 95% 구간."""
        rng = np.random.default_rng(seed)
        ups = np.unique(pr)
        rws = {u: np.where(pr == u)[0] for u in ups}
        dd = []
        for _ in range(n):
            idx = np.concatenate([rws[u] for u in rng.choice(ups, len(ups))])
            dd.append(bas(yy[idx], pb[idx]) - bas(yy[idx], pa[idx]))
        return np.percentile(dd, 2.5), np.percentile(dd, 97.5)

    def mixed(cl, on, pr_true):
        """켜진 묶음(켜진 지문이 하나라도 있는 묶음) 수와 그중 참 프롬프트가 둘 이상 섞인 묶음 수."""
        cs = np.unique(cl[on])
        nm = sum(len(np.unique(pr_true[cl == c])) >= 2 for c in cs)
        return len(cs), int(nm)

    # ------------------------------------------------------------ 2. 본 실행
    log(f"\n== 2. 시나리오 × 군 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18·merge_m18_f0.3은 R = 1) {el()}")
    recs, BOOT, STORE = [], {}, {}
    bad7 = 0
    STORE_SCEN = {"m18", "m12", "m9", "m6", "m3", "mvar"}
    PAIR_CNT = {s: {} for s in PAIR_SCEN}
    RECALL = {s: [] for s in PAIR_SCEN}
    for name in ORDER:
        group, _, r1 = SCEN[name]
        R = 1 if r1 else args.R
        for seed in range(R):
            d = make(name, seed)
            rows, src, yy = d["rows"], d["src"], d["yy"]
            cl = apply_merge(clusters_for(rows, CLUSTER_DISTANCE), rows, d["merge"])
            # 행 단위: 지문 i의 할당 매개변수는 fold(src_i), 점수는 src 지문, 묶음은 rows의 text (dup은 빌려 온 지문의 fold)
            preds, info = arm_preds(ARMS_ALL, G[src], fold[src], cl, PROMPT[rows], PICKS, H29KA, selftest=SELF)
            rec = dict(scen=name, group=group, seed=seed, n=len(rows))
            for a in ARMS_ALL:
                rec[f"ba_{a}"] = bas(yy, preds[a])
            for a, b in PAIRS:
                k = pk(a, b)
                rec[f"d_{k}"] = rec[f"ba_{a}"] - rec[f"ba_{b}"]
                ch = preds[a] != preds[b]
                oka, okb = preds[a] == yy, preds[b] == yy
                rec[f"chg_{k}"] = int(ch.sum())
                rec[f"fix_{k}"] = int((ch & oka & ~okb).sum())
                rec[f"brk_{k}"] = int((ch & okb & ~oka).sum())
            for a in ON_ARMS:
                rec[f"on_{a}"] = float(info[a]["on"].mean())
            for a in MIX_ARMS:
                non, nmix = mixed(cl, info[a]["on"], PROMPT[rows])
                rec[f"onc_{a}"], rec[f"mixc_{a}"] = non, nmix
            bad7 += int(((preds["SEL"] != preds["BASE"]) & ~info["SEL"]["on"]).sum())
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
                BOOT[name] = {pk(a, b): boot(yy, PROMPT[rows], preds[b], preds[a]) for a, b in PAIRS}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)

    # ------------------------------------------------------------ 3. R3 / R8 / R7 / R2
    log(f"\n== 3. 재현 점검 {el()}")
    ref = pd.read_csv(REF_CSV)[["scen", "seed", "n", "ba_BASE"]].rename(columns={"ba_BASE": "ref_BASE", "n": "ref_n"})
    R = {}
    if OLD:
        mg = df[["scen", "seed", "n", "ba_BASE"]].merge(ref, on=["scen", "seed"], how="left")
        miss = int(mg.ref_BASE.isna().sum())
        d4 = float((mg.ba_BASE - mg.ref_BASE).abs().max())
        nn = int((mg.n != mg.ref_n).sum())
        ok3 = miss == 0 and nn == 0 and d4 <= 1e-9 and (not FULL or len(mg) == 302)
        R["R3"] = ok3
        log(f"  R3 BASE (scen, seed)별 BA vs {REF_CSV.relative_to(ROOT)} ba_BASE: {len(mg)}개{' (기대 302)' if FULL else ' (일부 실행)'} | "
            f"최대 절대 차이 {d4:.3g}, 지문 수 다른 표본 {nn}개, 기준 csv에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if ok3 else '틀림'}")
        if not ok3:
            log(f"{FAIL}: 재현 점검 R3 어긋남")
            sys.exit(2)
    else:
        h29 = pd.read_csv(H29_CSV)[["scen", "seed", "n", "ba_BASE", "ba_SEL"]].rename(
            columns={"ba_BASE": "h_BASE", "ba_SEL": "h_SEL", "n": "h_n"})
        sub = df[df.scen.isin(H29_SCEN)][["scen", "seed", "n", "ba_BASE", "ba_H29"]]
        mg = sub.merge(h29, on=["scen", "seed"], how="left")
        miss = int(mg.h_BASE.isna().sum())
        dB = float((mg.ba_BASE - mg.h_BASE).abs().max())
        dH = float((mg.ba_H29 - mg.h_SEL).abs().max())
        nn = int((mg.n != mg.h_n).sum())
        ok8 = miss == 0 and nn == 0 and dB <= 1e-9 and dH <= 1e-9 and (not FULL or len(mg) == 682)
        R["R8"] = ok8
        log(f"  R8 H29와 같은 19시나리오 BASE·H29 (scen, seed)별 BA vs {H29_CSV.relative_to(ROOT)} ba_BASE·ba_SEL: {len(mg)}개"
            f"{' (기대 682)' if FULL else ' (일부 실행)'} | 최대 절대 차이 BASE {dB:.3g}, H29 {dH:.3g}, 지문 수 다른 표본 {nn}개, "
            f"기준 csv에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if ok8 else '틀림'}")
        if not ok8:
            log(f"{FAIL}: 재현 점검 R8 어긋남")
            sys.exit(2)
        if "m18" in ORDER:
            v = float(df[df.scen == "m18"].ba_BASE.iloc[0])
            rv = float(ref[(ref.scen == "m18") & (ref.seed == 0)].ref_BASE.iloc[0])
            log(f"  (참고) m18 BASE BA {v:.10f} vs out/v12/H12 기준 {rv:.10f}, 차이 {abs(v - rv):.3g}")
    R["R7"] = bad7 == 0
    log(f"  R7 크기 제한: 모든 평가 표본({len(df)}개)에서 SEL이 바꾼 지문 중 n_c < k_big_fold(i)인 지문 {bad7}개 (기준 0) -> {'맞음' if bad7 == 0 else '틀림'}")
    if bad7:
        log(f"{FAIL}: 재현 점검 R7 어긋남")
        sys.exit(2)
    if SELF:
        dcols = [f"d_{pk(a, b)}" for a, b in REF_OF.items()] + [f"chg_{pk(a, b)}" for a, b in REF_OF.items()]
        nz = int((df[dcols] != 0).to_numpy().sum()) + int(df.self_nz.sum())
        ok = nz == 0
        R["R2"] = ok
        log(f"  R2 SELFTEST (모든 후보 ZERO): 짝 {list(REF_OF.items())}의 Δ·바뀐 지문 0 아닌 값 {nz}개 (기준 0) -> {'통과' if ok else '어긋남'}")
        if not ok:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # P0 표와 같은지 (같은 표본·같은 함수, 참고 점검)
    if not OLD and P0_JSON.exists():
        e0 = json.loads(P0_JSON.read_text(encoding="utf-8"))
        dd = []
        for key, v in e0["S0"].items():
            s, a = key.split("|")
            if s in ORDER:
                dd.append(abs(agg.get_group(s)[f"d_{a}"].mean() - v["d"]))
        if dd:
            mx = max(dd)
            log(f"  (점검) h34_p0.json P0 시나리오 평균 Δ(SEL·HARD − BASE)와 이 실행 값의 최대 절대 차이 {mx:.3g} ({len(dd)}칸, 기준 ≤ 1e-12) -> "
                f"{'같음' if mx <= 1e-12 else '다름'}")
            if mx > 1e-12:
                log(f"{FAIL}: P0 표와 sim 값이 다름")
                sys.exit(2)

    # ------------------------------------------------------------ 4. 평균 BA
    log("\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = v11 (게이트 → G2 → Sinkhorn), 군은 설계 4장")
    log(f"  {'시나리오':15s} {'':5s} " + " ".join(f"{c:>8s}" for c in ARMS_ALL))
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]:3s}] " + " ".join(f"{g[f'ba_{c}'].mean():8.4f}" for c in ARMS_ALL))

    # ------------------------------------------------------------ 4-1. 켜진 지문 비율, 섞인 묶음 비율
    log("\n-- 4-1. 켜진 지문 비율 (n_c ≥ k_big_fold(i)인 지문 / 전체, 반복 평균) | 켜진 묶음 중 참 프롬프트가 둘 이상 섞인 묶음 비율 "
        "(반복 합 섞인 묶음 / 반복 합 켜진 묶음; 켜진 묶음 반복 평균)")
    ONR = {}
    for name in ORDER:
        g = agg.get_group(name)
        cells = [f"{a} {g[f'on_{a}'].mean():.4f}" for a in ON_ARMS]
        mc = []
        for a in MIX_ARMS:
            on, mx_ = g[f"onc_{a}"].sum(), g[f"mixc_{a}"].sum()
            ONR[(name, a)] = dict(on=float(g[f"on_{a}"].mean()), mix=float(mx_ / on) if on else float("nan"), onc=float(g[f"onc_{a}"].mean()))
            mc.append(f"{a} {(mx_ / on if on else float('nan')):.3f} ({g[f'onc_{a}'].mean():.1f})")
        for a in ON_ARMS:
            if a not in MIX_ARMS:
                ONR[(name, a)] = dict(on=float(g[f"on_{a}"].mean()))
        log(f"  {name:15s} [{SCEN[name][0]:3s}] 켜짐: " + ", ".join(cells) + " | 섞임: " + ", ".join(mc))

    # ------------------------------------------------------------ 5. Δ
    log("\n-- 5. 평균 Δ = BA(군) − BA(짝), 같은 시나리오·seed에서 짝지음. 칸: 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 "
        "| 달라진 지문 (고침/망침) 반복 평균")
    log("        m18·merge_m18_f0.3은 R = 1이라 칸: Δ (프롬프트 단위 paired bootstrap 1,000회 95% 구간, 참고)")
    MEAN_D = {}
    for a, b in PAIRS:
        k = pk(a, b)
        log(f"  [{a} − {b}]")
        for name in ORDER:
            g = agg.get_group(name)
            dv = g[f"d_{k}"]
            MEAN_D[(name, k)] = float(dv.mean())
            if name in BOOT:
                lo, hi = BOOT[name][k]
                c = f"{dv.mean():+.4f} ({dv.mean():+.6f}) ({lo:+.4f}, {hi:+.4f})"
            else:
                c = f"{dv.mean():+.4f} ({dv.mean():+.6f}) [{dv.min():+.4f}, {dv.max():+.4f}] {np.mean(dv > 0):.2f}"
            c += f" | {g[f'chg_{k}'].mean():6.1f} ({g[f'fix_{k}'].mean():5.1f}/{g[f'brk_{k}'].mean():5.1f})"
            log(f"    {name:15s} [{SCEN[name][0]:3s}] {c}")

    # 쌍별 상위 10, 라벨별 recall Δ
    for s in PAIR_SCEN:
        if s not in ORDER:
            continue
        cnt = sorted(PAIR_CNT[s].items(), key=lambda kv: -kv[1])[:10]
        log(f"\n-- 5-2. [{s}] SEL이 바꾼 지문 쌍별 (정답, BASE 예측 → SEL 예측) 상위 10개 (반복 {args.R}개 합, 바뀐 지문 합 "
            f"{sum(PAIR_CNT[s].values())}): "
            + "; ".join(f"({LABELS[t]}, {LABELS[o]} → {LABELS[n]}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt))
        rd = np.nanmean(np.stack(RECALL[s]), axis=0)
        log(f"   [{s}] 라벨별 recall Δ(SEL − BASE), 반복 평균: " + ", ".join(f"{LABELS[k]} {rd[k]:+.4f}" for k in range(K)))

    # ------------------------------------------------------------ 6. 그룹 요약
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    HG = [s for s in ("m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25", "merge_m6_f0.3", "merge_m3_f0.3") if s in ORDER]
    W03 = [s for s in ("merge_m6_f0.3", "merge_m9_f0.3", "merge_m12_f0.3", "merge_m18_f0.3") if s in ORDER]
    W01 = [s for s in ("merge_m6_f0.1", "merge_m9_f0.1", "merge_m12_f0.1") if s in ORDER]
    WG = [s for s in ORDER if s in W03 or s in W01]
    J17 = [s for s in ORDER if s in P7 or s in HG or s in WG]
    SG = [s for s in ("m1", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid") if s in ORDER]
    log(f"\n== 6. 그룹 요약{'' if FULL else ' — 일부 시나리오 또는 R이 기본값이 아니라 참고용'} {el()}")
    log(f"  P6 {P6}, P7 {P7}, H {HG}, W0.3 {W03}, W0.1 {W01}, 판정 전체 {len(J17)}개 {J17}, S {SG}")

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
            arm = ARMS_ALL[chk_rng.integers(len(ARMS_ALL))]
            b = int(chk_rng.integers(NB))
            yy, pr, preds = STORE[key]
            w_ba = float(wba(*tabs(yy, pr, preds[arm]), W[b:b + 1])[0])
            rws = {p: np.where(pr == p)[0] for p in PROMPTS}
            idx = np.concatenate([rws[PROMPTS[c]] for c in CHOICE[b]])
            c_ba = bas(yy[idx], preds[arm][idx])
            assert abs(w_ba - c_ba) < 1e-12, (key, arm, b, w_ba, c_ba)
            log(f"  가중 BA 확인: {key[0]} seed {key[1]} {arm} 반복 {b}: 가중 {w_ba:.10f} = 이어 붙임 {c_ba:.10f}")

    TCACHE = {}

    def tab_of(s, sd, a):
        key = (s, sd, a)
        if key not in TCACHE:
            yy, pr, preds = STORE[(s, sd)]
            TCACHE[key] = wba(*tabs(yy, pr, preds[a]), W)
        return TCACHE[key]

    def boot_group(scens, a, b0):
        per = []
        for s in scens:
            seeds = sorted(k[1] for k in STORE if k[0] == s)
            per.append(np.mean([tab_of(s, sd, a) - tab_of(s, sd, b0) for sd in seeds], axis=0))
        return np.mean(per, axis=0) if per else np.full(NB, np.nan)

    def gmin(scens, kk):
        if not scens:
            return np.nan, ""
        s = min(scens, key=lambda x: MEAN_D[(x, kk)])
        return MEAN_D[(s, kk)], s

    RES = {}
    for a, b0 in PAIRS:
        kk = pk(a, b0)
        bd = boot_group(P6, a, b0)
        dbar = float(np.mean([MEAN_D[(s, kk)] for s in P6])) if P6 else np.nan
        r = dict(dbar=dbar, P=float(np.mean(bd > 0)), lo=float(np.percentile(bd, 2.5)), hi=float(np.percentile(bd, 97.5)),
                 sc={s: MEAN_D[(s, kk)] for s in ORDER})
        for nm, sc in (("p7", P7), ("h", HG), ("w03", W03), ("w01", W01), ("j17", J17), ("s", SG)):
            r[f"{nm}min"], r[f"{nm}arg"] = gmin(sc, kk)
        RES[kk] = r
        log(f"  [{a} − {b0}] P6 Δ̄ {dbar:+.4f} ({dbar:+.6f}), bootstrap P(Δ̄ > 0) {r['P']:.3f}, 2.5 / 97.5 {r['lo']:+.4f} / {r['hi']:+.4f}"
            f" | P7 최솟값 {r['p7min']:+.4f} ({r['p7arg']}) | H 최솟값 {r['hmin']:+.4f} ({r['harg']}) | W0.3 최솟값 {r['w03min']:+.4f} ({r['w03arg']})"
            f" | W0.1 최솟값 {r['w01min']:+.4f} ({r['w01arg']}) | 판정 전체 {len(J17)}개 최솟값 {r['j17min']:+.4f} ({r['j17min']:+.6f}, {r['j17arg']})")
        log(f"      P7: " + ", ".join(f"{s} {MEAN_D[(s, kk)]:+.4f}" for s in P7) + " | H: " + ", ".join(f"{s} {MEAN_D[(s, kk)]:+.4f}" for s in HG)
            + " | W: " + ", ".join(f"{s} {MEAN_D[(s, kk)]:+.4f}" for s in WG) + " | S(참고): " + ", ".join(f"{s} {MEAN_D[(s, kk)]:+.4f}" for s in SG))
    res_js = dict(RES={k: r for k, r in RES.items()}, ON={f"{s}|{a}": v for (s, a), v in ONR.items()}, R=R)
    (Path(args.csv).parent / f"sim_res{TAG}.json").write_text(json.dumps(res_js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # ------------------------------------------------------------ 5.2 옛 표본 비교
    if OLD:
        log(f"\n== 5.2 옛 표본 비교 (참고, 판정 안 함): 옛 난수(crc32(이름), seed 0~19)의 평균 Δ(군 − BASE) {el()}")
        newp = OUT / "sim_runs.csv"
        newdf = pd.read_csv(newp) if (newp.exists() and not SELF) else None
        if newdf is not None:
            log(f"  새 표본 값: {newp} (수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(newp.stat().st_mtime))})")
        for s in ("m12", "mvar", "merge_m9_f0.3"):
            if s not in ORDER:
                continue
            cells = []
            for a in ("SEL", "HARD", "SOFT_ALL", "H29+SEL"):
                c = f"{a} 옛 {MEAN_D[(s, a)]:+.4f}"
                if newdf is not None:
                    c += f" / 새 {newdf[newdf.scen == s][f'd_{a}'].mean():+.4f}"
                cells.append(c)
            log(f"  {s:14s} " + " | ".join(cells))
        log(f"\n{DONE} {el()}")
        return

    # ------------------------------------------------------------ 판정 입력 (design 7장)
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){'' if FULL and not SELF else ' — 참고용 실행'} {el()}")

    def crit(kk, label):
        r = RES[kk]
        c2 = r["dbar"] > 0 and r["P"] >= 0.90
        c3 = r["p7min"] >= -0.0030
        c4 = r["j17min"] > -0.00005
        log(f"  [{label}] C2 (주) G2 test 경로 P6 Δ̄ {r['dbar']:+.4f} ({r['dbar']:+.6f}) (기준 > 0) -> {tf(r['dbar'] > 0)} | "
            f"P(Δ̄ > 0) {r['P']:.3f} (기준 ≥ 0.90) -> {tf(r['P'] >= 0.90)} | 2.5 / 97.5 {r['lo']:+.4f} / {r['hi']:+.4f} | C2 -> {tf(c2)}")
        log(f"  [{label}] C3 P7 시나리오 평균 Δ 최솟값 {r['p7min']:+.4f} ({r['p7min']:+.6f}, {r['p7arg']}) (기준 ≥ −0.0030) -> {tf(c3)}")
        log(f"  [{label}] C4 판정 전체 {len(J17)}개 시나리오 평균 Δ 최솟값 {r['j17min']:+.4f} ({r['j17min']:+.6f}, {r['j17arg']}) "
            f"(기준 ≥ 0, 원값 > −0.00005) -> {tf(c4)}")
        log(f"  [{label}] W0.3 최솟값 {r['w03min']:+.4f} ({r['w03min']:+.6f}, {r['w03arg']}), W0.1 최솟값 {r['w01min']:+.4f} ({r['w01arg']}), "
            f"H 최솟값 {r['hmin']:+.4f} ({r['harg']})")
        return c2, c3, c4

    c2, c3, c4 = crit("SEL", "SEL − BASE")
    r = RES["SEL"]
    e = json.loads(P0_JSON.read_text(encoding="utf-8"))
    p0 = bool(e["P0"]["passed"])
    log(f"  P0 ({P0_JSON}): {'통과' if p0 else '거짓'}")
    rej = [("P0 거짓", not p0), ("C2 Δ̄ ≤ 0", r["dbar"] <= 0), ("P(Δ̄ > 0) < 0.70", r["P"] < 0.70), ("W0.3 최솟값 < −0.003", r["w03min"] < -0.003)]
    adopt = p0 and c2 and c3 and c4
    concl = "채택(LB 후보)" if adopt else "기각" if any(v for _, v in rej) else "보류"
    log(f"  기각 규칙: " + ", ".join(f"{n} -> {tf(v)}" for n, v in rej))
    log(f"  켜진 지문 비율(SEL, 반복 평균): " + ", ".join(f"{s} {ONR[(s, 'SEL')]['on']:.4f}" for s in ORDER))

    log("\n  H29와 합친 판 (design 7장, 판정과 별도):")
    hc = crit("H29+SEL", "H29+SEL − BASE")
    hh = crit("H29+SEL__H29", "H29+SEL − H29")
    hh_all = all(hh)
    comp = ("H29+H34" if hh_all else "v11+H34 단독") if adopt else "(SEL 채택 아님)"
    log(f"  H29+SEL − H29 C2·C3·C4 {tf(hh[0])}·{tf(hh[1])}·{tf(hh[2])} -> LB 후보 구성 규칙: {comp}")

    log("\n  함께 보고 (판정 안 함): 군 − 짝의 Δ̄ · P(Δ̄ > 0) · P7 최솟값 · H 최솟값 · W0.3 최솟값 · W0.1 최솟값 · 판정 전체 17 최솟값")
    for a, b0 in PAIRS:
        kk = pk(a, b0)
        ra = RES[kk]
        log(f"    {a + ' − ' + b0:22s} Δ̄ {ra['dbar']:+.4f} P {ra['P']:.3f} [{ra['lo']:+.4f}, {ra['hi']:+.4f}] | P7 {ra['p7min']:+.4f} | H {ra['hmin']:+.4f} | "
            f"W0.3 {ra['w03min']:+.4f} | W0.1 {ra['w01min']:+.4f} | 17 {ra['j17min']:+.4f} ({ra['j17arg']})")
    dr = {d: (RES[a]["dbar"], RES[a]["w03min"]) for d, a in ((0, "SEL"), (1, "SEL_d1"), (2, "SEL_d2"))}
    log("  SEL draw 0·1·2 잡음: Δ̄ " + " / ".join(f"{dr[d][0]:+.4f}" for d in dr) + " | W0.3 최솟값 " + " / ".join(f"{dr[d][1]:+.4f}" for d in dr)
        + f" | 범위 Δ̄ {max(v[0] for v in dr.values()) - min(v[0] for v in dr.values()):.4f}, W0.3 최솟값 "
        f"{max(v[1] for v in dr.values()) - min(v[1] for v in dr.values()):.4f}")
    log(f"  재현 점검: " + ", ".join(f"{k} {tf(v)}" for k, v in R.items()))
    log(f"  종합 (design 7장 결론 규칙): P0 {'통과' if p0 else '거짓'}, C2 {tf(c2)}, C3 {tf(c3)}, C4 {tf(c4)} -> 규칙상 {concl} (판정은 S2)")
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
