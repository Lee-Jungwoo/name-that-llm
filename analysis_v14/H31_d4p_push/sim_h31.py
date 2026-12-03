"""실험 14-H31 test 경로 시뮬레이션 (design.md 4.1 G2 test 경로, 4.4 옛 표본, 재현 점검 R3·R3b·R5, 끝에 5장 P0-1과 6장 C1·C2·C3·C7). CPU만.

analysis_v14/H29_small_push/sim_h29.py를 복사해(import하지 않음) 바꿨습니다:
  - 군 = 설계 3장 6개: BASE, D4P, H29, H31, H29_full, H31_full (h31lib.arm_preds).
    경로: 점수 → [D4P] → [H29 보정 Ĝ_i = X_i − a·S_i, n_i ≤ k일 때, (k, a)_{fold(src_i)}, S·n은 입력 X로] → G2 → 지문 200개 이상이면
    Sinkhorn → argmax. H31은 X = GC4(D4P 뒤 점수). (k, a)는 out/v14/H29/sel_d0.json SEL (다시 고르지 않음), _full은 (9, 3.0).
  - 시나리오 생성 코드는 sim_h29.py 그대로(같은 난수 → 같은 표본).
  - 새 난수 default_rng([crc32("h29_" + 이름), seed]), seed 0~39 (m18·merge_m18_f0.3은 R 1), 19시나리오 (= H29 평가 표본).
  - 그룹 값: 차이 줄 8개(design 4.1)마다 P 6개 Δ̄와 bootstrap P(Δ̄ > 0)·2.5/97.5, P 7개 최솟값, H 6개 최솟값, 13개 최솟값,
    작은 묶음 평균 Δ(m6·m3·m2). 상호작용 I. 쌍별 상위 10 (H29 → H31), 목표 4쌍 라벨 recall Δ(H31 − H29).
  - --oldseed: 옛 난수 default_rng([crc32(이름), seed]), seed 0~19, 17시나리오 → R3b(D4P − BASE = H24 run_h24.log 450행)와 4.4.
  - R3 (새 난수): BASE·H29의 (시나리오, seed)별 BA = out/v14/H29/sim_runs.csv ba_BASE·ba_SEL (682개, ≤ 1e-9).
  - --selftest: R5 (a = 0이면 H31 Ĝ = GC4, H29 Ĝ = G; β = 0이면 GC4 = G, H31 = H29)를 모든 표본에서 함께 확인.
G·GC4는 h24lib.load_all(), GC4_fullT는 h19lib.redistribute_full (h31lib.load_inputs). C1 값은 h31_eval.py가 쓴 out/v14/H31/h31_eval.json.

사용: .venv/bin/python -I -W ignore analysis_v14/H31_d4p_push/sim_h31.py [--oldseed] [--selftest] [--R n] [--scen a,b] [--csv 경로]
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
from h31lib import (ARMS, BETA, CLUSTER_DISTANCE, DIFFS, EVAL_R, H29_SIM_CSV, H29_SIM_OLD_CSV, K, KA_FULL, LABELS, OUT,  # noqa: E402
                    ROOT, TARGET_LABELS, arm_preds, bas, cname, correct, corrected, eval_rng, fast_clusters, load_inputs,
                    neighbor_sum, path_lp, redistribute_nested, sizes)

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
EVAL_JSON = OUT / "h31_eval.json"

REF_CSV_OLD = ROOT / "out/v12/H12/sim_runs.csv"   # 옛 난수 BASE 기준 (H29 R3와 같음)
# R3b 기준: analysis_v14/H24_group_push/logs/run_h24.log 450행 [C4 − BASE] (design 2.2·8장)
R3B_REF = {"m18": -0.0026, "m12": -0.0005, "m9": 0.0003, "m6": -0.0019, "m3": 0.0020, "mvar": -0.0009, "imb": -0.0014}
R3B_DBAR = -0.0006
R3B_TOL = 0.00005
FAIL = "### H31 시뮬레이션 실패"
DONE = "### H31 시뮬레이션 끝"
COMP = [a for a in ARMS if a != "BASE"]
DKEY = [f"{a}__{b}" for a, b in DIFFS]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    # ------------------------------------------------------------ 0. 입력
    log(f"== 0. 입력 {el()} | 난수 {'옛(crc32(이름), seed 0~19, 17시나리오)' if OLD else '새(crc32(\"h29_\" + 이름), seed 0~39, 19시나리오)'}"
        f"{' — SELFTEST (R5 함께 확인)' if SELF else ''}")
    X = load_inputs()
    G, GC4, GC4F, y, fold, train = X["G"], X["GC4"], X["GC4F"], X["y"], X["fold"], X["train"]
    PICKS = X["PICKS"]
    TEXT = train.text.values
    PROMPT = train.prompt_id.values
    N = len(y)
    ALL = np.arange(N)
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개 | 군 {ARMS}")
    log(f"  H29 (k_f, a_f) (sel_d0.json SEL): " + " / ".join(cname(c) for c in PICKS) + f" | _full 군 (k, a) {cname(KA_FULL)}")
    log(f"  D4P 전체 OOF T (_full 군): " + ", ".join(f"T {T}" for _, T in X["T_full"]) + " (gem, glm, fg53, fgfl 순)")
    log(f"  OOF 게이트 뒤 argmax BA BASE {bas(y, G.argmax(1)):.4f}, D4P {bas(y, GC4.argmax(1)):.4f}")
    if SELF:
        GC4_b0 = redistribute_nested(G, X["v4"], fold, X["c4_lists"], 0.0)
        r5_b0_glob = float(np.abs(GC4_b0 - G).max())
        log(f"  R5 (β = 0) 전체 OOF: max|GC4(β 0) − G| {r5_b0_glob:.3g} (기준 ≤ 1e-12)")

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
    STORE_SCEN = {"m18", "m12", "m9", "m6", "m3", "mvar", "m2"}
    PAIR_SCEN = ("m18", "m6", "m3")
    PAIR_CNT = {s: {} for s in PAIR_SCEN}
    RECALL = {s: [] for s in ("m6", "m3")}
    R5 = dict(a0_dev=0.0, a0_chg=0, b0_dev=0.0, b0_chg=0, b0_d4p_chg=0, n=0)
    for name in ORDER:
        group, _, r1 = SCEN[name]
        R = 1 if r1 else args.R
        for seed in range(R):
            d = make(name, seed)
            rows, src, yy = d["rows"], d["src"], d["yy"]
            cl = apply_merge(clusters_for(rows, CLUSTER_DISTANCE), rows, d["merge"])
            # 행 단위: 점수는 src 지문(G·GC4·GC4F), 보정 (k, a)는 fold(src), 묶음은 rows의 text (dup은 빌려 온 지문의 점수·fold)
            Gs, Cs, Fs, fs = G[src], GC4[src], GC4F[src], fold[src]
            preds, Gh = arm_preds(ARMS, Gs, Cs, Fs, fs, cl, PICKS)
            if SELF:   # R5
                G0 = corrected(["H29", "H31", "H29_full", "H31_full"], Gs, Cs, Fs, fs, cl, PICKS, zero_a=True)
                R5["a0_dev"] = max(R5["a0_dev"], float(np.abs(G0["H29"] - Gs).max()), float(np.abs(G0["H31"] - Cs).max()),
                                   float(np.abs(G0["H29_full"] - Gs).max()), float(np.abs(G0["H31_full"] - Fs).max()))
                R5["a0_chg"] += int((path_lp(G0["H31"], cl).argmax(1) != preds["D4P"]).sum()) \
                    + int((path_lp(G0["H29"], cl).argmax(1) != preds["BASE"]).sum())
                Bs = GC4_b0[src]
                Hb = correct(Bs, cl, fs, PICKS, S=neighbor_sum(Bs, cl), n=sizes(cl))
                R5["b0_dev"] = max(R5["b0_dev"], float(np.abs(Bs - Gs).max()), float(np.abs(Hb - Gh["H29"]).max()))
                R5["b0_chg"] += int((path_lp(Hb, cl).argmax(1) != preds["H29"]).sum())
                R5["b0_d4p_chg"] += int((path_lp(Bs, cl).argmax(1) != preds["BASE"]).sum())
                R5["n"] += 1
            rec = dict(scen=name, group=group, seed=seed, n=len(rows))
            for a in ARMS:
                rec[f"ba_{a}"] = bas(yy, preds[a])
            for a, b in DIFFS:
                k = f"{a}__{b}"
                rec[f"d_{k}"] = rec[f"ba_{a}"] - rec[f"ba_{b}"]
                ch = preds[a] != preds[b]
                okb = preds[b] == yy
                oka = preds[a] == yy
                rec[f"chg_{k}"] = int(ch.sum())
                rec[f"fix_{k}"] = int((ch & oka & ~okb).sum())
                rec[f"brk_{k}"] = int((ch & okb & ~oka).sum())
            recs.append(rec)
            if name in STORE_SCEN:
                STORE[(name, seed)] = (yy, PROMPT[rows], preds)
            if name in PAIR_CNT:
                ch = preds["H31"] != preds["H29"]
                for t, o, n in zip(yy[ch], preds["H29"][ch], preds["H31"][ch]):
                    PAIR_CNT[name][(t, o, n)] = PAIR_CNT[name].get((t, o, n), 0) + 1
            if name in RECALL:
                r9 = np.array([(preds["H29"][yy == k] == k).mean() if (yy == k).any() else np.nan for k in range(K)])
                r31 = np.array([(preds["H31"][yy == k] == k).mean() if (yy == k).any() else np.nan for k in range(K)])
                RECALL[name].append(r31 - r9)
            if r1:
                BOOT[name] = {f"{a}__{b}": boot(yy, PROMPT[rows], preds[b], preds[a]) for a, b in DIFFS}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 3. R3 / R3b / R5
    ok_all = True
    if not OLD:
        log(f"\n== 3. 재현 점검 R3: BASE·H29의 (scen, seed)별 BA vs {H29_SIM_CSV.relative_to(ROOT)} ba_BASE·ba_SEL {el()}")
        ref = pd.read_csv(H29_SIM_CSV)[["scen", "seed", "n", "ba_BASE", "ba_SEL"]].rename(
            columns={"ba_BASE": "ref_BASE", "ba_SEL": "ref_SEL", "n": "ref_n"})
        mg = df[["scen", "seed", "n", "ba_BASE", "ba_H29"]].merge(ref, on=["scen", "seed"], how="left")
        miss = int(mg.ref_BASE.isna().sum())
        dB = float((mg.ba_BASE - mg.ref_BASE).abs().max())
        dH = float((mg.ba_H29 - mg.ref_SEL).abs().max())
        nn = int((mg.n != mg.ref_n).sum())
        ok3 = miss == 0 and nn == 0 and dB <= 1e-9 and dH <= 1e-9 and (not FULL or len(mg) == 682)
        log(f"  R3 (scen, seed) {len(mg)}개{' (기대 682)' if FULL else ' (일부 실행)'} | 최대 절대 차이 BASE {dB:.3g}, H29 − SEL {dH:.3g}, "
            f"지문 수 다른 표본 {nn}개, 기준 csv에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if ok3 else '틀림'}")
        ok_all &= ok3
    else:
        log(f"\n== 3. 옛 난수 BASE·H29 대조 (참고 점검): {REF_CSV_OLD.relative_to(ROOT)} ba_BASE, {H29_SIM_OLD_CSV.relative_to(ROOT)} ba_SEL {el()}")
        ref = pd.read_csv(REF_CSV_OLD)[["scen", "seed", "n", "ba_BASE"]].rename(columns={"ba_BASE": "ref_BASE", "n": "ref_n"})
        r29 = pd.read_csv(H29_SIM_OLD_CSV)[["scen", "seed", "ba_SEL"]]
        mg = df[["scen", "seed", "n", "ba_BASE", "ba_H29"]].merge(ref, on=["scen", "seed"], how="left").merge(r29, on=["scen", "seed"], how="left")
        miss = int(mg.ref_BASE.isna().sum() + mg.ba_SEL.isna().sum())
        dB = float((mg.ba_BASE - mg.ref_BASE).abs().max())
        dH = float((mg.ba_H29 - mg.ba_SEL).abs().max())
        okb = miss == 0 and dB <= 1e-9 and dH <= 1e-9 and (not FULL or len(mg) == 302)
        log(f"  (scen, seed) {len(mg)}개{' (기대 302)' if FULL else ''} | 최대 절대 차이 BASE {dB:.3g}, H29 − H29 SEL(옛) {dH:.3g}, "
            f"기준에 없는 값 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if okb else '틀림'}")
        ok_all &= okb
        log(f"  R3b D4P − BASE 시나리오별 평균 Δ vs H24 run_h24.log 450행 (허용 ± {R3B_TOL}):")
        bad = []
        for s, v0 in R3B_REF.items():
            if s not in ORDER:
                continue
            v = float(agg.get_group(s)["d_D4P__BASE"].mean())
            okk = abs(v - v0) <= R3B_TOL + 1e-12
            if not okk and args.R == R_FULL:   # R이 20이 아니면 기준과 비교할 수 없어 참고만
                bad.append(s)
            log(f"    {s:5s} {v:+.4f} ({v:+.6f}) vs {v0:+.4f} -> {'같음' if okk else '다름'}{'' if args.R == R_FULL else ' (R ≠ 20, 참고)'}")
        if FULL:
            dbar = float(np.mean([agg.get_group(s)["d_D4P__BASE"].mean() for s in ("m18", "m12", "m9", "m6", "m3", "mvar")]))
            okd = abs(dbar - R3B_DBAR) <= R3B_TOL + 1e-12
            if not okd:
                bad.append("Δ̄")
            log(f"    P 6개 Δ̄ {dbar:+.4f} ({dbar:+.6f}) vs {R3B_DBAR:+.4f} -> {'같음' if okd else '다름'}")
        okr3b = not bad
        log(f"  R3b -> {'맞음' if okr3b else '틀림 (' + ', '.join(bad) + ')'}")
        ok_all &= okr3b
    if SELF:
        ok5 = R5["a0_dev"] <= 1e-12 and R5["a0_chg"] == 0 and R5["b0_dev"] <= 1e-12 and R5["b0_chg"] == 0 and r5_b0_glob <= 1e-12
        log(f"  R5 SELFTEST ({R5['n']}표본): a = 0 → max|Ĝ − 입력| (H29·H31·H29_full·H31_full) {R5['a0_dev']:.3g}, 예측 다른 지문 "
            f"(H31(a 0) − D4P, H29(a 0) − BASE) {R5['a0_chg']}개 | β = 0 → max(|GC4(β 0) − G|, |H31(β 0) Ĝ − H29 Ĝ|) {R5['b0_dev']:.3g} "
            f"(전체 OOF {r5_b0_glob:.3g}), 예측 다른 지문 H31(β 0) − H29 {R5['b0_chg']}개 (참고 D4P(β 0) − BASE {R5['b0_d4p_chg']}개) "
            f"(기준 ≤ 1e-12, 0개) -> {'맞음' if ok5 else '틀림'}")
        ok_all &= ok5
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    if not ok_all:
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 4. 평균 BA
    log("\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = v11 (게이트 → G2 → Sinkhorn), 군은 설계 3장")
    log(f"  {'시나리오':15s} {'':3s} " + " ".join(f"{c:>8s}" for c in ARMS))
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{c}'].mean():8.4f}" for c in ARMS))

    # ------------------------------------------------------------ 5. Δ
    log("\n-- 5. 평균 Δ = BA(군) − BA(기준), 같은 시나리오·seed에서 짝지음. 칸: 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 "
        "| 달라진 지문 (고침/망침) 반복 평균 (기준 대비)")
    log("        m18·merge_m18_f0.3은 R = 1이라 칸: Δ (프롬프트 단위 paired bootstrap 1,000회 95% 구간, 참고)")
    MEAN_D = {}
    for a, b in DIFFS:
        k = f"{a}__{b}"
        log(f"  [{a} − {b}]")
        for name in ORDER:
            g = agg.get_group(name)
            dv = g[f"d_{k}"]
            MEAN_D[(name, k)] = dv.mean()
            if name in BOOT:
                lo, hi = BOOT[name][k]
                c = f"{dv.mean():+.4f} ({lo:+.4f}, {hi:+.4f})"
            else:
                c = f"{dv.mean():+.4f} [{dv.min():+.4f}, {dv.max():+.4f}] {np.mean(dv > 0):.2f}"
            c += f" | {g[f'chg_{k}'].mean():6.1f} ({g[f'fix_{k}'].mean():5.1f}/{g[f'brk_{k}'].mean():5.1f})"
            log(f"    {name:15s} [{SCEN[name][0]}] {c}")

    log("\n-- 5-1. 상호작용 I = Δ(H31 − BASE) − Δ(D4P − BASE) − Δ(H29 − BASE), 시나리오별 평균 Δ로 (참고)")
    for name in ORDER:
        I = MEAN_D[(name, "H31__BASE")] - MEAN_D[(name, "D4P__BASE")] - MEAN_D[(name, "H29__BASE")]
        log(f"    {name:15s} [{SCEN[name][0]}] {I:+.4f} ({I:+.6f})")

    # 쌍별 상위 10, 목표 라벨 recall Δ
    tot = {}
    for s in PAIR_SCEN:
        if s not in ORDER:
            continue
        for key, c in PAIR_CNT[s].items():
            tot[key] = tot.get(key, 0) + c
        cnt = sorted(PAIR_CNT[s].items(), key=lambda kv: -kv[1])[:10]
        log(f"\n-- 5-2. [{s}] H31이 H29와 다르게 예측한 지문 쌍별 (정답, H29 예측 → H31 예측) 상위 10개 (반복 합, 전체 {sum(PAIR_CNT[s].values())}개): "
            + "; ".join(f"({LABELS[t]}, {LABELS[o]} → {LABELS[n]}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt))
    if tot:
        cnt = sorted(tot.items(), key=lambda kv: -kv[1])[:10]
        log(f"\n-- 5-2. [m18·m6·m3 합] H29 → H31 바뀐 지문 쌍별 상위 10개 (전체 {sum(tot.values())}개): "
            + "; ".join(f"({LABELS[t]}, {LABELS[o]} → {LABELS[n]}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt))
    for s in ("m6", "m3"):
        if s not in ORDER:
            continue
        rd = np.nanmean(np.stack(RECALL[s]), axis=0)
        log(f"   [{s}] 목표 4쌍 라벨 recall Δ(H31 − H29), 반복 평균: " + ", ".join(f"{l} {rd[LABELS.index(l)]:+.4f}" for l in TARGET_LABELS)
            + f" | 5개 평균 {np.mean([rd[LABELS.index(l)] for l in TARGET_LABELS]):+.4f}")
        log(f"   [{s}] 모든 라벨 recall Δ(H31 − H29): " + ", ".join(f"{LABELS[k]} {rd[k]:+.4f}" for k in range(K)))

    # ------------------------------------------------------------ 6. 그룹 요약
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    SM = [s for s in ("m6", "m3", "m2") if s in ORDER]
    HG = [s for s in ORDER if SCEN[s][0] == "H"]
    SG = [s for s in ORDER if SCEN[s][0] == "S"]
    log(f"\n== 6. 그룹 요약{'' if FULL else ' — 일부 시나리오 또는 R이 기본값이 아니라 참고용'} {el()}")
    log(f"  P 6개 {P6}, P 7개 {P7}, 작은 묶음 {SM}, H {HG}, 13개 = P 7개 + H")
    for k in DKEY:
        log(f"  [{k}] H: " + ", ".join(f"{s} {MEAN_D[(s, k)]:+.4f}" for s in HG)
            + (f" | 최솟값 {min(MEAN_D[(s, k)] for s in HG):+.4f}" if HG else ""))
        log(f"  [{k}] S(참고): " + ", ".join(f"{s} {MEAN_D[(s, k)]:+.4f}" for s in SG))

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

    WCACHE = {}

    def wb(s, sd, a):
        if (s, sd, a) not in WCACHE:
            yy, pr, preds = STORE[(s, sd)]
            WCACHE[(s, sd, a)] = wba(*tabs(yy, pr, preds[a]), W)
        return WCACHE[(s, sd, a)]

    def boot_group(scens, a, b0):
        per = []
        for s in scens:
            seeds = sorted(k[1] for k in STORE if k[0] == s)
            per.append(np.mean([wb(s, sd, a) - wb(s, sd, b0) for sd in seeds], axis=0))
        return np.mean(per, axis=0) if per else np.full(NB, np.nan)

    RES = {}
    for a, b0 in DIFFS:
        kk = f"{a}__{b0}"
        bd = boot_group(P6, a, b0)
        bs = boot_group(SM, a, b0)
        dbar = float(np.mean([MEAN_D[(s, kk)] for s in P6])) if P6 else np.nan
        small = float(np.mean([MEAN_D[(s, kk)] for s in SM])) if SM else np.nan
        p7 = {s: MEAN_D[(s, kk)] for s in P7}
        hmin = min(MEAN_D[(s, kk)] for s in HG) if HG else np.nan
        all13 = {s: MEAN_D[(s, kk)] for s in P7 + HG}
        RES[kk] = dict(dbar=dbar, p7=p7, p7min=min(p7.values()) if p7 else np.nan, P=float(np.mean(bd > 0)),
                       lo=float(np.percentile(bd, 2.5)), hi=float(np.percentile(bd, 97.5)), small=small,
                       slo=float(np.percentile(bs, 2.5)), shi=float(np.percentile(bs, 97.5)), hmin=hmin,
                       min13=min(all13.values()) if all13 else np.nan,
                       argmin13=min(all13, key=all13.get) if all13 else None, sc={s: MEAN_D[(s, kk)] for s in ORDER})
        log(f"  [{a} − {b0}] P 6개 Δ̄ {dbar:+.4f} ({dbar:+.6f}), bootstrap P(Δ̄ > 0) {RES[kk]['P']:.3f}, 2.5 / 97.5 백분위수 "
            f"{RES[kk]['lo']:+.4f} / {RES[kk]['hi']:+.4f} | P 7개 평균 Δ: " + ", ".join(f"{s} {v:+.4f}" for s, v in p7.items())
            + f" (최솟값 {RES[kk]['p7min']:+.4f}) | H {len(HG)}개 최솟값 {hmin:+.4f} | 13개 최솟값 {RES[kk]['min13']:+.4f} "
            f"({RES[kk]['argmin13']}) | 작은 묶음 평균 Δ(" + "·".join(SM) + f") {small:+.4f} [bootstrap {RES[kk]['slo']:+.4f}, {RES[kk]['shi']:+.4f}]")
    if all(k in RES for k in ("H31__BASE", "D4P__BASE", "H29__BASE")):
        I = RES["H31__BASE"]["dbar"] - RES["D4P__BASE"]["dbar"] - RES["H29__BASE"]["dbar"]
        log(f"  상호작용 I = Δ̄(H31) − Δ̄(D4P) − Δ̄(H29) = {RES['H31__BASE']['dbar']:+.6f} − ({RES['D4P__BASE']['dbar']:+.6f}) − "
            f"({RES['H29__BASE']['dbar']:+.6f}) = {I:+.4f} ({I:+.6f}) (참고)")
        RES["I"] = I
    (Path(args.csv).parent / f"sim_res{TAG}.json").write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # ------------------------------------------------------------ 4.4 옛 표본
    if OLD:
        log(f"\n== 4.4 옛 표본 (참고, 판정 안 함): 위 5·6장이 옛 난수(crc32(이름), seed 0~19, 17시나리오) 값입니다. 새 표본과 나란히 {el()}")
        newp = OUT / "sim_runs.csv"
        newdf = pd.read_csv(newp) if (newp.exists() and not SELF) else None
        if newdf is not None:
            log(f"  새 표본 값: {newp} (수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(newp.stat().st_mtime))})")
        else:
            log("  새 표본 값: 아직 없음 (all 단계에서 옛 표본을 먼저 돌림). 새 표본 값은 sim_h31.log 참고")
        log(f"\n{DONE} {el()}")
        return

    if SELF:
        log(f"\n(selftest: 판정 입력 줄은 all 단계 sim_h31.log에만 찍습니다)\n{DONE} {el()}")
        return

    # ------------------------------------------------------------ 판정 입력 (design 5·6장)
    log(f"\n== 판정 입력 (design 5장 P0, 6장 C1·C2·C3·C7, 실행 전 고정. 판정은 S2){'' if FULL and not SELF else ' — 참고용 실행'} {el()}")
    r31, r4p, r29 = RES["H31__BASE"], RES["D4P__BASE"], RES["H29__BASE"]
    mx = max(r4p["dbar"], r29["dbar"])
    p01 = r31["dbar"] <= mx
    log(f"  P0-1 Δ̄(H31 − BASE) {r31['dbar']:+.4f} ({r31['dbar']:+.6f}) ≤ max(Δ̄(D4P − BASE) {r4p['dbar']:+.4f} ({r4p['dbar']:+.6f}), "
        f"Δ̄(H29 − BASE) {r29['dbar']:+.4f} ({r29['dbar']:+.6f})) = {mx:+.6f} -> {tf(p01)}")
    for kk in ("H31__H29", "H31__D4P"):
        q = RES[kk]
        log(f"  (함께, 판정 안 함) Δ̄({kk.replace('__', ' − ')}) {q['dbar']:+.4f} ({q['dbar']:+.6f}), bootstrap P(Δ̄ > 0) {q['P']:.3f}, "
            f"2.5 / 97.5 {q['lo']:+.4f} / {q['hi']:+.4f}")
    if EVAL_JSON.exists() and not SELF:
        ev = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
        c1v = ev["SK"]["H31"]
    else:
        c1v = None
    p0 = not p01
    if p0:
        c2 = r31["dbar"] > 0 and r31["P"] >= 0.90
        c3 = r31["p7min"] >= -0.0030
        c7 = r31["min13"] >= 0
        log(f"  C2 (주) G2 경로 P 6개 Δ̄(H31 − BASE) {r31['dbar']:+.4f} ({r31['dbar']:+.6f}) (기준 > 0) -> {tf(r31['dbar'] > 0)} | "
            f"P(Δ̄ > 0) {r31['P']:.3f} (기준 ≥ 0.90) -> {tf(r31['P'] >= 0.90)} | 2.5 / 97.5 {r31['lo']:+.4f} / {r31['hi']:+.4f} | C2 -> {tf(c2)}")
        log(f"  C3 P 7개 시나리오 평균 Δ(H31 − BASE) 최솟값 {r31['p7min']:+.4f} ({r31['p7min']:+.6f}) (기준 ≥ −0.0030) -> {tf(c3)}")
        if c1v is not None:
            c1 = c1v["v"] >= 0.004 - 1e-12 and c1v["p"] >= 0.90 and c1v["npos"] >= 4
            log(f"  C1 Δ_SK(H31 − V11) {c1v['v']:+.4f} ({c1v['v']:+.6f}) (기준 ≥ +0.004) -> {tf(c1v['v'] >= 0.004 - 1e-12)} | P(Δ>0) "
                f"{c1v['p']:.3f} (기준 ≥ 0.90) -> {tf(c1v['p'] >= 0.90)} | Δ>0 fold {c1v['npos']}/5 (기준 ≥ 4) -> {tf(c1v['npos'] >= 4)} | "
                f"95% [{c1v['lo']:+.4f}, {c1v['hi']:+.4f}] | C1 -> {tf(c1)} ({EVAL_JSON.name})")
        else:
            c1 = False
            log(f"  C1: {EVAL_JSON} 없음 (selftest 또는 h31_eval.py 미실행) -> 거짓으로 둠")
        log(f"  C7 13개(P 7개 + H {len(HG)}개) 평균 Δ(H31 − BASE) 최솟값 {r31['min13']:+.4f} ({r31['min13']:+.6f}) ({r31['argmin13']}) "
            f"(기준 ≥ 0) -> {tf(c7)}")
        rej = [("C2 Δ̄ ≤ 0", r31["dbar"] <= 0), ("P(Δ̄ > 0) < 0.70", r31["P"] < 0.70)]
        if c1 and c2 and c3:
            concl = "채택(LB 후보)"
        elif (not c1) and c2 and c3 and c7:
            concl = "보류 + S1 LB 확인 후보"
        elif any(v for _, v in rej):
            concl = "기각"
        else:
            concl = "보류"
        log("  기각 규칙: P0 거짓 -> 거짓, " + ", ".join(f"{n} -> {tf(v)}" for n, v in rej))
        log(f"  종합 (design 6장 결론 규칙): P0 통과, C1 {tf(c1)}, C2 {tf(c2)}, C3 {tf(c3)}, C7 {tf(c7)} -> 규칙상 {concl} (판정은 S2)")
    else:
        log("  P0-1 참 -> design 5장: 기각하고 멈춤 (6장 판정·7장 커널 준비 안 함). 결론 규칙상 기각 (판정은 S2)")
    log(f"\nP0 {'통과' if p0 else '거짓'} (P0-1이 참이면 거짓)")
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
