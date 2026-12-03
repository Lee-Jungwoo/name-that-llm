"""실험 14-H37 test 경로 시뮬레이션 (design.md 5.1절 G2 경로 근사(P0), 6.1절 G2 test 경로, 6.2절 R3'·R6', 7장 C2·C3·C4). CPU만 씁니다.

analysis_v12/H5_pair_rank/sim_h5.py를 복사해 군 만드는 부분과 요약만 바꿨습니다(시나리오 17개, 난수 규칙, Δ̄, R6·R5·R3 점검은 그대로).
군의 점수: 게이트 뒤 OOF 점수 G(DeBERTa만 바꿈) -> center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"]) -> 지문 200개 이상이면 Sinkhorn -> argmax.
BASE = V11(DeBERTa H4, lora 0.6 / deb 0.2 / ng 0.2 + G2). 각 군의 Blend는 H1 common._lsm으로 만듭니다(sim_h5.py와 같음).
모드
  --p0  : 하이브리드(V11 DeBERTa OOF에서 fold 0 행만 P0 로짓으로 바꿈) H_C0_42·H_H37_42·H_C0_1042·H_H37_1042 (입력 out/v14/H37/p0/h37_fold0.npz).
          보고 ① 표본 전체 BA로 낸 Δ̄(P 6개)·P7 최솟값 (fold 0 행만 바뀌므로 약 1/5로 묽어진 값),
               ② fold 0 출신 슬롯(fold[src] == 0)만의 BA로 낸 Δ̄(P 6개). 둘 다 H37_s − C0_s와 H37_s − V11, 시드별과 두 시드 평균.
  (기본): 본 단계 5 fold OOF 군 C0_42·H37_42·C0_1042·H37_1042 (out/v14/H37/ntl_deb_v14h37_<군>_oof.npz). 판정 입력 C2·C3·C4.
  --selftest: 모든 군 = V11 (모든 Δ가 정확히 0이어야 함, R6'). --p0와 함께 쓰면 하이브리드 fold 0 = V11.
R3' (= sim_h5 R3): BASE(V11)의 (시나리오, seed)별 BA = out/v12/H3/sim_runs.csv의 ba_BASE (≤ 1e-9).
H1 common.py·h1lib.py는 import만, H6 gamma_cell.py는 읽어서 exec만 합니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H37_xp_supcon/sim_h37.py [--p0] [--selftest] [--R 20] [--scen m6,m3] [--csv <경로>]
끝 표시 "### H37 시뮬레이션 끝", 실패 "### H37 시뮬레이션 실패".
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
ROOT_ = HERE.parents[1]
sys.path.insert(0, str(ROOT_ / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(ROOT_ / "analysis_v11/H1_assign"))
from common import (CLUSTER_DISTANCE, K, ROOT, SINKHORN, SINKHORN_MIN_ROWS, _lsm, bas, base_lp,  # noqa: E402
                    fast_clusters, load_oof, sinkhorn_balance)
from h1lib import DEB_PATHS, W_BASE, Blend, fmt, load_base, load_deb  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--csv", default=None)
ap.add_argument("--p0", action="store_true")
ap.add_argument("--p0-npz", default=str(ROOT / "out/v14/H37/p0/h37_fold0.npz"))
ap.add_argument("--oof-dir", default=str(ROOT / "out/v14/H37"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()

H6_CSV = ROOT / "out/v11/H6/sim_runs.csv"
FAIL = "### H37 시뮬레이션 실패"
DONE = "### H37 시뮬레이션 끝"
H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"
SEEDS = [42, 1042]
ARM_NAMES = [f"{a}_{s}" for s in SEEDS for a in ("C0", "H37")]
if args.csv is None:
    args.csv = str(ROOT / "out/v14/H37" / (("selftest_" if args.selftest else "") + ("sim_runs_p0.csv" if args.p0 else "sim_runs.csv")))


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


# ---------------------------------------------------------------- γ(n_c) 셀 (H6, 읽어서 exec만)
_ns = dict(np=np)
exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
GAMMA_FNS, center_by_cluster_gamma = _ns["GAMMA_FNS"], _ns["center_by_cluster_gamma"]
G2 = GAMMA_FNS["G2"]


def arm_lp(S, cl, fn):
    """sim_h6.py arm_lp와 같음: γ(n_c) 중심화 -> 지문 200개 이상이면 Sinkhorn."""
    lp = center_by_cluster_gamma(S, cl, fn)
    if len(S) >= SINKHORN_MIN_ROWS:
        lp = sinkhorn_balance(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
    return lp


def main():
    # ------------------------------------------------------------ 0. 입력
    log(f"== 0. 입력 {el()} | 모드 {'P0 하이브리드' if args.p0 else '본 단계 5 fold'}{' selftest' if args.selftest else ''}")
    G_v10, y, train = load_oof()
    TEXT = train.text.values
    PROMPT = train.prompt_id.values
    N = len(y)
    ALL = np.arange(N)
    D = load_base()
    assert (D["y"] == y).all() and (D["ids"] == train.id.values).all()
    FOLD = D["fold"]
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개 | γ = G2 (n_c 2 / 6 / 18: "
        + " / ".join(f"{G2(n):.3f}" for n in (2, 6, 18)) + ")")

    # ------------------------------------------------------------ 1. R6: 옮겨 쓴 게이트로 만든 v10 G == load_oof()의 G
    log(f"\n== 1. 재현 점검 R6 {el()}")
    # 참고: h4_eval.py·노트북 식 lsm으로 만든 G (float32 로짓이라 _lsm과 1e-6 정도 다름)
    b_nb = Blend(D["ng"], D["lora"], D["deb_v10"], y, D["folds"])
    G_nb = b_nb.gate(b_nb.blend(W_BASE))
    log(f"  참고: h4_eval.py 식 lsm(최댓값 빼고 exp 합의 log)의 G − load_oof() G 최대 절대 차이 {float(np.abs(G_nb - G_v10).max()):.3g}, "
        f"argmax가 다른 지문 {int((G_nb.argmax(1) != G_v10.argmax(1)).sum())}개, 게이트 뒤 BA {bas(y, G_nb.argmax(1)):.4f}")
    log("  -> 시뮬레이션의 G는 모두 load_oof()와 같은 _lsm(logsumexp)으로 만듭니다(H6 sim_runs.csv의 G와 같은 식). "
        "아래 R6은 같은 _lsm에서 게이트 함수를 비교합니다.")
    b10 = Blend(D["ng"], D["lora"], D["deb_v10"], y, D["folds"], lsm_fn=_lsm)
    G_mine = b10.gate(b10.blend(W_BASE))
    r6 = float(np.abs(G_mine - G_v10).max())
    ok6 = r6 <= 1e-9
    log(f"  h1lib 게이트(v10 DeBERTa, {fmt(W_BASE)})의 G − H1 load_oof()의 G 최대 절대 차이 {r6:.3g} (기준 ≤ 1e-9) -> "
        f"{'맞음' if ok6 else '틀림'} | 게이트 뒤 argmax BA {bas(y, G_mine.argmax(1)):.4f} / {bas(y, G_v10.argmax(1)):.4f}")
    if not ok6:
        log(f"{FAIL}: 재현 점검 R6 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 군의 G (BASE = V11)
    DEB = {"BASE": load_deb(DEB_PATHS["H4"], D)}
    log(f"  V11(BASE) DeBERTa OOF: {DEB_PATHS['H4']}")
    f0 = np.where(FOLD == 0)[0]
    if args.selftest:
        log("  selftest: 모든 군 = V11 OOF (모든 Δ가 정확히 0이어야 함)")
        for a in ARM_NAMES:
            DEB[a] = DEB["BASE"].copy()
    elif args.p0:
        z = np.load(args.p0_npz)
        assert (z["rows"] == f0).all() and (z["ids"] == D["ids"][f0]).all() and (z["y"] == y[f0]).all()
        log(f"  P0 로짓: {args.p0_npz} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(args.p0_npz).stat().st_mtime))}")
        for a in ARM_NAMES:
            d = DEB["BASE"].copy()
            d[f0] = z[f"logits_{a}"]
            DEB[a] = d
    else:
        for a in ARM_NAMES:
            path = Path(args.oof_dir) / f"ntl_deb_v14h37_{a}_oof.npz"
            DEB[a] = load_deb(path, D)
            log(f"  {a} DeBERTa OOF: {path} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(path.stat().st_mtime))}")
    GS = {}
    for a, d in DEB.items():
        assert d.shape == (N, K) and np.isfinite(d).all(), a
        if args.p0:
            assert np.array_equal(d[FOLD != 0], DEB["BASE"][FOLD != 0]), f"{a}: fold 0 밖 행이 V11과 다름"
        bh = Blend(D["ng"], D["lora"], d, y, D["folds"], lsm_fn=_lsm)
        GS[a] = bh.gate(bh.blend(W_BASE))
    ARMS = list(GS)
    COMP = [a for a in ARMS if a != "BASE"]
    PAIRS = [(f"H37_{s}", f"C0_{s}") for s in SEEDS] + [(f"H37_{s}", "BASE") for s in SEEDS] + [(f"C0_{s}", "BASE") for s in SEEDS]
    for a in ARMS:
        log(f"  OOF 게이트 뒤 argmax BA {a} {bas(y, GS[a].argmax(1)):.4f}")

    # ------------------------------------------------------------ 시나리오 (sim_h6.py와 같은 코드, S 대신 src)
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

    # ------------------------------------------------------------ 2. 본 실행 (R5용 v10 열도 같은 표본에서 계산)
    log(f"\n== 2. 시나리오 × 군 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18·merge_m18_f0.3은 R = 1) {el()}")
    recs, BOOT, STORE = [], {}, {}
    for name in ORDER:
        group, _, r1 = SCEN[name]
        R = 1 if r1 else args.R
        for seed in range(R):
            d = make(name, seed)
            rows, src, yy = d["rows"], d["src"], d["yy"]
            cl = apply_merge(clusters_for(rows, CLUSTER_DISTANCE), rows, d["merge"])
            rec = dict(scen=name, group=group, seed=seed, n=len(rows))
            S10 = G_v10[src]
            rec["ba_v10_BASE"] = bas(yy, base_lp(S10, cl).argmax(1))
            rec["ba_v10_G2"] = bas(yy, arm_lp(S10, cl, G2).argmax(1))
            preds = {a: arm_lp(GS[a][src], cl, G2).argmax(1) for a in ARMS}
            m0 = FOLD[src] == 0  # fold 0 출신 슬롯
            rec["n_f0"] = int(m0.sum())
            for a in ARMS:
                rec[f"ba_{a}"] = bas(yy, preds[a])
                if args.p0:
                    rec[f"f0ba_{a}"] = bas(yy[m0], preds[a][m0]) if m0.any() else np.nan
            for hi, lo in PAIRS:
                k = f"{hi}-{lo}"
                rec[f"d_{k}"] = rec[f"ba_{hi}"] - rec[f"ba_{lo}"]
                if args.p0:
                    rec[f"f0d_{k}"] = rec[f"f0ba_{hi}"] - rec[f"f0ba_{lo}"]
                ch = preds[hi] != preds[lo]
                okh, okl = preds[hi] == yy, preds[lo] == yy
                rec[f"chg_{k}"] = int(ch.sum())
                rec[f"fix_{k}"] = int((ch & okh & ~okl).sum())
                rec[f"brk_{k}"] = int((ch & okl & ~okh).sum())
            recs.append(rec)
            if group == "P":
                STORE[(name, seed)] = (yy, PROMPT[rows], preds)
            if r1:
                BOOT[name] = {f"{hi}-{lo}": boot(yy, PROMPT[rows], preds[lo], preds[hi]) for hi, lo in PAIRS}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)

    # ------------------------------------------------------------ 3. R5
    log(f"\n== 3. 재현 점검 R5: v10 G(H1 load_oof()) + G2 / BASE(H1 base_lp) vs {H6_CSV} (ba_G2, ba_BASE) {el()}")
    h6 = pd.read_csv(H6_CSV)[["scen", "seed", "ba_G2", "ba_BASE"]].rename(columns={"ba_G2": "h6_G2", "ba_BASE": "h6_BASE"})
    mg = df[["scen", "seed", "ba_v10_G2", "ba_v10_BASE"]].merge(h6, on=["scen", "seed"], how="left")
    miss = int(mg.h6_G2.isna().sum())
    dg2 = float((mg.ba_v10_G2 - mg.h6_G2).abs().max())
    dbs = float((mg.ba_v10_BASE - mg.h6_BASE).abs().max())
    ok5 = miss == 0 and dg2 <= 1e-9 and dbs <= 1e-9 and (not FULL or len(mg) == 302)
    log(f"  (scen, seed) {len(mg)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 G2 {dg2:.3g}, BASE {dbs:.3g} | "
        f"H6에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if ok5 else '틀림'}")
    if not ok5:
        log(f"{FAIL}: 재현 점검 R5 어긋남")
        sys.exit(2)
    log(f"\n== 3b. 재현 점검 R3: BASE(V11)의 (시나리오, seed)별 BA vs {H3_CSV} ba_BASE {el()}")
    h3 = pd.read_csv(H3_CSV)[["scen", "seed", "ba_BASE"]].rename(columns={"ba_BASE": "h3_BASE"})
    m3 = df[["scen", "seed", "ba_BASE"]].merge(h3, on=["scen", "seed"], how="left")
    miss3 = int(m3.h3_BASE.isna().sum())
    d3 = float((m3.ba_BASE - m3.h3_BASE).abs().max())
    ok3 = miss3 == 0 and d3 <= 1e-9 and (not FULL or len(m3) == 302)
    log(f"  (scen, seed) {len(m3)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 {d3:.3g} | H3에 없는 표본 {miss3}개 (기준 ≤ 1e-9) -> "
        f"{'맞음' if ok3 else '틀림'}")
    if not ok3:
        log(f"{FAIL}: 재현 점검 R3 어긋남")
        sys.exit(2)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 4. 평균 BA
    log(f"\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = V11 ({fmt(W_BASE)} + G2), "
        f"다른 군 = DeBERTa만 바꾼 같은 블렌드 → 게이트 + G2{' (fold 0만 교체한 하이브리드)' if args.p0 else ''} | 참고: v10 G + G2 열")
    log(f"  {'시나리오':15s} {'':3s} " + " ".join(f"{c:>9s}" for c in ARMS) + f" {'v10_G2':>8s}" + ("  | fold 0 슬롯 수" if args.p0 else ""))
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{c}'].mean():9.4f}" for c in ARMS) + f" {g.ba_v10_G2.mean():8.4f}"
            + (f"  | {g.n_f0.mean():.1f}" if args.p0 else ""))
    if args.p0:
        log("\n-- 4b. fold 0 출신 슬롯만의 평균 BA")
        for name in ORDER:
            g = agg.get_group(name)
            log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'f0ba_{c}'].mean():9.4f}" for c in ARMS))

    # ------------------------------------------------------------ 5. Δ
    log("\n-- 5. 평균 Δ = BA(앞 군) − BA(뒤 군), 같은 시나리오·seed에서 짝지음. 칸: 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 | 달라진 지문 (고침/망침) 반복 평균")
    log("        m18·merge_m18_f0.3은 R = 1이라 칸: Δ (프롬프트 단위 paired bootstrap 1,000회 95% 구간, 참고)")
    MEAN_D, MEAN_F0 = {}, {}
    for name in ORDER:
        g = agg.get_group(name)
        cells = []
        for hi, lo in PAIRS:
            k = f"{hi}-{lo}"
            dv = g[f"d_{k}"]
            MEAN_D[(name, k)] = dv.mean()
            if args.p0:
                MEAN_F0[(name, k)] = g[f"f0d_{k}"].mean()
            if name in BOOT:
                lo_, hi_ = BOOT[name][k]
                c = f"{k} {dv.mean():+.4f} ({lo_:+.4f}, {hi_:+.4f})"
            else:
                c = f"{k} {dv.mean():+.4f} [{dv.min():+.4f}, {dv.max():+.4f}] {np.mean(dv > 0):.2f}"
            c += f" | {g[f'chg_{k}'].mean():5.1f} ({g[f'fix_{k}'].mean():4.1f}/{g[f'brk_{k}'].mean():4.1f})"
            cells.append(c)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " || ".join(cells))
    if args.p0:
        log("\n-- 5b. fold 0 출신 슬롯만의 평균 Δ")
        for name in ORDER:
            log(f"  {name:15s} [{SCEN[name][0]}] " + " | ".join(f"{hi}-{lo} {MEAN_F0[(name, f'{hi}-{lo}')]:+.4f}" for hi, lo in PAIRS))

    # ------------------------------------------------------------ 6. 그룹 요약과 판정 입력
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    HG = [s for s in ORDER if SCEN[s][0] == "H"]
    SG = [s for s in ORDER if SCEN[s][0] == "S"]
    log(f"\n== 6. 그룹 요약{'' if FULL else ' — 일부 시나리오 또는 R ≠ 20이라 참고용'} {el()}")
    log(f"  P 6개 {P6}, P 7개 {P7}")
    for hi, lo in PAIRS:
        k = f"{hi}-{lo}"
        log(f"  [{k}] H(참고): " + ", ".join(f"{s} {MEAN_D[(s, k)]:+.4f}" for s in HG)
            + (f" | 최솟값 {min(MEAN_D[(s, k)] for s in HG):+.4f}" if HG else "") + " | S(참고): " + ", ".join(f"{s} {MEAN_D[(s, k)]:+.4f}" for s in SG))

    # Δ̄ bootstrap (참고): sim_h5.py와 같은 프롬프트 가중치 w_p (1,000회, seed 0)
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

    RES = {}
    for hi, lo in PAIRS:
        k = f"{hi}-{lo}"
        per_scen = []
        for s in P6:
            seeds = sorted(kk[1] for kk in STORE if kk[0] == s)
            per_scen.append(np.mean([wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][hi]), W)
                                     - wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][lo]), W) for sd in seeds], axis=0))
        bd = np.mean(per_scen, axis=0) if per_scen else np.full(NB, np.nan)
        dbar = float(np.mean([MEAN_D[(s, k)] for s in P6])) if P6 else np.nan
        p7 = {s: MEAN_D[(s, k)] for s in P7}
        RES[k] = dict(dbar=dbar, p7=p7, p7min=min(p7.values()) if p7 else np.nan, bd=bd,
                      f0dbar=float(np.mean([MEAN_F0[(s, k)] for s in P6])) if args.p0 and P6 else np.nan)
        log(f"  [{k}] P 6개 Δ̄ {dbar:+.4f} ({dbar:+.6f}) | P 7개 평균 Δ: " + ", ".join(f"{s} {v:+.4f}" for s, v in p7.items())
            + f" (최솟값 {RES[k]['p7min']:+.4f}) | Δ̄ bootstrap(참고) 2.5 / 97.5 백분위수 {np.percentile(bd, 2.5):+.4f} / {np.percentile(bd, 97.5):+.4f}"
            + (f" | fold 0 슬롯만 P 6개 Δ̄ {RES[k]['f0dbar']:+.4f} ({RES[k]['f0dbar']:+.6f})" if args.p0 else ""))

    if args.p0:
        log(f"\n== G2 경로 근사 (설계 5.1절, 보고만 — 판정 안 함){' — selftest' if args.selftest else ''} {el()}")
        for lab, keys in (("H37_s − C0_s", [f"H37_{s}-C0_{s}" for s in SEEDS]), ("H37_s − V11", [f"H37_{s}-BASE" for s in SEEDS])):
            r = [RES[k] for k in keys]
            log(f"  {lab}: ① 표본 전체 P 6개 Δ̄ 시드 42 {r[0]['dbar']:+.4f}, 시드 1042 {r[1]['dbar']:+.4f}, 평균 {np.mean([x['dbar'] for x in r]):+.4f} | "
                f"P7 최솟값 시드 42 {r[0]['p7min']:+.4f}, 시드 1042 {r[1]['p7min']:+.4f}, (두 시드 평균 Δ의 P7 최솟값 "
                f"{min(np.mean([x['p7'][s] for x in r]) for s in P7):+.4f}) || ② fold 0 슬롯만 P 6개 Δ̄ 시드 42 {r[0]['f0dbar']:+.4f}, "
                f"시드 1042 {r[1]['f0dbar']:+.4f}, 평균 {np.mean([x['f0dbar'] for x in r]):+.4f}")
    else:
        log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){'' if FULL and not args.selftest else ' — 참고용 실행'} {el()}")
        r = RES["H37_42-BASE"]
        log(f"  C2 G2 test 경로 P 6개 Δ̄ (H37_42 − V11) {r['dbar']:+.4f} ({r['dbar']:+.6f}) (기준 > 0) -> {tf(r['dbar'] > 0)} | Δ̄ bootstrap 2.5 / 97.5 백분위수 "
            f"{np.percentile(r['bd'], 2.5):+.4f} / {np.percentile(r['bd'], 97.5):+.4f}")
        log(f"  C3 G2 test 경로 P 7개 시나리오 평균 Δ(H37_42 − V11)의 최솟값 {r['p7min']:+.4f} ({r['p7min']:+.6f}) (기준 ≥ −0.0030) -> "
            f"{tf(r['p7min'] >= -0.0030)} | " + ", ".join(f"{s_} {v:+.4f}" for s_, v in r["p7"].items()))
        r4 = RES["H37_42-C0_42"]
        log(f"  C4 G2 test 경로 P 6개 Δ̄ (H37_42 − C0_42) {r4['dbar']:+.4f} ({r4['dbar']:+.6f}) (기준 > 0) -> {tf(r4['dbar'] > 0)} | P7 최솟값 {r4['p7min']:+.4f}")
        log(f"  (기각 규칙) C2의 Δ̄ < −0.0020 -> {tf(r['dbar'] < -0.0020)}")
        log(f"  (참고) H37_1042 − C0_1042: Δ̄ {RES['H37_1042-C0_1042']['dbar']:+.4f} | H37_1042 − V11: Δ̄ {RES['H37_1042-BASE']['dbar']:+.4f} | "
            f"C0_42 − V11: Δ̄ {RES['C0_42-BASE']['dbar']:+.4f} | C0_1042 − V11: Δ̄ {RES['C0_1042-BASE']['dbar']:+.4f}")
    if args.selftest:
        cols = [c for c in df.columns if c.startswith(("d_", "f0d_"))]
        zero = all(float(df[c].abs().max()) == 0.0 for c in cols if df[c].notna().any()) and all(
            float(df[f"chg_{hi}-{lo}"].max()) == 0 for hi, lo in PAIRS)
        log(f"  selftest (R6'): 모든 (시나리오, seed)의 Δ가 정확히 0, 바뀐 지문 0 ({len(cols)}열) -> {'맞음' if zero else '틀림'}")
        if not zero:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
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
