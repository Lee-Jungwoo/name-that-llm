"""실험 14-H7 test 경로 시뮬레이션 (design.md 6장 G2 test 경로, 4.1 R6, 7장 C2·C3). CPU만 씁니다.

analysis_v14/H3_kimi_pool/sim_h3k.py를 복사해 군만 V11(BASE)·C0·C1·M0·M1·Q0로 바꿨습니다(시나리오 17개, 난수 규칙, Δ̄ 정의,
점검은 그대로). 군마다 n-gram 로짓만 다르고 DeBERTa = H4, LoRA = v9로 같습니다. m18 쌍 표는 목표 4쌍.
군의 점수: 게이트 뒤 OOF 점수 G(Blend(ng = 그 군, lora, deb H4), H1 common._lsm) -> center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"])
-> 지문 200개 이상이면 Sinkhorn -> argmax.
판 효과 Δ = ½[(M0 − C0) + (M1 − C1)] (반복마다 같은 표본에서 계산). Δ̄ = P 6개 시나리오 평균 판 효과 Δ의 평균, P7 최솟값 = P 7개 중 최솟값.
R6: BASE(V11)의 (시나리오, seed)별 BA = out/v12/H3/sim_runs.csv의 ba_BASE (≤ 1e-9).
추가 점검(v12-H9 sim_h9.py와 같음): h1lib 게이트 = H1 load_oof() 게이트 (≤ 1e-9), v10 G + G2 / BASE = out/v11/H6/sim_runs.csv (≤ 1e-9).
H1 common.py·h1lib.py는 import만, H6 gamma_cell.py는 읽어서 exec만 합니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H7_matched_pool/sim_h7.py [--dir out/v14/H7] [--selftest]
      옵션: --R 20 (반복 수), --scen m6,m3 (일부 시나리오만, 점검용), --csv out/v14/H7/sim_runs.csv
      --selftest: M0 = Q0 = C0, M1 = C1 (모든 판 효과 Δ가 정확히 0이어야 함), csv는 out/v14/H7/selftest/sim_runs.csv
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
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE.parents[1] / "analysis_v11/H1_assign"))
from common import (CLUSTER_DISTANCE, K, ROOT, SINKHORN, SINKHORN_MIN_ROWS, _lsm, bas, base_lp,  # noqa: E402
                    fast_clusters, load_oof, sinkhorn_balance)
from h1lib import DEB_PATHS, W_BASE, Blend, fmt, load_base, load_deb  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--csv", default=None)
ap.add_argument("--dir", default=str(ROOT / "out/v14/H7"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()

H6_CSV = ROOT / "out/v11/H6/sim_runs.csv"
FAIL = "### H7 시뮬레이션 실패"
DONE = "### H7 시뮬레이션 끝"
H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"
D3DIR = Path(args.dir)
if args.csv is None:
    args.csv = str(D3DIR / ("selftest/sim_runs.csv" if args.selftest else "sim_runs.csv"))
NG_PATHS = {"C0": ROOT / "out/pool/ngram_oof_n5000_bal.npz", "C1": ROOT / "out/v11_H3/A1/ngram_oof_n5000_bal.npz",
            "M0": D3DIR / "M0/ngram_oof_n5000_bal.npz", "M1": D3DIR / "M1/ngram_oof_n5000_bal.npz", "Q0": D3DIR / "Q0/ngram_oof_n5000_bal.npz"}
NEW = ("M0", "M1", "Q0")
SELF_OF = {"M0": "C0", "M1": "C1", "Q0": "C0"}
TPAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3"),
          ("claude-fable-5", "glm-5.3-flash")]  # 설계 목표 4쌍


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
    log(f"== 0. 입력 {el()}")
    G_v10, y, train = load_oof()
    TEXT = train.text.values
    PROMPT = train.prompt_id.values
    N = len(y)
    ALL = np.arange(N)
    D = load_base()
    assert (D["y"] == y).all() and (D["ids"] == train.id.values).all()
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개 | γ = G2 (n_c 2 / 6 / 18: "
        + " / ".join(f"{G2(n):.3f}" for n in (2, 6, 18)) + ")")

    # ------------------------------------------------------------ 1. 추가 점검 (v12-H9 R6): 옮겨 쓴 게이트로 만든 v10 G == load_oof()의 G
    log(f"\n== 1. 추가 점검 (v12-H9 sim R6과 같음): h1lib 게이트 = H1 load_oof() 게이트 {el()}")
    # 참고: h4_eval.py·노트북 식 lsm으로 만든 G (float32 로짓이라 _lsm과 1e-6 정도 다름)
    b_nb = Blend(D["ng"], D["lora"], D["deb_v10"], y, D["folds"])
    G_nb = b_nb.gate(b_nb.blend(W_BASE))
    log(f"  참고: h4_eval.py 식 lsm(최댓값 빼고 exp 합의 log)의 G − load_oof() G 최대 절대 차이 {float(np.abs(G_nb - G_v10).max()):.3g}, "
        f"argmax가 다른 지문 {int((G_nb.argmax(1) != G_v10.argmax(1)).sum())}개, 게이트 뒤 BA {bas(y, G_nb.argmax(1)):.4f}")
    log("  -> 시뮬레이션의 G는 모두 load_oof()와 같은 _lsm(logsumexp)으로 만듭니다(H6 sim_runs.csv의 G와 같은 식). "
        "아래 점검은 같은 _lsm에서 게이트 함수를 비교합니다.")
    b10 = Blend(D["ng"], D["lora"], D["deb_v10"], y, D["folds"], lsm_fn=_lsm)
    G_mine = b10.gate(b10.blend(W_BASE))
    r6 = float(np.abs(G_mine - G_v10).max())
    ok6 = r6 <= 1e-9
    log(f"  h1lib 게이트(v10 DeBERTa, {fmt(W_BASE)})의 G − H1 load_oof()의 G 최대 절대 차이 {r6:.3g} (기준 ≤ 1e-9) -> "
        f"{'맞음' if ok6 else '틀림'} | 게이트 뒤 argmax BA {bas(y, G_mine.argmax(1)):.4f} / {bas(y, G_v10.argmax(1)):.4f}")
    if not ok6:
        log(f"{FAIL}: 추가 점검 (게이트) 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 군의 G (BASE = V11, C0, C1, M0, M1, Q0; n-gram만 다름)
    from h1lib import LABELS as HL  # noqa: E402
    TPI = [(HL.index(a), HL.index(b)) for a, b in TPAIRS]
    deb = load_deb(DEB_PATHS["H4"], D)
    log(f"  DeBERTa (모든 군): {DEB_PATHS['H4']} | V11(BASE) n-gram: analysis_v10/oof_v10.npz ng_logits")
    NG = {"BASE": D["ng"]}
    for a in ("C0", "C1"):
        NG[a] = np.load(NG_PATHS[a])["oof_ng"]
        log(f"  {a} n-gram: {NG_PATHS[a]} (읽기만)")
    if args.selftest:
        log("  selftest: M0 = Q0 = C0, M1 = C1 (모든 판 효과 Δ가 정확히 0이어야 함)")
        for a in NEW:
            NG[a] = NG[SELF_OF[a]].copy()
    else:
        for a in NEW:
            p = NG_PATHS[a]
            if not p.exists():
                log(f"{FAIL}: 입력 없음 {p}")
                sys.exit(2)
            NG[a] = np.load(p)["oof_ng"]
            log(f"  {a} n-gram: {p} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))}")
    GS = {}
    for a, s in NG.items():
        assert s.shape == (N, K) and np.isfinite(s).all(), a
        bh = Blend(s, D["lora"], deb, y, D["folds"], lsm_fn=_lsm)
        GS[a] = bh.gate(bh.blend(W_BASE))
    ARMS = list(GS)
    COMP = [a for a in ARMS if a != "BASE"]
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

    def boot_eff(yy, pr, preds, n=1000, seed=0):
        """boot()와 같은 표본으로 판 효과 Δ = ½[(M0 − C0) + (M1 − C1)]의 95% 구간."""
        rng = np.random.default_rng(seed)
        ups = np.unique(pr)
        rws = {u: np.where(pr == u)[0] for u in ups}
        dd = []
        for _ in range(n):
            idx = np.concatenate([rws[u] for u in rng.choice(ups, len(ups))])
            b_ = {a: bas(yy[idx], preds[a][idx]) for a in ("C0", "C1", "M0", "M1")}
            dd.append(0.5 * ((b_["M0"] - b_["C0"]) + (b_["M1"] - b_["C1"])))
        return np.percentile(dd, 2.5), np.percentile(dd, 97.5)

    # ------------------------------------------------------------ 2. 본 실행 (추가 점검용 v10 열도 같은 표본에서 계산)
    def effd(d):
        """판 효과 Δ = ½[(M0 − C0) + (M1 − C1)] (d: 군 -> 값)."""
        return 0.5 * ((d["M0"] - d["C0"]) + (d["M1"] - d["C1"]))

    log(f"\n== 2. 시나리오 × 군 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18·merge_m18_f0.3은 R = 1) {el()}")
    recs, BOOT, STORE, MUT = [], {}, {}, {}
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
            ba_ = {a: rec[f"ba_{a}"] for a in COMP}
            rec["d_eff"] = effd(ba_)
            rec["d_M0_C0"] = ba_["M0"] - ba_["C0"]
            rec["d_M1_C1"] = ba_["M1"] - ba_["C1"]
            rec["d_M0_Q0"] = ba_["M0"] - ba_["Q0"]
            rec["d_Q0_C0"] = ba_["Q0"] - ba_["C0"]
            rec["noise"] = 0.5 * (abs(ba_["C1"] - ba_["C0"]) + abs(ba_["M1"] - ba_["M0"]))
            for a in ARMS:  # 목표 4쌍 상호 오답 합
                rec[f"mut4_{a}"] = int(sum(((yy == ia) & (preds[a] == ib)).sum() + ((yy == ib) & (preds[a] == ia)).sum() for ia, ib in TPI))
            for a, b in (("M0", "C0"), ("M1", "C1"), ("M0", "Q0")):
                ch = preds[a] != preds[b]
                rec[f"chg_{a}_{b}"] = int(ch.sum())
                rec[f"fix_{a}_{b}"] = int((ch & (preds[a] == yy)).sum())
                rec[f"brk_{a}_{b}"] = int((ch & (preds[b] == yy)).sum())
            recs.append(rec)
            if group == "P":
                STORE[(name, seed)] = (yy, PROMPT[rows], preds)
            if r1:
                BOOT[name] = boot_eff(yy, PROMPT[rows], preds)
            if name == "m18":
                MUT = {(a, j): (int(((yy == ia) & (preds[a] == ib)).sum()), int(((yy == ib) & (preds[a] == ia)).sum()),
                                float((preds[a][yy == ia] == ia).mean()), float((preds[a][yy == ib] == ib).mean()))
                       for a in ARMS for j, (ia, ib) in enumerate(TPI)}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)

    # ------------------------------------------------------------ 3. 점검
    log(f"\n== 3. 추가 점검 (v12-H9 sim R5와 같음): v10 G(H1 load_oof()) + G2 / BASE(H1 base_lp) vs {H6_CSV} (ba_G2, ba_BASE) {el()}")
    h6 = pd.read_csv(H6_CSV)[["scen", "seed", "ba_G2", "ba_BASE"]].rename(columns={"ba_G2": "h6_G2", "ba_BASE": "h6_BASE"})
    mg = df[["scen", "seed", "ba_v10_G2", "ba_v10_BASE"]].merge(h6, on=["scen", "seed"], how="left")
    miss = int(mg.h6_G2.isna().sum())
    dg2 = float((mg.ba_v10_G2 - mg.h6_G2).abs().max())
    dbs = float((mg.ba_v10_BASE - mg.h6_BASE).abs().max())
    ok5 = miss == 0 and dg2 <= 1e-9 and dbs <= 1e-9 and (not FULL or len(mg) == 302)
    log(f"  (scen, seed) {len(mg)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 G2 {dg2:.3g}, BASE {dbs:.3g} | "
        f"H6에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if ok5 else '틀림'}")
    if not ok5:
        log(f"{FAIL}: 추가 점검 (H6 sim_runs) 어긋남")
        sys.exit(2)
    log(f"\n== 3b. 재현 점검 R6: BASE(V11)의 (시나리오, seed)별 BA vs {H3_CSV} ba_BASE {el()}")
    h3 = pd.read_csv(H3_CSV)[["scen", "seed", "ba_BASE"]].rename(columns={"ba_BASE": "h3_BASE"})
    m3 = df[["scen", "seed", "ba_BASE"]].merge(h3, on=["scen", "seed"], how="left")
    miss3 = int(m3.h3_BASE.isna().sum())
    d3 = float((m3.ba_BASE - m3.h3_BASE).abs().max())
    ok3 = miss3 == 0 and d3 <= 1e-9 and (not FULL or len(m3) == 302)
    log(f"  (scen, seed) {len(m3)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 {d3:.3g} | H3에 없는 표본 {miss3}개 (기준 ≤ 1e-9) -> "
        f"R6 {'맞음' if ok3 else '틀림'}")
    if not ok3:
        log(f"{FAIL}: 재현 점검 R6 어긋남")
        sys.exit(2)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 4. 평균 BA
    COLS = ["BASE", *COMP]
    log(f"\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = V11 ({fmt(W_BASE)} + G2, 커널 n-gram), "
        f"C0·C1·M0·M1·Q0 = n-gram만 바꾼 같은 블렌드 → 게이트 + G2 | 참고: v10 G + G2 열")
    log(f"  {'시나리오':15s} {'':3s} " + " ".join(f"{c:>8s}" for c in COLS) + f" {'v10_G2':>8s}")
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{c}'].mean():8.4f}" for c in COLS) + f" {g.ba_v10_G2.mean():8.4f}")

    # ------------------------------------------------------------ 5. 판 효과
    log("\n-- 5. 시나리오별 판 효과 Δ = ½[(M0 − C0) + (M1 − C1)] (같은 시나리오·seed에서 짝지음). 칸: 평균 [반복 최소, 최대] Δ>0 반복 비율 "
        "| M0 − C0 | M1 − C1 | M0 − Q0 | Q0 − C0 | 시드 잡음 ½[|C1 − C0| + |M1 − M0|] | M0 − V11 | 달라진 지문 C0→M0 (고침/망침), C1→M1, Q0→M0")
    log("        m18·merge_m18_f0.3은 R = 1이라 판 효과 칸: Δ (프롬프트 단위 paired bootstrap 1,000회 95% 구간, 참고)")
    MEAN_D = {}
    for name in ORDER:
        g = agg.get_group(name)
        dv = g["d_eff"]
        for c in ("d_eff", "d_M0_C0", "d_M1_C1", "d_M0_Q0", "d_Q0_C0", "noise", "d_M0"):
            MEAN_D[(name, c)] = g[c].mean()
        if name in BOOT:
            lo, hi = BOOT[name]
            c0 = f"{dv.mean():+.4f} ({lo:+.4f}, {hi:+.4f})"
        else:
            c0 = f"{dv.mean():+.4f} [{dv.min():+.4f}, {dv.max():+.4f}] {np.mean(dv > 0):.2f}"
        log(f"  {name:15s} [{SCEN[name][0]}] {c0} | {g.d_M0_C0.mean():+.4f} | {g.d_M1_C1.mean():+.4f} | {g.d_M0_Q0.mean():+.4f} | {g.d_Q0_C0.mean():+.4f} | "
            f"{g.noise.mean():.4f} | {g.d_M0.mean():+.4f} | {g.chg_M0_C0.mean():.1f} ({g.fix_M0_C0.mean():.1f}/{g.brk_M0_C0.mean():.1f}), "
            f"{g.chg_M1_C1.mean():.1f} ({g.fix_M1_C1.mean():.1f}/{g.brk_M1_C1.mean():.1f}), {g.chg_M0_Q0.mean():.1f} ({g.fix_M0_Q0.mean():.1f}/{g.brk_M0_Q0.mean():.1f})")

    # ------------------------------------------------------------ 6. 그룹 요약과 판정 입력
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    HG = [s for s in ORDER if SCEN[s][0] == "H"]
    SG = [s for s in ORDER if SCEN[s][0] == "S"]
    log(f"\n== 6. 그룹 요약{'' if FULL else ' — 일부 시나리오 또는 R ≠ 20이라 참고용'} {el()}")
    log(f"  P 6개 {P6}, P 7개 {P7}")
    log(f"  [판 효과] H(참고): " + ", ".join(f"{s} {MEAN_D[(s, 'd_eff')]:+.4f}" for s in HG)
        + (f" | 최솟값 {min(MEAN_D[(s, 'd_eff')] for s in HG):+.4f}" if HG else ""))
    log(f"  [판 효과] S(참고): " + ", ".join(f"{s} {MEAN_D[(s, 'd_eff')]:+.4f}" for s in SG))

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

    def wba_arm(s, sd, arm):
        yy, pr, preds = STORE[(s, sd)]
        return wba(*tabs(yy, pr, preds[arm]), W)

    COMBOS = {"eff": "판 효과 ½[(M0 − C0) + (M1 − C1)]", "M0_C0": "M0 − C0", "M1_C1": "M1 − C1", "M0_Q0": "M0 − Q0 (기제 몫)",
              "Q0_C0": "Q0 − C0 (정제 + NIM 몫)", "M0": "M0 − V11", "C0": "C0 − V11"}
    RES = {}
    for c, nm in COMBOS.items():
        col = {"eff": "d_eff", "M0_C0": "d_M0_C0", "M1_C1": "d_M1_C1", "M0_Q0": "d_M0_Q0", "Q0_C0": "d_Q0_C0", "M0": "d_M0", "C0": "d_C0"}[c]
        per_scen = []
        for s in P6:
            seeds = sorted(k[1] for k in STORE if k[0] == s)
            vals = []
            for sd in seeds:
                A = {a: wba_arm(s, sd, a) for a in ARMS}
                if c == "eff":
                    vals.append(0.5 * ((A["M0"] - A["C0"]) + (A["M1"] - A["C1"])))
                elif c in ("M0", "C0"):
                    vals.append(A[c] - A["BASE"])
                else:
                    hi_, lo_ = c.split("_")
                    vals.append(A[hi_] - A[lo_])
            per_scen.append(np.mean(vals, axis=0))
        bd = np.mean(per_scen, axis=0) if per_scen else np.full(NB, np.nan)
        means = {s: float(agg.get_group(s)[col].mean()) for s in P7}
        dbar = float(np.mean([means[s] for s in P6])) if P6 else np.nan
        p7 = {s: means[s] for s in P7}
        RES[c] = dict(dbar=dbar, p7=p7, p7min=min(p7.values()) if p7 else np.nan, bd=bd)
        log(f"  [{nm}] P 6개 Δ̄ {dbar:+.4f} | P 7개 평균 Δ: " + ", ".join(f"{s} {v:+.4f}" for s, v in p7.items())
            + f" (최솟값 {RES[c]['p7min']:+.4f}) | Δ̄ bootstrap(참고) 2.5 / 97.5 백분위수 {np.percentile(bd, 2.5):+.4f} / "
            f"{np.percentile(bd, 97.5):+.4f} (평균 {np.mean(bd):+.4f}, P(Δ̄>0) {np.mean(bd > 0):.3f})")
    nz = float(np.mean([MEAN_D[(s, "noise")] for s in P6])) if P6 else np.nan
    log(f"  시드 잡음 ½[|C1 − C0| + |M1 − M0|]의 P 6개 시나리오 평균 {nz:.4f}")

    log(f"\n-- 7. m18 test 경로 목표 4쌍 (상호 오답 = A→B + B→A, recall)")
    MT4 = {}
    if MUT:
        for j, (pa_, pb_) in enumerate(TPAIRS):
            log(f"  [{pa_} · {pb_}]")
            for a in ARMS:
                ab, ba_ = MUT[(a, j)][0], MUT[(a, j)][1]
                log(f"    {'V11' if a == 'BASE' else a:4s} | 상호 오답 {ab + ba_} ({ab} + {ba_}) | recall {pa_} {MUT[(a, j)][2]:.3f} | recall {pb_} {MUT[(a, j)][3]:.3f}")
            mt = {a: MUT[(a, j)][0] + MUT[(a, j)][1] for a in COMP}
            log(f"    판 효과 Δ 상호 오답 {effd(mt):+.1f} (M0 − C0 {mt['M0'] - mt['C0']:+d}, M1 − C1 {mt['M1'] - mt['C1']:+d}, M0 − Q0 {mt['M0'] - mt['Q0']:+d}) | "
                f"recall {pa_} {effd({a: MUT[(a, j)][2] for a in COMP}):+.4f} | recall {pb_} {effd({a: MUT[(a, j)][3] for a in COMP}):+.4f}")
        MT4 = {a: sum(MUT[(a, j)][0] + MUT[(a, j)][1] for j in range(len(TPAIRS))) for a in ARMS}
        log(f"  목표 4쌍 상호 오답 합: " + ", ".join(f"{'V11' if a == 'BASE' else a} {MT4[a]}" for a in ARMS)
            + f" | 판 효과 Δ {effd(MT4):+.1f} (M0 − C0 {MT4['M0'] - MT4['C0']:+d}, M1 − C1 {MT4['M1'] - MT4['C1']:+d}, M0 − Q0 {MT4['M0'] - MT4['Q0']:+d})")

    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){'' if FULL and not args.selftest else ' — 참고용 실행'} {el()}")
    r = RES["eff"]
    log(f"  C2 G2 test 경로 P 6개 Δ̄ (판 효과, m18·m12·m9·m6·m3·mvar 시나리오 평균 판 효과 Δ의 평균) {r['dbar']:+.4f} "
        f"({r['dbar']:+.6f}) (기준 > 0) -> {tf(r['dbar'] > 0)} | Δ̄ bootstrap 2.5 / 97.5 백분위수 {np.percentile(r['bd'], 2.5):+.4f} / "
        f"{np.percentile(r['bd'], 97.5):+.4f}")
    log(f"  C3 G2 test 경로 P 7개(+ imb) 시나리오 평균 판 효과 Δ의 최솟값 {r['p7min']:+.4f} ({r['p7min']:+.6f}) (기준 ≥ −0.0030) -> "
        f"{tf(r['p7min'] >= -0.0030)} | " + ", ".join(f"{s_} {v:+.4f}" for s_, v in r["p7"].items()))
    log(f"  (기각 규칙) C2의 Δ̄ < −0.0020 -> {tf(r['dbar'] < -0.0020)}")
    for c in ("M0_C0", "M1_C1", "M0_Q0", "Q0_C0", "M0"):
        q = RES[c]
        log(f"  (참고) {COMBOS[c]}: P 6개 Δ̄ {q['dbar']:+.4f}, P 7개 최솟값 {q['p7min']:+.4f} | Δ̄ bootstrap 2.5 / 97.5 {np.percentile(q['bd'], 2.5):+.4f} / "
            f"{np.percentile(q['bd'], 97.5):+.4f}")
    if MUT:
        for j, (pa_, pb_) in enumerate(TPAIRS):
            mt = {a: MUT[(a, j)][0] + MUT[(a, j)][1] for a in ARMS}
            log(f"  (꼭 보고) m18 {pa_} · {pb_} 상호 오답: V11 {mt['BASE']}, C0 {mt['C0']}, C1 {mt['C1']}, M0 {mt['M0']}, M1 {mt['M1']}, Q0 {mt['Q0']} | "
                f"판 효과 Δ {effd(mt):+.1f} | M0 − Q0 {mt['M0'] - mt['Q0']:+d}")
        log(f"  (꼭 보고) m18 목표 4쌍 상호 오답 합: V11 {MT4['BASE']}, C0 {MT4['C0']}, C1 {MT4['C1']}, M0 {MT4['M0']}, M1 {MT4['M1']}, Q0 {MT4['Q0']} | "
            f"판 효과 Δ {effd(MT4):+.1f} | M0 − Q0 {MT4['M0'] - MT4['Q0']:+d}")
    if args.selftest:
        cols = ["d_eff", "d_M0_C0", "d_M1_C1", "d_M0_Q0", "d_Q0_C0", "chg_M0_C0", "chg_M1_C1", "chg_M0_Q0"]
        zero = all(float(df[c].abs().max()) == 0.0 for c in cols) and all(float(np.abs(RES[c]["bd"]).max()) == 0.0 for c in ("eff", "M0_C0", "M1_C1", "M0_Q0", "Q0_C0"))
        zero &= bool((df.mut4_M0 == df.mut4_C0).all() and (df.mut4_Q0 == df.mut4_C0).all() and (df.mut4_M1 == df.mut4_C1).all())
        zero &= all(r_[0] == 0 and r_[1] == 0 for r_ in BOOT.values())
        log(f"  selftest: 모든 (시나리오, seed)의 판 효과 Δ·M0 − C0·M1 − C1·M0 − Q0·Q0 − C0, 바뀐 지문, 4쌍 상호 오답, Δ̄ bootstrap이 정확히 0 -> {'맞음' if zero else '틀림'}")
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
