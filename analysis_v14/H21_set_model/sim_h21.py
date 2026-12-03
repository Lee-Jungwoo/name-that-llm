"""실험 14-H21 test 경로 시뮬레이션 (design.md 5.3 G2 test 경로, 재현 점검 R4, 게이트 재현 R6(sim_h1se와 같음)). torch venv로 실행합니다.

analysis_v14/H1_style_emb/sim_h1se.py를 복사해(import하지 않음) 군만 BASE · SET · IND로 바꿨습니다.
BASE는 sim_h1se.py와 같습니다: G_BASE = bh.gate(bh.blend(W_BASE)) (bh = H1 common._lsm으로 만든 Blend(DeBERTa H4)), 표본마다 G_BASE[src].
SET·IND는 표본마다(설계 5.3): M = h21lib.set_predict(arm, F[src], cl) (cl = merge 적용 뒤 묶음),
G_arm = gate_rows(bh, (1 − w) · B[src] + w · M, src), w = 0.2 (selftest 0). 그다음 모든 군이
center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"]) -> 지문 200개 이상이면 Sinkhorn -> argmax.
시나리오 17개, 난수 규칙 default_rng([crc32(이름), seed]), Δ̄와 그 bootstrap, R4 기준(out/v12/H12/sim_runs.csv), 목표 4쌍은 그대로입니다.
H1 common.py·h1lib.py·h21lib.py는 import만, H6 gamma_cell.py는 읽어서 exec만 합니다.

사용: out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v14/H21_set_model/sim_h21.py
      옵션: --R 20 (반복 수), --scen m6,m3 (일부 시나리오만, 점검용), --csv out/v14/H21/sim_runs.csv,
            --selftest (w = 0: 모든 Δ가 정확히 0인지 확인, 출력 out/v14/H21/selftest/sim_runs.csv)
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "analysis_v11/H1_assign"))
from common import (CLUSTER_DISTANCE, K, ROOT, SINKHORN, SINKHORN_MIN_ROWS, _lsm, bas,  # noqa: E402
                    fast_clusters, load_oof, sinkhorn_balance)
from h1lib import DEB_PATHS, LABELS, W_BASE, Blend, fmt, load_base, load_deb  # noqa: E402
import h21lib as L21  # noqa: E402
from h21lib import W_FIX, gate_rows  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--csv", default=None)
args = ap.parse_args()
SELF = args.selftest
W_RUN = 0.0 if SELF else W_FIX
if args.csv is None:
    args.csv = str(ROOT / ("out/v14/H21/selftest/sim_runs.csv" if SELF else
                           "out/v14/H21/quick/sim_runs.csv" if (args.scen or args.R != 20) else "out/v14/H21/sim_runs.csv"))

REF_CSV = ROOT / "out/v12/H12/sim_runs.csv"   # R4 기준 (design 5.3)
FAIL = "### H21 시뮬레이션 실패"
DONE = "### H21 시뮬레이션 끝"
TARGET = [("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3"), ("glm-5.3", "glm-5.3-flash"),
          ("gemini-3.7-flash", "gemini-3.8-flash")]   # 목표 4쌍 (design 5.1)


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

    # ------------------------------------------------------------ H4 군의 G
    bh = Blend(D["ng"], D["lora"], load_deb(DEB_PATHS["H4"], D), y, D["folds"], lsm_fn=_lsm)
    FE = L21.load_features()
    F = FE["train"]["F"]
    assert (FE["train"]["ids"] == np.asarray(D["ids"]).astype(str)).all() and np.isfinite(F).all(), "피처 행 순서가 OOF와 다릅니다."
    SM = L21.SetModels()
    B = bh.blend(W_BASE)
    GS = {"BASE": bh.gate(B)}
    ARMS = ["BASE", "SET", "IND"]
    COMP = [a for a in ARMS if a != "BASE"]
    r6b = float(np.abs(gate_rows(bh, B, ALL) - GS["BASE"]).max())
    log(f"  gate_rows(B, ALL) − bh.gate(B) 최대 절대 차이 {r6b:.3g} (설계 R6, 정확히 0) -> {'맞음' if r6b == 0 else '틀림'}")
    if r6b != 0:
        log(f"{FAIL}: 재현 점검 R6(gate_rows) 어긋남")
        sys.exit(2)
    CL_ALL = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    for a in COMP:
        GS[a] = gate_rows(bh, (1 - W_RUN) * B + W_RUN * SM.predict(a, F, CL_ALL), ALL)
        log(f"  {a}: 모델 {L21.MODELS} (T {SM.meta['T'][a]}) | 표본마다 M = set_predict({a}, F[src], cl), "
            f"G = gate_rows({1 - W_RUN:.1f} · B[src] + {W_RUN:.1f} · M, src) | 아래 OOF 줄은 train 전체 묶음({len(np.unique(CL_ALL))}개) 값(참고)")
    for a in ARMS:
        log(f"  OOF 게이트 뒤 argmax BA {a} {bas(y, GS[a].argmax(1)):.4f} | 게이트 뒤 + Sinkhorn "
            f"{bas(y, sinkhorn_balance(GS[a], SINKHORN['rho'], SINKHORN['n_iter'], SINKHORN['damping']).argmax(1)):.4f}")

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

    # ------------------------------------------------------------ 2. 본 실행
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
            preds = {"BASE": arm_lp(GS["BASE"][src], cl, G2).argmax(1)}
            for a in COMP:
                M = SM.predict(a, F[src], cl)
                preds[a] = arm_lp(gate_rows(bh, (1 - W_RUN) * B[src] + W_RUN * M, src), cl, G2).argmax(1)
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
            recs.append(rec)
            if group == "P":
                STORE[(name, seed)] = (yy, PROMPT[rows], preds)
            if r1:
                BOOT[name] = {a: boot(yy, PROMPT[rows], preds["BASE"], preds[a]) for a in COMP}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)

    # ------------------------------------------------------------ 3. R4
    log(f"\n== 3. 재현 점검 R4: BASE의 (scen, seed)별 BA vs {REF_CSV.relative_to(ROOT)} BASE 줄(ba_BASE) {el()}")
    ref = pd.read_csv(REF_CSV)[["scen", "seed", "n", "ba_BASE"]].rename(columns={"ba_BASE": "ref_BASE", "n": "ref_n"})
    mg = df[["scen", "seed", "n", "ba_BASE"]].merge(ref, on=["scen", "seed"], how="left")
    miss = int(mg.ref_BASE.isna().sum())
    d4 = float((mg.ba_BASE - mg.ref_BASE).abs().max())
    nn = int((mg.n != mg.ref_n).sum())
    ok4 = miss == 0 and nn == 0 and d4 <= 1e-9 and (not FULL or len(mg) == 302)
    log(f"  (scen, seed) {len(mg)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 {d4:.3g}, 지문 수 다른 표본 {nn}개, "
        f"기준 csv에 없는 표본 {miss}개 (기준 ≤ 1e-9) -> {'맞음' if ok4 else '틀림'}")
    if not ok4:
        log(f"{FAIL}: 재현 점검 R4 어긋남")
        sys.exit(2)
    if SELF:
        dcols = [c for c in df.columns if c.startswith("d_") or c.startswith("chg_")]
        nz = int((df[dcols] != 0).to_numpy().sum())
        log(f"  SELFTEST (w = 0): Δ·바뀐 지문 열 {dcols}에서 0 아닌 값 {nz}개 (기준 0) -> {'통과' if nz == 0 else '어긋남'}")
        if nz:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 4. 평균 BA
    COLS = ["BASE", *COMP]
    log(f"\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = v11 ({fmt(W_BASE)} → 회사 게이트 + G2), "
        f"SET·IND = {1 - W_RUN:.1f} · 블렌드 + {W_RUN:.1f} · M → 회사 게이트 + G2")
    log(f"  {'시나리오':15s} {'':3s} " + " ".join(f"{c:>8s}" for c in COLS))
    for name in ORDER:
        g = agg.get_group(name)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{c}'].mean():8.4f}" for c in COLS))

    # ------------------------------------------------------------ 5. Δ
    log("\n-- 5. 평균 Δ = BA(군) − BA(BASE), 같은 시나리오·seed에서 짝지음. 칸: 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 "
        "| 달라진 지문 (고침/망침) 반복 평균")
    log("        m18·merge_m18_f0.3은 R = 1이라 칸: Δ (프롬프트 단위 paired bootstrap 1,000회 95% 구간, 참고)")
    MEAN_D = {}
    for name in ORDER:
        g = agg.get_group(name)
        cells = []
        for a in COMP:
            dv = g[f"d_{a}"]
            MEAN_D[(name, a)] = dv.mean()
            if name in BOOT:
                lo, hi = BOOT[name][a]
                c = f"{a} {dv.mean():+.4f} ({lo:+.4f}, {hi:+.4f})"
            else:
                c = f"{a} {dv.mean():+.4f} [{dv.min():+.4f}, {dv.max():+.4f}] {np.mean(dv > 0):.2f}"
            c += f" | {g[f'chg_{a}'].mean():6.1f} ({g[f'fix_{a}'].mean():5.1f}/{g[f'brk_{a}'].mean():5.1f})"
            cells.append(c)
        log(f"  {name:15s} [{SCEN[name][0]}] " + " || ".join(cells))

    # ------------------------------------------------------------ 6. 그룹 요약과 판정 입력
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    P7 = P6 + (["imb"] if "imb" in ORDER else [])
    HG = [s for s in ORDER if SCEN[s][0] == "H"]
    SG = [s for s in ORDER if SCEN[s][0] == "S"]
    log(f"\n== 6. 그룹 요약{'' if FULL else ' — 일부 시나리오 또는 R ≠ 20이라 참고용'} {el()}")
    log(f"  P 6개 {P6}, P 7개 {P7}")
    for a in COMP:
        log(f"  [{a}] H(참고): " + ", ".join(f"{s} {MEAN_D[(s, a)]:+.4f}" for s in HG)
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
    for a in COMP:
        per_scen = []
        for s in P6:
            seeds = sorted(k[1] for k in STORE if k[0] == s)
            per_scen.append(np.mean([wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2][a]), W)
                                     - wba(*tabs(*STORE[(s, sd)][:2], STORE[(s, sd)][2]["BASE"]), W) for sd in seeds], axis=0))
        bd = np.mean(per_scen, axis=0) if per_scen else np.full(NB, np.nan)
        dbar = float(np.mean([MEAN_D[(s, a)] for s in P6])) if P6 else np.nan
        p7 = {s: MEAN_D[(s, a)] for s in P7}
        RES[a] = dict(dbar=dbar, p7=p7, p7min=min(p7.values()) if p7 else np.nan, bd=bd)
        log(f"  [{a}] P 6개 Δ̄ {dbar:+.4f} | P 7개 평균 Δ: " + ", ".join(f"{s} {v:+.4f}" for s, v in p7.items())
            + f" (최솟값 {RES[a]['p7min']:+.4f}) | Δ̄ bootstrap(참고) 2.5 / 97.5 백분위수 {np.percentile(bd, 2.5):+.4f} / "
            f"{np.percentile(bd, 97.5):+.4f} (평균 {np.mean(bd):+.4f})")

    # ------------------------------------------------------------ 7. m18 목표 쌍 상호 오답
    if ("m18", 0) in STORE:
        yy, _, preds = STORE[("m18", 0)]
        L2I = {l: i for i, l in enumerate(LABELS)}
        log(f"\n== 7. m18(전체 2,699행, seed 0) 목표 4쌍 상호 오답(A→B + B→A), test 경로 예측 (BASE → IND → SET) {el()}")
        for a, b in TARGET:
            ia, ib = L2I[a], L2I[b]
            cnt = [(int(((yy == ia) & (preds[k] == ib)).sum()), int(((yy == ib) & (preds[k] == ia)).sum()))
                   for k in ("BASE", "IND", "SET")]
            log(f"  {a} · {b}: " + " → ".join(str(x + z) for x, z in cnt) + " (A→B / B→A "
                + " → ".join(f"{x}/{z}" for x, z in cnt) + ")")

    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){'' if FULL and not SELF else ' — 참고용 실행'} {el()}")
    r = RES["SET"]
    log(f"  C2 test 경로 P 6개 Δ̄ (SET − BASE, m18·m12·m9·m6·m3·mvar 평균 Δ의 같은 가중 평균) {r['dbar']:+.4f} "
        f"({r['dbar']:+.6f}) (기준 > 0) -> {tf(r['dbar'] > 0)}")
    log(f"  C3 test 경로 P 7개(+ imb) 시나리오 평균 Δ(SET − BASE)의 최솟값 {r['p7min']:+.4f} ({r['p7min']:+.6f}) "
        f"(기준 ≥ −0.0030) -> {tf(r['p7min'] >= -0.0030)}")
    rl = RES["IND"]
    log(f"  참고 IND − BASE: P 6개 Δ̄ {rl['dbar']:+.4f}, P 7개 최솟값 {rl['p7min']:+.4f}")
    log(f"  (기각 규칙 확인용) C2의 Δ̄ < −0.0020 -> {tf(r['dbar'] < -0.0020)}")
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
