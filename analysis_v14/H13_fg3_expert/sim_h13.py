"""실험 14-H13 test 경로 시뮬레이션 (design.md 6.2절 G2 test 경로, 6.4절 R3, 7장 C2·C3). CPU만 씁니다.

analysis_v14/H9_pair_expert/sim_h9.py를 복사해 군 만드는 부분만 설계 3.2절 세 라벨 재분배로 바꿨습니다(시나리오 17개, 난수 규칙, Δ̄, bootstrap은 그대로).
군의 점수: 게이트 뒤 OOF 점수 G -> center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"]) -> 지문 200개 이상이면 Sinkhorn -> argmax.
  V11(표의 BASE): G = bh.gate(bh.blend(W_BASE))  (sim_h3.py BASE와 같음, R3)
  H13 : G = redistribute3(G_V11, 전문가 E2 OOF z (seed 42), T_e, β 0.5, A1)   (h13lib.redistribute3 = s2_p0_ref.py에서 옮김, T_e = temp3)
  H13s: 같은 식, 전문가 E2 OOF z (seed 142)
  D4T : 같은 식, v4 4B (analysis_v4/oof_v4.npz lora_oof) 세 칸 로짓
  참고(판정 안 함): b0.25·b0.75·b1.0 = H13 전문가 z로 β만 바꾼 군 (β = 0은 V11과 같은지 R2 점검)
A1(G 1순위 ∈ 세 라벨)은 V11 G(2,699행)에서 정합니다. 재분배는 행별 계산이라 2,699행 전체에 한 번 한 뒤 시나리오 행(src)을 뽑습니다(설계 3.2절).
bh는 H1 common._lsm으로 만든 Blend(V11과 같은 ng·4B·deb, 게이트 특화 LR도 V11의 것)입니다.
끝의 '종합' 줄은 h13_eval.py가 쓴 out/v14/H13/h13_eval[_selftest].json(C1·C4·C5·C6)을 읽어 기각 규칙을 모두 적고, C2·C3과 종합을 같은 파일에 덧붙입니다.
이 PC(WSL)에서는 R3이 서버와 어긋나는 것이 알려져 있어 표시만 하고 계속합니다(판정은 서버 값, 설계 6.3절).
H1 common.py·h1lib.py는 import만, analysis_v11/H6_gamma_nc/gamma_cell.py는 읽어서 exec만 합니다.

사용: $PY -I -W ignore analysis_v14/H13_fg3_expert/sim_h13.py [--selftest]
      옵션: --R 20 (반복 수), --scen m6,m3 (일부 시나리오만, 점검용), --csv out/v14/H13/sim_runs.csv
      --selftest: H13·H13s 전문가 자리에 v9 4B 세 칸 로짓(analysis_v10/oof_v10.npz lora_logits) (가짜 입력)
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
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE.parent.parent / "analysis_v11/H1_assign"))
from common import (CLUSTER_DISTANCE, K, ROOT, SINKHORN, SINKHORN_MIN_ROWS, _lsm, bas, base_lp,  # noqa: E402
                    fast_clusters, load_oof, sinkhorn_balance)
from h1lib import DEB_PATHS, W_BASE, Blend, fmt, load_base, load_deb  # noqa: E402
sys.path.insert(0, str(HERE))
from h13lib import BETA, OOF_H13, OOF_H13S, SITE, apply_A1, branch_z3, load_expert, redistribute3, site_line, temp3, y3_of  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--csv", default="")
ap.add_argument("--oof", default=str(OOF_H13))
ap.add_argument("--oof-s", default=str(OOF_H13S))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
if not args.csv:
    args.csv = str(ROOT / ("out/v14/H13/sim_runs_selftest.csv" if args.selftest else "out/v14/H13/sim_runs.csv"))

H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"   # R3: V11 = 이 파일의 ba_BASE (읽기만)
FAIL = "### H13 시뮬레이션 실패"
DONE = "### H13 시뮬레이션 끝"
REF_BETAS = (0.25, 0.75, 1.0)  # 참고 군 (판정 안 함)
JSON_IN = ROOT / ("out/v14/H13/h13_eval_selftest.json" if args.selftest else "out/v14/H13/h13_eval.json")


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
    log(f"== 0. 입력 {el()} | {site_line()}")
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
    # 참고: h13_eval.py·노트북 식 lsm으로 만든 G (float32 로짓이라 _lsm과 1e-6 정도 다름)
    b_nb = Blend(D["ng"], D["lora"], D["deb_v10"], y, D["folds"])
    G_nb = b_nb.gate(b_nb.blend(W_BASE))
    log(f"  참고: h13_eval.py 식 lsm(최댓값 빼고 exp 합의 log)의 G − load_oof() G 최대 절대 차이 {float(np.abs(G_nb - G_v10).max()):.3g}, "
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

    # ------------------------------------------------------------ 군의 G (V11 = 표의 BASE, H13, H13s, D4T, 참고 β 군)
    bh = Blend(D["ng"], D["lora"], load_deb(DEB_PATHS["H4"], D), y, D["folds"], lsm_fn=_lsm)  # V11 기준 DeBERTa = v11-H4
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all()
    Z = {"D4T": branch_z3(v4["lora_oof"])}
    if args.selftest:
        Z["H13"] = branch_z3(D["lora"])
        Z["H13s"] = branch_z3(D["lora"])
        log("  selftest: H13·H13s 전문가 자리 = analysis_v10/oof_v10.npz lora_logits(v9 4B) 세 칸 (가짜 입력)")
    else:
        zz, info = load_expert(args.oof, D["ids"], y, D["fold"], keys=("z",))
        log(f"  H13: {info}")
        zs, info_s = load_expert(args.oof_s, D["ids"], y, D["fold"], keys=("z",))
        log(f"  H13s: {info_s}")
        Z["H13"], Z["H13s"] = zz["z"], zs["z"]
    y3 = y3_of(y)
    TE = {a: temp3(Z[a], y3 >= 0, y3) for a in Z}
    log("  T_e: " + ", ".join(f"{a} {TE[a]}" for a in TE))
    G0 = bh.gate(bh.blend(W_BASE))
    A1 = apply_A1(G0)
    log(f"  A1 (V11 G 1순위 ∈ 세 라벨) {int(A1.sum())}행")
    GS = {"BASE": G0}
    for a in ("H13", "H13s", "D4T"):
        GS[a] = redistribute3(G0, Z[a], TE[a], BETA, A1)
    for bt in REF_BETAS:
        GS[f"b{bt}"] = redistribute3(G0, Z["H13"], TE["H13"], bt, A1)
    r2 = float(np.abs(redistribute3(G0, Z["H13"], TE["H13"], 0.0, A1) - G0).max())
    log(f"  R2 β = 0 재분배 − V11 G 최대 절대 차이 {r2:.2g} (기준 < 1e-9) -> {'맞음' if r2 < 1e-9 else '틀림'} | "
        f"H13·H13s·D4T = redistribute3(V11 G, 세 칸 z, T_e, β {BETA}, A1), 참고 b{REF_BETAS} = H13 z로 β만 바꿈")
    if r2 >= 1e-9:
        log(f"{FAIL}: 재현 점검 R2 어긋남")
        sys.exit(2)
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
            recs.append(rec)
            if group == "P":
                STORE[(name, seed)] = (yy, PROMPT[rows], preds)
            if r1:
                BOOT[name] = {a: boot(yy, PROMPT[rows], preds["BASE"], preds[a]) for a in COMP}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)

    # ------------------------------------------------------------ 3. R3
    log(f"\n== 3. 재현 점검 R3: V11(표의 BASE)의 (시나리오, seed)별 BA vs {H3_CSV} ba_BASE (설계 4.3절, 기준 ≤ 1e-9) {el()}")
    h3 = pd.read_csv(H3_CSV)[["scen", "seed", "ba_BASE"]].rename(columns={"ba_BASE": "h3_BASE"})
    mg = df[["scen", "seed", "ba_BASE"]].merge(h3, on=["scen", "seed"], how="left")
    miss = int(mg.h3_BASE.isna().sum())
    dbs = float((mg.ba_BASE - mg.h3_BASE).abs().max())
    ok3 = miss == 0 and dbs <= 1e-9 and (not FULL or len(mg) == 302)
    known3 = SITE == "wsl" and not ok3  # 이 PC: 게이트 LR BLAS 차이로 알려진 어긋남 (설계 6.3절)
    log(f"  (scen, seed) {len(mg)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 {dbs:.3g} | "
        f"H3에 없는 표본 {miss}개 -> R3 {'맞음' if ok3 else '틀림'}"
        + (" (이 PC 알려진 어긋남: 표시만 하고 계속, 판정은 서버 값)" if known3 else ""))
    if not ok3 and not known3:
        log(f"{FAIL}: 재현 점검 R3 어긋남")
        sys.exit(2)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 4. 평균 BA
    COLS = ["BASE", *COMP]
    log(f"\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = V11 ({fmt(W_BASE)} + G2), "
        f"H13·H13s·D4T·b* = V11 게이트 뒤 G에 세 라벨 재분배 → G2")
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

    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){'' if FULL else ' — 참고용 실행(일부 시나리오 또는 R ≠ 20)'}"
        f"{' — selftest(H13 = v9 4B 가짜 입력)' if args.selftest else ''}{' — 이 PC 참고값(판정은 서버)' if SITE == 'wsl' else ''} {el()}")
    r = RES["H13"]
    c2, c3 = bool(r["dbar"] > 0), bool(r["p7min"] >= -0.003)
    log(f"  C2 G2 test 경로 P 6개 Δ̄ (H13 − V11, m18·m12·m9·m6·m3·mvar 평균 Δ의 같은 가중 평균) {r['dbar']:+.4f} "
        f"({r['dbar']:+.6f}) (기준 > 0) -> {tf(c2)} | Δ̄ bootstrap 2.5 / 97.5 백분위수 "
        f"{np.percentile(r['bd'], 2.5):+.4f} / {np.percentile(r['bd'], 97.5):+.4f}")
    log(f"  C3 G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(H13 − V11)의 최솟값 {r['p7min']:+.4f} ({r['p7min']:+.6f}) (기준 ≥ −0.003) -> "
        f"{tf(c3)} | " + ", ".join(f"{s} {v:+.4f}" for s, v in r["p7"].items()))
    log(f"  (기각 규칙) C2의 Δ̄ < −0.0020 -> {tf(r['dbar'] < -0.0020)}")
    for a in [x for x in COMP if x != "H13"]:
        q = RES[a]
        log(f"  (참고) {a} − V11: P 6개 Δ̄ {q['dbar']:+.4f}, P 7개 최솟값 {q['p7min']:+.4f} | " + ", ".join(f"{s} {v:+.4f}" for s, v in q["p7"].items()))
    log(f"  (참고) β별 P 6개 Δ̄ (H13 z): 0 +0.0000 (R2), " + ", ".join(f"{bt} {RES[f'b{bt}']['dbar']:+.4f}" for bt in REF_BETAS)
        + f", 0.5 {r['dbar']:+.4f}")
    log(f"  재현 점검 R3 {'맞음' if ok3 else '틀림 (이 PC 알려진 어긋남, 표시만)'} (위 3장), R6 맞음 (위 1장), R2 맞음 (위 1장 군 만들기)")
    sim_js = dict(C2=dict(v=r["dbar"], ok=c2, lo=float(np.percentile(r["bd"], 2.5)), hi=float(np.percentile(r["bd"], 97.5))),
                  C3=dict(v=r["p7min"], ok=c3, p7=r["p7"]), R3=bool(ok3), full=FULL,
                  ref={a: dict(dbar=RES[a]["dbar"], p7min=RES[a]["p7min"]) for a in COMP if a != "H13"})
    if JSON_IN.exists():
        e = json.loads(JSON_IN.read_text(encoding="utf-8"))
        rej = dict(d_le0=e["C1"]["v"] <= 0, p_lt70=e["C1"]["p"] < 0.70, d4t_le0=e["C4"]["v"] <= 0, dbar_lt=r["dbar"] < -0.0020)
        allc = e["C1"]["ok"] and c2 and c3 and e["C4"]["ok"] and e["C5"]["ok"] and e["C6"]["ok"]
        log(f"  종합 ({JSON_IN.name}에서 C1·C4·C5·C6): C1 {tf(e['C1']['ok'])} (Δ {e['C1']['v']:+.4f}, P {e['C1']['p']:.3f}, fold {e['C1']['npos']}/5), "
            f"C2 {tf(c2)}, C3 {tf(c3)}, C4 {tf(e['C4']['ok'])} (Δ {e['C4']['v']:+.4f}), C5 {tf(e['C5']['ok'])} (Δ {e['C5']['v']:+.4f}), "
            f"C6 {tf(e['C6']['ok'])} (Δ {e['C6']['v']:+.4f}) | C1~C6 모두 참 {tf(allc)}")
        log(f"  종합 기각 규칙: Δ_SK(H13 − V11) ≤ 0 {tf(rej['d_le0'])} | P(Δ>0) < 0.70 {tf(rej['p_lt70'])} | Δ_SK(H13 − D4T) ≤ 0 {tf(rej['d4t_le0'])} "
            f"| C2 Δ̄ < −0.0020 {tf(rej['dbar_lt'])} | 하나라도 참 {tf(any(rej.values()))} (P0 거짓 여부는 p0_eval.log)")
        e.update(sim_js, all_C=bool(allc), reject=dict(rej, any=bool(any(rej.values()))))
        e["R"]["R3"] = bool(ok3)
        JSON_IN.write_text(json.dumps(e, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        log(f"  C2·C3·종합을 {JSON_IN}에 덧붙임")
    else:
        log(f"  종합: {JSON_IN} 없음 (h13_eval.py를 먼저 돌리세요)")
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
