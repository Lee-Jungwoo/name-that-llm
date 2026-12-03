"""실험 14-H22 test 경로 시뮬레이션 (design.md 5.3절 G2 test 경로, 5.5절 R2·R3·R5, 7장 C2·C3). CPU만 씁니다.

analysis_v14/H10_pair_ngram/sim_h10.py를 복사해 군 만드는 부분만 바꿨습니다(시나리오 17개, 난수 규칙, Δ̄, bootstrap은 그대로. 원본은 고치지 않음).
군의 점수: 슬롯 점수 -> center_by_cluster_gamma(·, cl, GAMMA_FNS["G2"]) -> 지문 200개 이상이면 Sinkhorn -> argmax.
  V11(표의 BASE): G[src], G = bh.gate(bh.blend(W_BASE))  (sim_h3.py BASE와 같음, R3)
  D4P : redistribute_nested(G, v4 4B 로짓 a − b, H19 C4 nested T, β 0.5)[src]  (행별 계산이라 2,699행에 한 번, H19와 같음)
  H22 : **표본마다** (설계 4.2절) 슬롯 G[src]의 1·2순위가 쌍 p인 슬롯 중 같은 묶음(표본의 fast_clusters 0.9, merge 적용 뒤)에
        src가 다른 짝 상대가 있는 슬롯 X_p에서 z_i = 짝 상대들의 c_p(src_i, src_j) 평균 -> X_p 슬롯만 d′ = 0.5·d + 0.5·z/T_{p, fold(src_i)}
        (T는 OOF m18에서 정한 nested T, h22lib). 그래서 같은 행도 표본마다 z가 다릅니다.
  H22s: H22와 같고 학습 seed 142 (산출이 있을 때만)
  참고(판정 안 함): H22_fullT, H22_S1H, H22_b0.25·b0.75·b1.0, D4P_X, H22_sign (h22_eval.py와 같은 정의)
점검: R2 (표본마다 β = 0이면 슬롯 점수 = G[src]), R3 (V11 = out/v12/H3/sim_runs.csv BASE), R5 (시나리오별 X 평균 = s2_ref.log 3장,
      전체 실행이면 표본에서 나온 (src_i, src_j, 쌍) 합집합 = needed_pairs.parquet), R6 (필요한 c가 모두 있음).
bh는 H1 common._lsm으로 만든 Blend(V11과 같은 ng·4B·deb, 게이트 특화 LR도 V11의 것)입니다.
끝의 '종합' 줄은 h22_eval.py가 쓴 out/v14/H22/h22_eval[_selftest].json(C1·C4·C5·C6)을 읽어 기각 규칙을 모두 적습니다.
H1 common.py·h1lib.py는 import만, analysis_v11/H6_gamma_nc/gamma_cell.py는 읽어서 exec만 합니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H22_pair_xenc/sim_h22.py [--selftest]
      옵션: --R 20 (반복 수), --scen m18,m6,m3 (일부 시나리오만: P0 보고용), --csv out/v14/H22/sim_runs.csv,
            --scores out/v14/H22/s42/xenc_scores_s42.parquet, --scores_s out/v14/H22/s142/xenc_scores_s142.parquet
      --selftest: 교차 인코더 s 자리에 가짜 s(i, j) = d_i − d_j (d = v9 4B 로짓 a − b)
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
from h22lib import (BETA, NAMES, ab, top2, NEEDED, SCORES, XScores, d4p_T_table, d4p_lists, fake_scores, inference_pairs, need_keys,  # noqa: E402
                    nested_T, partner_struct, redistribute_nested, redistribute_slots, sign_scores, v4_zx, zvals)

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--csv", default="")
ap.add_argument("--scores", default=str(SCORES[42]))
ap.add_argument("--scores_s", default=str(SCORES[142]))
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--json_in", default="", help="h22_eval.py가 쓴 JSON 경로(기본: out/v14/H22/h22_eval[_selftest].json). H51용 선택 인자")
args = ap.parse_args()
if not args.csv:
    args.csv = str(ROOT / ("out/v14/H22/sim_runs_selftest.csv" if args.selftest else "out/v14/H22/sim_runs.csv"))

H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"   # R3: V11 = 이 파일의 ba_BASE (읽기만)
FAIL = "### H22 시뮬레이션 실패"
DONE = "### H22 시뮬레이션 끝"
REF_BETAS = (0.25, 0.75, 1.0)  # 참고 군 (판정 안 함)
JSON_IN = ROOT / ("out/v14/H22/h22_eval_selftest.json" if args.selftest else "out/v14/H22/h22_eval.json")
if args.json_in:
    JSON_IN = Path(args.json_in).resolve()
R5_X = {"m18": 393.0, "m6": 52.2, "m3": 11.6}  # 설계 2.4절 (s2_ref.log 3장)
SCEN_COUNTS = ROOT / "out/v14/H22/s2/s2_scen_counts.csv"  # S2가 만든 표본별 A·X 수 (읽기만)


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

    # ------------------------------------------------------------ 1. 게이트 재현: 옮겨 쓴 게이트로 만든 v10 G == load_oof()의 G
    log(f"\n== 1. 게이트 재현 점검 (H10 sim과 같음) {el()}")
    # 참고: h22_eval.py·노트북 식 lsm으로 만든 G (float32 로짓이라 _lsm과 1e-6 정도 다름)
    b_nb = Blend(D["ng"], D["lora"], D["deb_v10"], y, D["folds"])
    G_nb = b_nb.gate(b_nb.blend(W_BASE))
    log(f"  참고: h22_eval.py 식 lsm(최댓값 빼고 exp 합의 log)의 G − load_oof() G 최대 절대 차이 {float(np.abs(G_nb - G_v10).max()):.3g}, "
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
        log(f"{FAIL}: 게이트 재현 점검 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 군 (V11 = 표의 BASE, D4P는 행별, H22 계열은 표본마다 z)
    bh = Blend(D["ng"], D["lora"], load_deb(DEB_PATHS["H4"], D), y, D["folds"], lsm_fn=_lsm)  # V11 기준 DeBERTa = v11-H4
    v4f = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4f["y"] == y).all()
    v4 = v4f["lora_oof"]
    fold = D["fold"]
    G0 = bh.gate(bh.blend(W_BASE))
    XS = {}
    if args.selftest:
        fk = fake_scores(D["lora"], inference_pairs(PROMPT, y))
        XS["H22"], XS["H22s"], XS["H22_S1H"] = XScores(fk, "s"), XScores(fk, "s"), XScores(fk, "s_s1h")
        log(f"  selftest: 교차 인코더 s 자리 = 가짜 s(i, j) = d_i − d_j (d = v9 4B 로짓 a − b), 순서쌍 {len(fk):,}개")
    else:
        df_s = pd.read_parquet(args.scores)
        assert (df_s.id_i.astype(str).values == train.id.astype(str).values[df_s.i.values]).all()
        XS["H22"], XS["H22_S1H"] = XScores(df_s, "s"), XScores(df_s, "s_s1h")
        log(f"  H22: {args.scores} ({len(df_s):,}행)")
        if Path(args.scores_s).exists():
            df_ss = pd.read_parquet(args.scores_s)
            assert (df_ss.id_i.astype(str).values == train.id.astype(str).values[df_ss.i.values]).all()
            XS["H22s"] = XScores(df_ss, "s")
            log(f"  H22s: {args.scores_s} ({len(df_ss):,}행)")
        else:
            log(f"  H22s: {args.scores_s} 없음 -> H22s 군 없이")
    XS["H22_sign"] = sign_scores(XS["H22"])
    # T: OOF m18 (2,699행, 묶음 = train 전체 fast_clusters)에서 nested·전체 (h22_eval.py와 같은 계산)
    cl18 = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    st18, _ = partner_struct(G0, cl18, ALL)
    TN, TF = {}, {}
    for a in XS:
        TN[a], TF[a] = nested_T(zvals(st18, XS[a]), fold, y)
    lists4 = d4p_lists(G0, v4, y, fold, lambda g: sinkhorn_balance(g, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"]))
    T4 = d4p_T_table(lists4)
    log("  T_(p,k) nested / 전체: " + " | ".join(f"{a} " + ", ".join(f"{n} {TN[a][n]}/{TF[a][n]}" for n in NAMES) for a in XS)
        + " | D4P " + ", ".join(f"{n} {T4[n]}" for n in NAMES))
    if JSON_IN.exists():
        e = json.loads(JSON_IN.read_text(encoding="utf-8"))
        same = e.get("T_nested", {}).get("H22") == TN["H22"] and e.get("T_D4P") == T4
        log(f"  T가 {JSON_IN.name}(h22_eval.py)과 같음: {same}")
    GROW = {"BASE": G0, "D4P": redistribute_nested(G0, v4, fold, lists4, BETA)}   # 행별 군 (src로 뽑음)
    XARMS = {}                                                                   # 표본별 군: (점수 사전 이름, T, β, 종류)
    for a in [x for x in ("H22", "H22s") if x in XS]:
        XARMS[a] = (a, "n", BETA)
    XARMS["H22_fullT"] = ("H22", "f", BETA)
    XARMS["H22_S1H"] = ("H22_S1H", "n", BETA)
    for bt in REF_BETAS:
        XARMS[f"H22_b{bt}"] = ("H22", "n", bt)
    XARMS["D4P_X"] = ("v4", "d4p", BETA)
    XARMS["H22_sign"] = ("H22_sign", "n", BETA)
    ARMS = ["BASE", "H22", "D4P"] + [a for a in XARMS if a != "H22"]
    COMP = [a for a in ARMS if a != "BASE"]
    log(f"  군: {ARMS}")

    def slot_scores(src, cl):
        """표본 하나의 군별 슬롯 점수와 X 수. R2(β = 0)와 R6(필요한 c)을 여기서 확인합니다."""
        Gs = G0[src]
        st, _ = partner_struct(Gs, cl, src)
        sf = fold[src]
        out = {a: GROW[a][src] for a in GROW}
        zc = {}
        for a, (key, tk, bt) in XARMS.items():
            if key == "v4":
                zx = v4_zx(st, v4)
                out[a] = redistribute_slots(Gs, zx, T4, bt, sf)
                continue
            if key not in zc:
                zc[key] = zvals(st, XS[key])
            out[a] = redistribute_slots(Gs, zc[key], TN[key] if tk == "n" else TF[key], bt, sf)
        r2 = float(np.abs(redistribute_slots(Gs, zc["H22"], TN["H22"], 0.0, sf) - Gs).max())
        return out, st, r2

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
    NEED, R2MAX = set(), [0.0]
    for name in ORDER:
        group, _, r1 = SCEN[name]
        R = 1 if r1 else args.R
        for seed in range(R):
            d = make(name, seed)
            rows, src, yy = d["rows"], d["src"], d["yy"]
            cl = apply_merge(clusters_for(rows, CLUSTER_DISTANCE), rows, d["merge"])
            rec = dict(scen=name, group=group, seed=seed, n=len(rows))
            SS, st, r2 = slot_scores(src, cl)
            R2MAX[0] = max(R2MAX[0], r2)
            t2s = top2(G0[src])
            for n in NAMES:
                rec[f"X_{n}"] = len(st[n][0])
                aA = np.where((t2s == np.sort(ab(n))).all(1))[0]  # S2 s2_ref.py partners()의 X: 같은 src 짝 상대도 셈 (참고 비교용)
                cc = pd.Series(cl[aA]).value_counts()
                rec[f"Xs2_{n}"] = int((cc[cl[aA]].values > 1).sum()) if len(aA) else 0
            rec["X"] = sum(rec[f"X_{n}"] for n in NAMES)
            NEED.update(need_keys(st))
            preds = {a: arm_lp(SS[a], cl, G2).argmax(1) for a in ARMS}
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
    log(f"  (scen, seed) {len(mg)}개{' (기대 302)' if FULL else ' (일부 실행)'} | 최대 절대 차이 {dbs:.3g} | "
        f"H3에 없는 표본 {miss}개 -> R3 {'맞음' if ok3 else '틀림'}")
    if not ok3:
        log(f"{FAIL}: 재현 점검 R3 어긋남")
        sys.exit(2)
    log(f"  R2 표본마다 β = 0 슬롯 점수 − G[src] 최대 절대 차이 {R2MAX[0]:.2g} (기준 < 1e-9) -> {'맞음' if R2MAX[0] < 1e-9 else '틀림'}")
    if R2MAX[0] >= 1e-9:
        log(f"{FAIL}: 재현 점검 R2 어긋남")
        sys.exit(2)
    ok5 = True
    sc = pd.read_csv(SCEN_COUNTS)[["scen", "seed"] + [f"X_{n}" for n in NAMES]]
    sc = sc.rename(columns={f"X_{n}": f"X_{n}_s2" for n in NAMES})
    mg5 = df[["scen", "seed"] + [f"X_{n}" for n in NAMES] + [f"Xs2_{n}" for n in NAMES]].merge(sc, on=["scen", "seed"], how="left")
    miss5 = int(mg5[f"X_{NAMES[0]}_s2"].isna().sum())
    bad5 = int(sum((mg5[f"Xs2_{n}"] != mg5[f"X_{n}_s2"]).sum() for n in NAMES))
    ok5 &= miss5 == 0 and bad5 == 0
    log(f"  R5 표본 (scen, seed) {len(mg5)}개의 쌍별 X 수(S2 partners() 정의: 같은 src 짝 상대도 셈) vs {SCEN_COUNTS.name}(S2): "
        f"다른 칸 {bad5}개, S2에 없는 표본 {miss5}개 (기대 0 / 0) -> {'맞음' if miss5 == 0 and bad5 == 0 else '틀림'}")
    dd = [(r.scen, r.seed, n, int(r[f"Xs2_{n}"]), int(r[f"X_{n}"])) for _, r in mg5.iterrows() for n in NAMES if r[f"Xs2_{n}"] != r[f"X_{n}"]]
    log(f"  참고: 설계 4.2절 P_i(src가 다른 짝 상대만)로 센 X와 S2 정의 X가 다른 칸 {len(dd)}개 (재분배는 설계 정의로 함; "
        f"S2 needed_pairs도 src가 같은 짝은 뺌): " + ", ".join(f"{a}/{b}/{c} {d}→{e}" for a, b, c, d, e in dd[:20]))
    for sname, ref in R5_X.items():
        if sname in ORDER:
            g = df[df.scen == sname]
            v = round(float(g.X.mean()), 1)
            full_s = args.R == 20
            if full_s:
                ok5 &= v == ref
            log(f"  R5 {sname} 적용 가능 행(X 합) 평균 {v} (기대 {ref}{'' if full_s else ', 반복 수가 20이 아니라 비교 안 함'}) | 쌍별 "
                + ", ".join(f"{n} {g[f'X_{n}'].mean():.1f}" for n in NAMES))
    need = set(zip(*[pd.read_parquet(NEEDED)[c] for c in ("i", "j", "pair")]))
    need = {(int(i), int(j), p) for i, j, p in need}
    if FULL:
        okn = NEED == need
        log(f"  R5 표본에서 나온 필요한 순서쌍 {len(NEED):,}개 = needed_pairs.parquet {len(need):,}개 -> {'맞음' if okn else '틀림'} "
            f"(표본에만 {len(NEED - need)}, 파일에만 {len(need - NEED)})")
    else:
        okn = NEED <= need
        log(f"  R5 (일부 실행) 표본에서 나온 순서쌍 {len(NEED):,}개가 needed_pairs.parquet에 모두 있음 -> {'맞음' if okn else '틀림'}")
    ok5 &= okn
    log(f"  R6 모든 표본에서 필요한 c가 점수 표에 있음 (zvals 성공) -> 맞음")
    if not ok5:
        log(f"{FAIL}: 재현 점검 R5 어긋남")
        sys.exit(2)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    log(f"  반복별 값: {args.csv} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # ------------------------------------------------------------ 4. 평균 BA
    COLS = ["BASE", *COMP]
    log(f"\n-- 4. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). BASE = V11 ({fmt(W_BASE)} + G2), "
        f"H22 계열 = 표본마다 z로 X 슬롯 재분배, D4P = V11 게이트 뒤 G에 쌍 재분배 → G2")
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
        log(f"  {name:15s} [{SCEN[name][0]}] X {g.X.mean():6.1f} | " + " || ".join(cells))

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
        f"{' — selftest(H22 = v9 4B 가짜 s)' if args.selftest else ''} {el()}")
    r = RES["H22"]
    log(f"  C2 G2 test 경로 P 6개 Δ̄ (H22 − V11, m18·m12·m9·m6·m3·mvar 평균 Δ의 같은 가중 평균) {r['dbar']:+.4f} "
        f"({r['dbar']:+.6f}) (기준 > 0) -> {tf(r['dbar'] > 0)} | Δ̄ bootstrap 2.5 / 97.5 백분위수 "
        f"{np.percentile(r['bd'], 2.5):+.4f} / {np.percentile(r['bd'], 97.5):+.4f}")
    log(f"  C3 G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(H22 − V11)의 최솟값 {r['p7min']:+.4f} ({r['p7min']:+.6f}) (기준 ≥ −0.003) -> "
        f"{tf(r['p7min'] >= -0.003)} | " + ", ".join(f"{s} {v:+.4f}" for s, v in r["p7"].items()))
    log(f"  (기각 규칙) C2의 Δ̄ < −0.0020 -> {tf(r['dbar'] < -0.0020)}")
    for a in [x for x in COMP if x != "H22"]:
        q = RES[a]
        log(f"  (참고) {a} − V11: P 6개 Δ̄ {q['dbar']:+.4f}, P 7개 최솟값 {q['p7min']:+.4f} | " + ", ".join(f"{s} {v:+.4f}" for s, v in q["p7"].items()))
    log(f"  재현 점검 R3 맞음 (위 3장), 게이트 재현 맞음 (위 1장), R2·R5·R6 맞음 (위 3장)")
    if JSON_IN.exists():
        e = json.loads(JSON_IN.read_text(encoding="utf-8"))
        c2, c3 = r["dbar"] > 0, r["p7min"] >= -0.003
        rej = dict(d_le0=e["C1"]["v"] <= 0, p_lt70=e["C1"]["p"] < 0.70, d4p_le0=e["C4"]["v"] <= 0, dbar_lt=r["dbar"] < -0.0020)
        c5 = e.get("C5")
        allc = e["C1"]["ok"] and c2 and c3 and e["C4"]["ok"] and bool(c5 and c5["ok"]) and e["C6"]["ok"]
        c5s = f"C5 {tf(c5['ok'])} (Δ {c5['v']:+.4f})" if c5 else "C5 못 잼(H22s 없음)"
        log(f"  종합 ({JSON_IN.name}에서 C1·C4·C5·C6): C1 {tf(e['C1']['ok'])} (Δ {e['C1']['v']:+.4f}, P {e['C1']['p']:.3f}, fold {e['C1']['npos']}/5), "
            f"C2 {tf(c2)}, C3 {tf(c3)}, C4 {tf(e['C4']['ok'])} (Δ {e['C4']['v']:+.4f}), {c5s}, "
            f"C6 {tf(e['C6']['ok'])} (Δ {e['C6']['v']:+.4f}) | C1~C6 모두 참 {tf(allc)}")
        log(f"  종합 기각 규칙: Δ_SK(H22 − V11) ≤ 0 {tf(rej['d_le0'])} | P(Δ>0) < 0.70 {tf(rej['p_lt70'])} | Δ_SK(H22 − D4P) ≤ 0 {tf(rej['d4p_le0'])} "
            f"| C2 Δ̄ < −0.0020 {tf(rej['dbar_lt'])} | 하나라도 참 {tf(any(rej.values()))} (P0 거짓 여부는 p0_eval.log)")
    else:
        log(f"  종합: {JSON_IN} 없음 (h22_eval.py를 먼저 돌리세요)")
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
