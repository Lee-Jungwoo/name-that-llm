"""실험 11-H1 시뮬레이션 (design.md 4·5장). CPU만 씁니다.

시나리오(P/H/S) × 변형(BASE, V1~V6, 참고 줄). 시나리오마다 남긴 지문의 text로 TF-IDF와 군집을 다시 만듭니다.
군집은 fast_clusters(노트북 topic_clusters와 같은 분할, 맨 앞에서 확인)를 씁니다.

사용: .venv/bin/python -I -W ignore analysis_v11/H1_assign/sim.py > analysis_v11/H1_assign/logs/sim.log
      옵션: --R 20 (반복 수), --scen m18,m6 (일부 시나리오만), --no-extra (진단 D와 거리 민감도 건너뜀),
            --no-slow-check (노트북 topic_clusters와의 전체 행 비교 건너뜀, 짧은 점검용)
"""
import argparse
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLUSTER_DISTANCE, K, ROOT, VARIANTS, bas, base_lp, fast_clusters, load_oof, s1_hungarian,
                    same_partition, topic_clusters, variant_pred)

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--no-extra", action="store_true")
ap.add_argument("--no-slow-check", action="store_true")
ap.add_argument("--csv", default=str(ROOT / "out/v11_H1/sim_runs.csv"))
args = ap.parse_args()


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 입력과 재현 확인
_gc = os.environ.get("H1_G_CACHE")  # 짧은 점검용: 게이트 OOF(약 2분)를 파일로 재사용. 전체 실행에서는 쓰지 않음
if _gc and Path(_gc).exists():
    _z = np.load(_gc, allow_pickle=True)
    G, y = _z["G"], _z["y"]
    _, _, train = None, None, __import__("pandas").read_pickle(_gc + ".train.pkl")
    print(f"(점검용 캐시 {_gc} 사용)")
else:
    G, y, train = load_oof()
    if _gc:
        np.savez(_gc, G=G, y=y)
        train.to_pickle(_gc + ".train.pkl")
TEXT = train.text.values
PROMPT = train.prompt_id.values
N = len(y)
ALL = np.arange(N)

log(f"== 0. 재현 확인 {el()}")
ba_g = bas(y, G.argmax(1))
cl_full = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
ba_s1 = bas(y, s1_hungarian(G, cl_full))
ba_or = bas(y, s1_hungarian(G, PROMPT))
ok = abs(ba_g - 0.6387) < 5e-5 and abs(ba_s1 - 0.7668) <= 0.001 and abs(ba_or - 0.7783) < 5e-5
log(f"  게이트 뒤 argmax OOF BA {ba_g:.4f} (기대 0.6387)")
from common import sk_bas
_r = np.random.default_rng(1)
assert all(abs(bas(y[i], G.argmax(1)[i]) - sk_bas(y[i], G.argmax(1)[i])) < 1e-12
           for i in [ALL] + [_r.choice(N, 300) for _ in range(20)]), "bas != sklearn"
log(f"  S1 방식 거리 0.9 묶음별 Hungarian BA {ba_s1:.4f} (기대 0.7668 ±0.001)")
log(f"  prompt_id별 Hungarian BA {ba_or:.4f} (기대 0.7783)")
sizes = pd.Series(cl_full).value_counts()
log(f"  전체 행 거리 0.9 묶음 {len(sizes)}개, 크기 18 {(sizes == 18).sum()}개, 18 초과 {(sizes > 18).sum()}개, "
    f"순도 {pd.crosstab(cl_full, PROMPT).max(1).sum() / N:.3f}")
if not args.no_slow_check:
    slow = topic_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    log(f"  fast_clusters와 노트북 topic_clusters(전체 2,699행)의 분할이 같음: {same_partition(slow, cl_full)}, "
        f"라벨 번호까지 같음: {(slow == cl_full).all()}")
    assert same_partition(slow, cl_full)
if not ok:
    log("재현 확인 실패: 멈춥니다.")
    sys.exit(2)
log("  재현 확인 통과")

# ---------------------------------------------------------------- 시나리오
GROUP = {}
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
    """프롬프트마다 m개(정수 또는 프롬프트 -> m 함수)를 무작위로 남김."""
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
    """프롬프트 f 비율에서 행 하나(라벨 b)의 점수·라벨을, 그 프롬프트에 있는 다른 라벨 a의 다른 프롬프트 지문으로 바꿈."""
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
    """프롬프트마다 칸(그 프롬프트 지문 수만큼, text는 그 프롬프트 지문 그대로)의 라벨을 균등 복원 추출.
    칸의 점수는 그 프롬프트의 그 라벨 지문, 이미 썼거나 없으면 다른 프롬프트의 같은 라벨 지문."""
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
    ORDER = [s for s in ORDER if s in args.scen.split(",")]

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
    return dict(n_clusters=len(s), n_sz1=int((s == 1).sum()), n_sz2_5=int(((s >= 2) & (s <= 5)).sum()),
                n_sz6_17=int(((s >= 6) & (s <= 17)).sum()), n_sz18=int((s == 18).sum()), n_gt18=int((s > 18).sum()),
                purity=pd.crosstab(cl, pr).max(1).sum() / len(cl))


def evaluate(d, dist=CLUSTER_DISTANCE, variants=VARIANTS, refs=True):
    rows, S, yy = d["rows"], d["S"], d["yy"]
    texts, pr = TEXT[rows].tolist(), PROMPT[rows]
    cl = apply_merge(clusters_for(rows, dist), rows, d["merge"])
    B = base_lp(S, cl)
    preds = {"BASE": B.argmax(1)}
    for v in variants:
        preds[v] = variant_pred(v, B, S, cl, texts)
    if refs:
        preds["ref_argmax"] = S.argmax(1)
        preds["ref_prompt_hung"] = s1_hungarian(S, pr)
        preds["ref_s1_hung"] = s1_hungarian(S, cl)
    return preds, cl


def boot(yy, pr, pa, pb, n=1000, seed=0):
    """프롬프트 단위 paired bootstrap: BA(pb) − BA(pa)의 95% 구간."""
    rng = np.random.default_rng(seed)
    ups = np.unique(pr)
    rws = {u: np.where(pr == u)[0] for u in ups}
    dd = []
    for _ in range(n):
        idx = np.concatenate([rws[u] for u in rng.choice(ups, len(ups))])
        dd.append(bas(yy[idx], pb[idx]) - bas(yy[idx], pa[idx]))
    return np.percentile(dd, 2.5), np.percentile(dd, 97.5)


# ---------------------------------------------------------------- 본 실행
log(f"\n== 1. 시나리오 × 변형 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18·merge_m18_f0.3은 R = 1) {el()}")
COLS = ["BASE", *VARIANTS, "ref_argmax", "ref_prompt_hung", "ref_s1_hung"]
recs, BOOT = [], {}
for name in ORDER:
    group, _, r1 = SCEN[name]
    R = 1 if r1 else args.R
    for seed in range(R):
        d = make(name, seed)
        preds, cl = evaluate(d)
        rec = dict(scen=name, group=group, seed=seed, n=len(d["rows"]), **size_stats(cl, PROMPT[d["rows"]]))
        for c in COLS:
            rec[f"ba_{c}"] = bas(d["yy"], preds[c])
        for v in VARIANTS:
            rec[f"d_{v}"] = rec[f"ba_{v}"] - rec["ba_BASE"]
            rec[f"chg_{v}"] = int((preds[v] != preds["BASE"]).sum())
        recs.append(rec)
        if r1:
            BOOT[name] = {v: boot(d["yy"], PROMPT[d["rows"]], preds["BASE"], preds[v]) for v in VARIANTS}
    log(f"  {name:15s} 끝 {el()}")
df = pd.DataFrame(recs)
Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(args.csv, index=False)
log(f"  반복별 값: {args.csv} ({len(df)}행)")

agg = df.groupby("scen", sort=False)
log("\n-- 1-1. 시나리오별 묶음 (반복 평균): 지문 수, 묶음 수, 크기 1 / 2~5 / 6~17 / 18 / 18 초과 묶음 수, 순도(묶음 안 최빈 프롬프트 비율)")
for name in ORDER:
    g = agg.get_group(name)
    log(f"  {name:15s} [{SCEN[name][0]}] n {g.n.mean():7.1f} | 묶음 {g.n_clusters.mean():6.1f} | "
        f"{g.n_sz1.mean():6.1f} / {g.n_sz2_5.mean():5.1f} / {g.n_sz6_17.mean():5.1f} / {g.n_sz18.mean():5.1f} / "
        f"{g.n_gt18.mean():4.1f} | 순도 {g.purity.mean():.3f}")

log("\n-- 1-2. 평균 BA (남긴 지문의 balanced accuracy, 반복 평균). ref_* 는 참고 줄(판정에 안 씀): "
    "argmax(G), prompt_id별 Hungarian, S1 방식(거리 0.9 묶음별 scipy 직사각)")
log(f"  {'시나리오':15s} {'':3s} " + " ".join(f"{c:>8s}" for c in ["BASE", *VARIANTS, "argmax", "p_hung", "s1_hung"]))
for name in ORDER:
    g = agg.get_group(name)
    log(f"  {name:15s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{c}'].mean():8.4f}" for c in COLS))

log("\n-- 1-3. 평균 Δ = BA(변형) − BA(BASE), 같은 표본에서 짝지음. 칸: 평균 Δ [반복 최소, 최대] Δ>0 반복 비율")
log("        m18·merge_m18_f0.3은 R = 1이라 칸: Δ (프롬프트 150개 단위 paired bootstrap 1,000회 95% 구간)")
log(f"  {'시나리오':15s} {'':3s} " + " | ".join(f"{v:^28s}" for v in VARIANTS))
MEAN_D = {}
for name in ORDER:
    g = agg.get_group(name)
    cells = []
    for v in VARIANTS:
        dv = g[f"d_{v}"]
        MEAN_D[(name, v)] = dv.mean()
        if name in BOOT:
            lo, hi = BOOT[name][v]
            cells.append(f"{dv.mean():+.4f} ({lo:+.4f}, {hi:+.4f})  ")
        else:
            cells.append(f"{dv.mean():+.4f} [{dv.min():+.3f},{dv.max():+.3f}] {np.mean(dv > 0):.2f}")
    log(f"  {name:15s} [{SCEN[name][0]}] " + " | ".join(f"{c:28s}" for c in cells))

log("\n-- 1-4. 예측이 BASE와 달라진 지문 수 (반복 평균)")
for name in ORDER:
    g = agg.get_group(name)
    log(f"  {name:15s} " + " ".join(f"{v} {g[f'chg_{v}'].mean():7.1f}" for v in VARIANTS))

# ---------------------------------------------------------------- 판정 (design.md 5-1)
full = len(ORDER) == len(SCEN)
log(f"\n== 2. 판정 (design.md 5-1){'' if full else ' — 일부 시나리오만 돌려서 참고용'}")
P = [s for s in ORDER if SCEN[s][0] == "P"]
H = [s for s in ORDER if SCEN[s][0] == "H"]
ALLS = list(ORDER)
cand = []
for v in VARIANTS:
    if "m18" in BOOT:
        dm18, lo = MEAN_D[("m18", v)], BOOT["m18"][v][0]
        a = dm18 >= 0.030 and lo > 0
        sa = f"m18 Δ {dm18:+.4f} ≥ +0.030 & 하한 {lo:+.4f} > 0"
    else:
        a, sa = False, "m18 없음"
    pmin = min(MEAN_D[(s, v)] for s in P) if P else np.nan
    hmin = min(MEAN_D[(s, v)] for s in H) if H else np.nan
    b = bool(P) and pmin >= 0.005
    c = bool(H) and hmin >= -0.005
    log(f"  {v}: a {'통과' if a else '실패'} ({sa}) | b {'통과' if b else '실패'} (P 최소 평균 Δ {pmin:+.4f} ≥ +0.005) | "
        f"c {'통과' if c else '실패'} (H 최소 평균 Δ {hmin:+.4f} ≥ −0.005) -> {'후보' if a and b and c else '탈락'}")
    if a and b and c:
        cand.append(v)
if not cand:
    log("  제출 후보 없음 -> 기각 (제출하지 않음)")
    SUB1 = SUB2 = None
else:
    pmean = {v: np.mean([MEAN_D[(s, v)] for s in P]) for v in cand}
    amin = {v: min(MEAN_D[(s, v)] for s in ALLS) for v in cand}
    SUB1 = max(cand, key=pmean.get)
    best2 = max(cand, key=amin.get)
    SUB2 = best2 if best2 != SUB1 and amin[best2] >= amin[SUB1] + 0.010 else None
    log("  후보: " + ", ".join(f"{v} (P 평균 Δ의 평균 {pmean[v]:+.4f}, P∪H∪S 최소 평균 Δ {amin[v]:+.4f})" for v in cand))
    log(f"  제출 1 = {SUB1} (P 평균 Δ의 평균 최대)")
    log(f"  제출 2 = {SUB2 if SUB2 else '없음'} (P∪H∪S 최소 평균 Δ 최대는 {best2}, "
        f"{amin[best2]:+.4f} vs 제출 1 {amin[SUB1]:+.4f}; 제출 1과 다르고 0.010 이상 클 때만)")

if args.no_extra:
    log(f"\n끝 {el()}")
    sys.exit(0)

# ---------------------------------------------------------------- 거리 민감도
log(f"\n== 3. 거리 민감도 (판정에 안 씀): V1, V3를 거리 d로(중심화·할당 묶음 모두 d), Δ는 같은 표본의 BASE(거리 0.9) 대비 {el()}")
log(f"  {'시나리오':8s} {'d':>5s} | {'BASE@d BA':>9s} | {'V1 BA':>7s} {'Δ V1':>8s} | {'V3 BA':>7s} {'Δ V3':>8s} | 묶음 수, 순도")
for name in ("m18", "m6", "mvar"):
    R = 1 if SCEN[name][2] else args.R
    for dist in (0.8, 0.85, 0.9, 0.95):
        r = []
        for seed in range(R):
            d = make(name, seed)
            p9, _ = evaluate(d, variants=(), refs=False)
            pd_, cl = evaluate(d, dist=dist, variants=("V1", "V3"), refs=False)
            b0 = bas(d["yy"], p9["BASE"])
            st = size_stats(cl, PROMPT[d["rows"]])
            r.append((bas(d["yy"], pd_["BASE"]), bas(d["yy"], pd_["V1"]), bas(d["yy"], pd_["V1"]) - b0,
                      bas(d["yy"], pd_["V3"]), bas(d["yy"], pd_["V3"]) - b0, st["n_clusters"], st["purity"]))
        r = np.array(r).mean(0)
        log(f"  {name:8s} {dist:5.2f} | {r[0]:9.4f} | {r[1]:7.4f} {r[2]:+8.4f} | {r[3]:7.4f} {r[4]:+8.4f} | {r[5]:.1f}, {r[6]:.3f}")
    log(f"  {el()}")

# ---------------------------------------------------------------- 진단 D: 묶음 밀도 보정
log(f"\n== 4. 진단 D (판정에 안 씀): train 남긴 행 + Open Pool prompt_canon 그룹으로 약 4,000행, 거리 0.9 {el()}")
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "prompt_canon", "flag_near_train_prompt"])
pool = pool[~pool.flag_near_train_prompt.astype(bool)].reset_index(drop=True)
pg = pool.groupby("prompt_canon").indices
log(f"  풀 후보 {len(pool)}행, prompt_canon 그룹 {len(pg)}개")
RD = 5
for m in (18, 6, 2):
    big = [k for k, v in pg.items() if len(v) >= m]
    out = []
    for seed in range(RD):
        rng = np.random.default_rng([m, seed, 7])
        rows = ALL.copy() if m == 18 else sub_m(rng, m)
        n_pool_groups = int(round((4000 - len(rows)) / m))
        gs = rng.choice(len(big), n_pool_groups, replace=False)
        prow = np.concatenate([rng.choice(pg[big[i]], m, replace=False) for i in gs])
        texts = list(TEXT[rows]) + list(pool.text.values[prow])
        owner = np.concatenate([PROMPT[rows], np.array([f"pool:{big[i]}" for i in gs for _ in range(m)])])
        is_tr = np.r_[np.ones(len(rows), bool), np.zeros(len(prow), bool)]
        cl = fast_clusters(texts, CLUSTER_DISTANCE)
        cl_tr_only = clusters_for(rows, CLUSTER_DISTANCE)
        tab = pd.DataFrame(dict(cl=cl, owner=owner, tr=is_tr))
        tr_cl = tab[tab.tr].cl.unique()
        sub = tab[tab.cl.isin(tr_cl)]
        n_own = sub.groupby("cl").owner.nunique()
        n_pool = sub.groupby("cl").tr.apply(lambda s: (~s).sum())
        size = sub.groupby("cl").size()
        mixed = n_own > 1
        multi = size >= 2
        # train만으로 군집했을 때 다른 train 프롬프트가 섞인 묶음 비율(비교용)
        tt = pd.DataFrame(dict(cl=cl_tr_only, owner=PROMPT[rows]))
        mix_tr = (tt.groupby("cl").owner.nunique() > 1)
        mix_tr_multi = mix_tr[tt.groupby("cl").size() >= 2]
        out.append(dict(n=len(texts), n_tr=len(rows), n_cl=len(tr_cl), mixed=mixed.mean(),
                        mixed_multi=mixed[multi].mean() if multi.any() else np.nan,
                        with_pool=(n_pool > 0).mean(), rows_in_mixed=sub[sub.cl.isin(mixed[mixed].index) & sub.tr].shape[0] / len(rows),
                        mix_tr_only=mix_tr.mean(), mix_tr_only_multi=mix_tr_multi.mean() if len(mix_tr_multi) else np.nan,
                        sz1=(size == 1).mean(), sz2_5=((size >= 2) & (size <= 5)).mean(),
                        sz6_17=((size >= 6) & (size <= 17)).mean(), sz18=(size == 18).mean(), gt18=(size > 18).mean(),
                        sz_max=size.max()))
    o = pd.DataFrame(out).mean()
    log(f"  m = {m:2d}: 전체 {o.n:.0f}행(train {o.n_tr:.0f}), train 행이 든 묶음 {o.n_cl:.1f}개 | "
        f"다른 프롬프트가 섞인 묶음 비율 {o.mixed:.3f} (크기 2 이상 묶음 중 {o.mixed_multi:.3f}), 풀 행이 섞인 묶음 {o.with_pool:.3f}, "
        f"섞인 묶음에 든 train 행 비율 {o.rows_in_mixed:.3f}")
    log(f"          비교: 같은 train 행만 군집하면 섞인 묶음 비율 {o.mix_tr_only:.3f} (크기 2 이상 중 {o.mix_tr_only_multi:.3f})")
    log(f"          묶음 크기 분포(train 행이 든 묶음): 1 {o.sz1:.3f} / 2~5 {o.sz2_5:.3f} / 6~17 {o.sz6_17:.3f} / 18 {o.sz18:.3f} / "
        f"18 초과 {o.gt18:.3f}, 최대 크기 평균 {o.sz_max:.1f}")
    flag = "H의 merge 비율(0.10~0.30)보다 큼 -> 보고에 적음" if o.mixed > 0.30 else (
        "H의 merge 비율 범위(0.10~0.30) 안" if o.mixed >= 0.10 else "H의 merge 비율(0.10)보다 작음")
    log(f"          판단: 섞인 묶음 비율 {o.mixed:.3f} — {flag}")
log(f"\n끝 {el()}")
