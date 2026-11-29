"""실험 11-H2 test 구조 시뮬레이션 (design.md 8장). CPU만, fit 없음(fit_coef.py가 저장한 fold별 가중치를 씀).

시나리오(H1 sim.py와 같은 생성 규칙·seed)마다 남긴 지문의 text로 군집(거리 0.9)을 다시 만들고,
  - cent 점수 = W_f · x_i − W_f · T_k(묶음 평균) + b_f  (TF-IDF 평균은 상위 k = 2000개로 자름, 문체 블록은 fold 통계로 만든 뒤 평균을 다 뺌)
  - Twins L = 0.5 L_raw + 0.5 L_cent (군집 크기 ≥ 6인 지문만, 나머지 L_raw)
  - 온도·회사 게이트 LR은 전체 train OOF(실험 11-H2 군집 방식)로 학습해 시나리오 점수에 적용(fold 밖)
  - M3' = 게이트 → 점수 중심화 0.5(크기 2~18) → Sinkhorn(지문 200개 이상) → argmax (H1 common.base_lp)
기준선은 n-gram = n5000_bal raw(묶음과 무관).

사용: .venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/sim/sim_h2.py [--R 20] [--scen m18,m6] [--smoke]
      --smoke: fold 0 가중치(coef_fold0_smoke.npz)로 cent 점수 계산 점검만 (fold 0 행, 원래 smoke OOF와 비교)
"""
import argparse
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "analysis_v11" / "H1_assign"))
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression

from common import CLUSTER_DISTANCE, bas, base_lp, center_by_cluster, fast_clusters, same_partition  # H1
from h2common import FAMILIES, FIXED, GATE_ALPHA, GRID, MIN_GROUP, OUT, group_mean, top_k  # H2

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SIM = OUT / "sim"
K, BETA, KTOP, STYLO_ALPHA = 18, 0.5, 2000, 0.2


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 입력
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, FOLD, PROMPT = v4["y"], v4["fold"], v4["prompt_id"]
N = len(y)
ALL = np.arange(N)
z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert (z["y"] == y).all()
csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
train = pd.read_csv(csv).set_index("id").loc[z["ids"]].reset_index()
assert (train.prompt_id.values == PROMPT).all()
TEXT = train.text.astype(str).values
S_RAW = np.load(ROOT / "out/pool/ngram_oof_n5000_bal.npz")["oof_ng"]
CL_FULL = np.load(OUT / "clusters.npy")
cache = ROOT / "out/pool/cache_n5000"
XT = sparse.load_npz(cache / "X_train.npz").tocsr()
ST = np.load(cache / "S_train.npy")
NF = XT.shape[1]
XP = (XT.data, XT.indices, XT.indptr)

FOLDS = [0] if args.smoke else list(range(5))
W, B, ZF = {}, {}, {}
for f in FOLDS:
    c = np.load(SIM / f"coef_fold{f}{'_smoke' if args.smoke else ''}.npz")
    W[f], B[f] = c["coef"], c["intercept"]
    a = np.where(FOLD != f)[0]
    mu, sd = ST[a].mean(0), ST[a].std(0) + 1e-6
    ZF[f] = (np.clip((ST - mu) / sd, -4, 4) * (STYLO_ALPHA / np.sqrt(ST.shape[1]))).astype(np.float32).astype(np.float64)
# 중심화 전 점수 U_f = W_f · [x | z_f] + b_f (모든 행, fold마다)
U = {f: np.asarray(XT @ W[f][:, :NF].T) + ZF[f] @ W[f][:, NF:].T + B[f] for f in FOLDS}
log(f"입력: train {N}행, 특성 {NF:,} + 문체 27, fold {FOLDS} {el()}")

_MEAN = {}


def cluster_mean(rows):
    """묶음(행 번호, 정렬)의 TF-IDF 평균을 상위 k개로 자른 것: (열, 값)."""
    key = rows.tobytes()
    if key not in _MEAN:
        u, m, _, _ = group_mean(*XP, rows)
        sel = top_k(m, KTOP)
        _MEAN[key] = (u[sel], m[sel])
    return _MEAN[key]


def cent_scores(rows, cl):
    """rows(남긴 지문)와 그 군집 cl에서 cent 점수 (len(rows) × 18). 묶음 평균은 남긴 지문으로만."""
    out = np.zeros((len(rows), K))
    for c in np.unique(cl):
        loc = np.where(cl == c)[0]
        members = np.sort(rows[loc])
        cols, vals = cluster_mean(members)
        for f in FOLDS:
            lf = loc[FOLD[rows[loc]] == f]
            if not len(lf):
                continue
            shift = W[f][:, cols] @ vals + W[f][:, NF:] @ ZF[f][members].mean(0)
            out[lf] = U[f][rows[lf]] - shift
    return out


def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s, rows=None):
    rows = ALL if rows is None else rows
    return GRID[int(np.argmin([-lsm(s[rows], t)[np.arange(len(rows)), y[rows]].mean() for t in GRID]))]


L_OTHER = {k: lsm(z[f"{k}_logits"], best_t(z[f"{k}_logits"])) for k in ("lora", "deb")}


class Gate:
    """v10 블렌드 + 회사 게이트를 참조 n-gram 점수(전체 OOF)로 학습해 두고, 다른 n-gram 점수에 적용(fold 밖 LR)."""

    def __init__(self, L_ng_ref):
        self.t = best_t(L_ng_ref)
        L = {"ng": lsm(L_ng_ref, self.t), **L_OTHER}
        self.lr = {}
        for name, cols in FAMILIES.items():
            feat = np.hstack([L[k][:, cols] for k in ("ng", "lora", "deb")])
            for f in range(5):
                a = np.where(FOLD != f)[0]
                r = a[np.isin(y[a], cols)]
                self.lr[(name, f)] = LogisticRegression(C=1.0, max_iter=3000).fit(feat[r], np.searchsorted(cols, y[r]))

    def __call__(self, L_ng, rows):
        L = {"ng": lsm(L_ng, self.t), **{k: v[rows] for k, v in L_OTHER.items()}}
        out = sum(FIXED[k] * L[k] for k in FIXED)
        for name, cols in FAMILIES.items():
            feat = np.hstack([L[k][:, cols] for k in ("ng", "lora", "deb")])
            spec = np.zeros((len(rows), len(cols)))
            for f in range(5):
                m = FOLD[rows] == f
                if m.any():
                    spec[m] = self.lr[(name, f)].predict_log_proba(feat[m])
            sub = out[:, cols]
            mass = logsumexp(sub, axis=1, keepdims=True)
            new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass
            out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
        return out


def sizes_of(cl):
    _, inv, cnt = np.unique(cl, return_inverse=True, return_counts=True)
    return cnt[inv]


# ---------------------------------------------------------------- 0. 점검
log(f"\n== 0. 점검 {el()}")
cl0 = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
log(f"  fast_clusters(전체) 분할 = clusters.npy(topic_clusters): {same_partition(cl0, CL_FULL)}")
assert same_partition(cl0, CL_FULL)
C_ALL = cent_scores(ALL, CL_FULL)
if args.smoke:
    ref = np.load(OUT / "oof_cent_smoke.npz")["oof_cluster"]
    b0 = np.where(FOLD == 0)[0]
    d = np.abs(C_ALL[b0] - ref[b0]).max()
    log(f"  smoke: fold 0 cent 점수(선형 계산) vs smoke fit OOF 최대 차이 {d:.2e}, argmax 다른 행 "
        f"{int((C_ALL[b0].argmax(1) != ref[b0].argmax(1)).sum())}")
    log("SIM_SMOKE_DONE")
    sys.exit(0)
REF = np.load(OUT / "oof_cent.npz")["oof_cluster"]
d = np.abs(C_ALL - REF).max()
nd = int((C_ALL.argmax(1) != REF.argmax(1)).sum())
log(f"  전체 군집으로 계산한 cent 점수 vs 실험 11-H2 oof_cluster: 최대 차이 {d:.2e}, argmax 다른 행 {nd}")
assert d < 1e-3 and nd == 0

MASK_FULL = sizes_of(CL_FULL) >= MIN_GROUP
T_RAW = best_t(S_RAW)
T_C = best_t(REF, np.where(MASK_FULL)[0])
L_RAW = lsm(S_RAW, T_RAW)


def twins(rows, C, cl):
    m = sizes_of(cl) >= MIN_GROUP
    L = np.where(m[:, None], (1 - BETA) * L_RAW[rows] + BETA * lsm(C, T_C), L_RAW[rows])
    return L, m


L_TW_REF, _ = twins(ALL, REF, CL_FULL)
GATE_B, GATE_T = Gate(L_RAW), Gate(L_TW_REF)
log(f"  온도: raw {T_RAW}, cent {T_C}, 게이트 n-gram 자리: 기준선 {GATE_B.t}, Twins {GATE_T.t}")
GB_ALL = GATE_B(L_RAW, ALL)
GT_ALL = GATE_T(L_TW_REF, ALL)
chk = dict(b_m2=bas(y, GB_ALL.argmax(1)), t_m2=bas(y, GT_ALL.argmax(1)),
           b_m3=bas(y, center_by_cluster(GB_ALL, CL_FULL, 0.5).argmax(1)),
           t_m3=bas(y, center_by_cluster(GT_ALL, CL_FULL, 0.5).argmax(1)))
log(f"  m18(Sinkhorn 없이) 재현: 게이트 뒤 기준선 {chk['b_m2']:.4f} (기대 0.6390), Twins {chk['t_m2']:.4f} (기대 0.6401) | "
    f"M3 기준선 {chk['b_m3']:.4f} (기대 0.6546), Twins {chk['t_m3']:.4f} (기대 0.6620)")
assert abs(chk["b_m2"] - 0.6390) < 1e-4 and abs(chk["t_m2"] - 0.6401) < 1e-4
assert abs(chk["b_m3"] - 0.6546) < 1e-4 and abs(chk["t_m3"] - 0.6620) < 1e-4
log(f"  점검 통과 {el()}")

# ---------------------------------------------------------------- 시나리오 (H1 sim.py와 같은 규칙)
PROMPTS = np.unique(PROMPT)
P_ROWS = {p: np.where(PROMPT == p)[0] for p in PROMPTS}


def sub_m(rng, m):
    keep = []
    for p in PROMPTS:
        mm = m(rng) if callable(m) else m
        r = P_ROWS[p]
        keep.append(rng.choice(r, min(mm, len(r)), replace=False))
    return np.sort(np.concatenate(keep))


def with_merge(rows, rng, f):
    pr = np.unique(PROMPT[rows])
    n_pairs = int(f * len(pr) / 2 + 0.5)
    ch = rng.choice(pr, 2 * n_pairs, replace=False)
    return list(zip(ch[0::2], ch[1::2]))


def _imb(rng):
    q = rng.uniform(0.4, 1.0, K)
    return np.where(rng.random(N) < q[y])[0]


SCEN = {
    "m18": ("P", True, lambda rng: (ALL.copy(), None)),
    "m12": ("P", False, lambda rng: (sub_m(rng, 12), None)),
    "m9": ("P", False, lambda rng: (sub_m(rng, 9), None)),
    "m6": ("P", False, lambda rng: (sub_m(rng, 6), None)),
    "m3": ("P", False, lambda rng: (sub_m(rng, 3), None)),
    "mvar": ("P", False, lambda rng: (sub_m(rng, lambda r: int(r.integers(2, 19))), None)),
    "imb": ("P", False, lambda rng: (_imb(rng), None)),
    "m2": ("H", False, lambda rng: (sub_m(rng, 2), None)),
    "merge_m18_f0.3": ("H", True, lambda rng: (lambda r: (r, with_merge(r, rng, 0.3)))(ALL.copy())),
    "merge_m9_f0.1": ("H", False, lambda rng: (lambda r: (r, with_merge(r, rng, 0.1)))(sub_m(rng, 9))),
    "merge_m9_f0.3": ("S", False, lambda rng: (lambda r: (r, with_merge(r, rng, 0.3)))(sub_m(rng, 9))),
}
ORDER = list(SCEN) if not args.scen else [s for s in SCEN if s in args.scen.split(",")]


def apply_merge(cl, rows, merge):
    cl = cl.copy()
    if merge:
        pr = PROMPT[rows]
        for p1, p2 in merge:
            c1 = pd.Series(cl[pr == p1]).mode().iloc[0]
            cl[pr == p2] = c1
    return cl


def boot(yy, pr, pa, pb, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ups = np.unique(pr)
    rws = {u: np.where(pr == u)[0] for u in ups}
    dd = []
    for _ in range(n):
        idx = np.concatenate([rws[u] for u in rng.choice(ups, len(ups))])
        dd.append(bas(yy[idx], pb[idx]) - bas(yy[idx], pa[idx]))
    dd = np.array(dd)
    return np.percentile(dd, 2.5), np.percentile(dd, 97.5), float(np.mean(dd > 0))


log(f"\n== 1. 시나리오 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18·merge_m18_f0.3은 R = 1) {el()}")
recs, BOOT = [], {}
for name in ORDER:
    group, r1, fn = SCEN[name]
    for seed in range(1 if r1 else args.R):
        rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
        rows, merge = fn(rng)
        cl = apply_merge(fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE), rows, merge)
        C = cent_scores(rows, cl)
        L_tw, m = twins(rows, C, cl)
        Gb, Gt = GB_ALL[rows], GATE_T(L_tw, rows)
        yy = y[rows]
        pb, pt = base_lp(Gb, cl).argmax(1), base_lp(Gt, cl).argmax(1)
        pb2, pt2 = center_by_cluster(Gb, cl, 0.5).argmax(1), center_by_cluster(Gt, cl, 0.5).argmax(1)
        s = pd.Series(cl).value_counts()
        recs.append(dict(scen=name, group=group, seed=seed, n=len(rows), n_clusters=len(s), cent_share=m.mean(),
                         ba_b=bas(yy, pb), ba_t=bas(yy, pt), d=bas(yy, pt) - bas(yy, pb),
                         d_nosk=bas(yy, pt2) - bas(yy, pb2), d_gate=bas(yy, Gt.argmax(1)) - bas(yy, Gb.argmax(1)),
                         chg=int((pt != pb).sum())))
        if r1:
            BOOT[name] = boot(yy, PROMPT[rows], pb, pt)
    log(f"  {name:15s} 끝 {el()}")
df = pd.DataFrame(recs)
df.to_csv(SIM / "sim_runs.csv", index=False)
log(f"  반복별 값: {SIM / 'sim_runs.csv'} ({len(df)}행)")

log("\n== 2. 결과: M3' = 게이트 → 중심화 0.5 → Sinkhorn → argmax. Δ = BA(Twins β 0.5) − BA(기준선 n5000_bal), 같은 표본에서 짝")
log("   칸: 지문 수, 묶음 수, cent 점수를 쓴 지문 비율(군집 크기 ≥ 6) | BA 기준선, Twins | 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 "
    "(R 1은 bootstrap 95% 구간과 P) | 참고: Sinkhorn 없는 Δ, 게이트 뒤 Δ, 예측이 바뀐 지문 수")
MEAN_D = {}
for name in ORDER:
    g = df[df.scen == name]
    MEAN_D[name] = g.d.mean()
    if name in BOOT:
        lo, hi, p = BOOT[name]
        dcell = f"{g.d.mean():+.4f} ({lo:+.4f}, {hi:+.4f}) P {p:.2f}"
    else:
        dcell = f"{g.d.mean():+.4f} [{g.d.min():+.4f}, {g.d.max():+.4f}] {np.mean(g.d > 0):.2f}"
    log(f"  {name:15s} [{SCEN[name][0]}] n {g.n.mean():6.0f} 묶음 {g.n_clusters.mean():6.1f} cent {g.cent_share.mean():.3f} | "
        f"{g.ba_b.mean():.4f} {g.ba_t.mean():.4f} | {dcell:38s} | {g.d_nosk.mean():+.4f} {g.d_gate.mean():+.4f} {g.chg.mean():6.1f}")

log("\n== 3. 해석 (design.md 8.4, 실행 전 고정)")
core = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar", "imb") if s in MEAN_D]
if len(core) < 7:
    log("  일부 시나리오만 돌려 해석하지 않음")
else:
    neg = [s for s in core if MEAN_D[s] < 0]
    if MEAN_D["m18"] <= 0:
        verdict = "이득 없음 (m18 평균 Δ ≤ 0)"
    elif not neg:
        verdict = "견고 (일곱 시나리오 평균 Δ 모두 ≥ 0)"
    else:
        ok_m = [m for m in (18, 12, 9, 6, 3) if MEAN_D[f"m{m}"] >= 0]
        smallest = min(m for m in (18, 12, 9, 6, 3) if all(MEAN_D[f"m{mm}"] >= 0 for mm in (18, 12, 9, 6, 3) if mm >= m))
        verdict = f"큰 m에서만 (평균 Δ < 0: {', '.join(neg)}; m18부터 연속으로 평균 Δ ≥ 0인 가장 작은 m = {smallest})"
    log(f"  판단: {verdict}")
    warn = [s for s in ("m2", "merge_m18_f0.3", "merge_m9_f0.1", "merge_m9_f0.3") if s in MEAN_D and MEAN_D[s] < -0.005]
    log(f"  경고(m2·merge 평균 Δ < −0.005): {', '.join(warn) if warn else '없음'}")
log(f"\nSIM_H2_DONE {el()}")
