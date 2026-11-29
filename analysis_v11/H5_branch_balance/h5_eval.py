"""실험 11-H5 평가 (design.md 3장): 분기별 예측 비율 보정(Sinkhorn) 뒤 v10 블렌드 + 회사 게이트.

입력
  - analysis_v10/oof_v10.npz (ng_logits, lora_logits, deb_logits, y, ids)
  - analysis_v4/oof_v4.npz (fold, prompt_id)
  - name_that_llm_v10.ipynb 셀 30·32의 topic_clusters, center_by_cluster, sinkhorn_balance (H1 common.py가 노트북에서 읽음)
계산
  0. 군집: train 2,699 지문에 topic_clusters(거리 0.9). fast_clusters와 같은 분할인지 확인.
  1. 재현 점검 (3.6절). 어긋나면 '### H5 평가 실패: 재현 점검'을 찍고 멈춤.
  2. 군 BASE, C1, C2, 진단 D-deb, D-nogate, D-all, D-ρ0.5, D-ρ0.7: M2(게이트 뒤 OOF BA), M3(test 경로 OOF BA),
     Δ(BASE 대비) bootstrap(프롬프트 150개 단위 1,000회, seed 0), fold별 Δ, 바뀐 지문, 라벨별 recall 변화.
  3. Dev 표, 분기 단독 BA(M1), 보정 뒤 softmax 평균과 균등의 최대 차이.
  4. imb 진단 (3.5절): R 20, seed 0~19.
  5. 4장·5장 조건 참/거짓. 점수 행렬을 out/v11/H5/scores.npz에 저장.

구현 메모
  - L_k는 v10과 같은 값(lora·deb는 float32로 온도·정규화)을 float64로 올려 씁니다. 블렌드만 float64로 더해집니다
    (v10 원래 경로는 lora·deb 항을 float32로 더함). 원래 dtype 경로와의 차이는 로그에 적습니다.
  - 보정 뒤 재정규화(3.1절 4단계 log_softmax)는 new − (logsumexp(new) − logsumexp(L_k))로 계산합니다(new = sinkhorn 출력).
    L_k가 이미 log 확률(logsumexp = 0)이므로 log_softmax(new)와 수학적으로 같고, bias가 0이면 L_k와 비트 단위로 같습니다.
    게이트 LR이 입력의 1e-15 차이에도 log 확률이 크게 바뀌어서(점검에서 최대 0.22), log_softmax를 그대로 쓰면
    ρ 0 점검(atol 1e-9)이 잡음 때문에 어긋납니다. 이 잡음 크기는 '수치 잡음 참고' 줄(BASE 입력에 log_softmax만 다시 건 결과)로 따로 적습니다.

사용: bash analysis_v11/H5_branch_balance/run_h5.sh  (expq cpu 작업)
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
from common import (CLUSTER_DISTANCE, FAMILIES, FIXED, GATE_ALPHA, GRID, K, LABELS, base_lp,  # noqa: E402
                    bas, fast_clusters, same_partition, sinkhorn_balance, sk_bas, topic_clusters)

T0 = time.time()
OUT = ROOT / "out/v11/H5"
OUT.mkdir(parents=True, exist_ok=True)
BR = ("ng", "lora", "deb")
MIN_ROWS = 200
N_JOBS = int(os.environ.get("H5_JOBS", "2"))


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def fail(msg):
    log(f"### H5 평가 실패: {msg}")
    sys.exit(3)


# ---------------------------------------------------------------- 입력
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
y, FOLD, PROMPT = z["y"], v4["fold"], v4["prompt_id"]
assert (v4["y"] == y).all()
N = len(y)
ALL = np.arange(N)
RAW = {k: z[f"{k}_logits"] for k in BR}
csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
train = pd.read_csv(csv).set_index("id").loc[z["ids"]].reset_index()
assert (train.model.map({l: i for i, l in enumerate(LABELS)}).values == y).all()
assert (train.prompt_id.values == PROMPT).all()
TEXT = train.text.values.tolist()


def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s):
    return GRID[int(np.argmin([-lsm(s, t)[np.arange(N), y].mean() for t in GRID]))]


TEMP = {k: best_t(RAW[k]) for k in BR}  # 보정 전 점수로, 전체 OOF NLL 최소 (보정 뒤 다시 고르지 않음)
L32 = {k: lsm(RAW[k], TEMP[k]) for k in BR}  # v10 원래 경로 (lora·deb float32 그대로), 비교용
L64 = {k: L32[k].astype(np.float64) for k in BR}  # 같은 값을 float64로 (주 경로)


# ---------------------------------------------------------------- 보정, 블렌드, 게이트
def calib(Lk, ff, rho, n_iter, damping, mode):
    """mode 'fold': fold마다 그 fold 행만으로, 'all': 주어진 행 전체를 한 번에. 행 수 < 200이면 보정하지 않음."""
    out = Lk.copy()
    groups = [np.arange(len(Lk))] if mode == "all" else [np.where(ff == k)[0] for k in np.unique(ff)]
    for idx in groups:
        if len(idx) >= MIN_ROWS:
            new = sinkhorn_balance(Lk[idx], rho, n_iter, damping)
            out[idx] = new - (logsumexp(new, axis=1, keepdims=True) - logsumexp(Lk[idx], axis=1, keepdims=True))
    return out


def gated(Lb, Lg, yy, ff):
    """v10과 같은 블렌드(0.2/0.6/0.2) + 회사 게이트. Lb: 블렌드 입력, Lg: 게이트 LR 입력. LR은 fold 밖 행으로 학습."""
    n = len(yy)
    folds = [(np.where(ff != k)[0], np.where(ff == k)[0]) for k in np.unique(ff)]
    blend = sum(FIXED[k] * Lb[k] for k in FIXED)
    out = blend.copy()
    for name, cols in FAMILIES.items():
        feat = np.hstack([Lg[k][:, cols] for k in BR])
        spec = np.zeros((n, len(cols)))
        for a, b in folds:
            r = a[np.isin(yy[a], cols)]
            spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(
                feat[r], np.searchsorted(cols, yy[r])).predict_log_proba(feat[b])
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
    return blend, out


def run(cfg, rows=ALL, clusters=None, L=None):
    """cfg None = BASE. 반환: dict(Lc, blend, G, M3lp)."""
    L = L64 if L is None else L
    yy, ff = y[rows], FOLD[rows]
    L0 = {k: L[k][rows] for k in BR}
    if cfg is None:
        Lc = L0
    else:
        Lc = {k: (calib(L0[k], ff, cfg["rho"], cfg["n_iter"], cfg["damping"], cfg.get("mode", "fold"))
                  if k in cfg.get("br", BR) else L0[k]) for k in BR}
    blend, G = gated(Lc, L0 if (cfg or {}).get("gate_raw") else Lc, yy, ff)
    M3lp = base_lp(G, clusters[rows]) if clusters is not None else None
    return dict(Lc=Lc, blend=blend, G=G, M3lp=M3lp)


C1 = dict(rho=0.35, n_iter=10, damping=0.5, br=BR, mode="fold")
GROUPS = {
    "BASE": None,
    "C1": C1,
    "C2": dict(C1, rho=1.0, n_iter=50),
    "D-deb": dict(C1, br=("deb",)),
    "D-nogate": dict(C1, gate_raw=True),
    "D-all": dict(C1, mode="all"),
    "D-ρ0.5": dict(C1, rho=0.5),
    "D-ρ0.7": dict(C1, rho=0.7),
}
JUDGED = ("C1",)


# ---------------------------------------------------------------- 도구
def dev(pred, yy):
    c, t = np.bincount(pred, minlength=K), np.bincount(yy, minlength=K)
    return np.abs(c - t).mean(), c.min(), c.max()


def dev_s(pred, yy):
    d, lo, hi = dev(pred, yy)
    return f"{d:5.1f} ({lo:3d}/{hi:3d})"


UPS = np.unique(PROMPT)
_rows = {u: np.where(PROMPT == u)[0] for u in UPS}
_rng = np.random.default_rng(0)  # boot()와 같은 방식: seed 0, 프롬프트 150개 복원 추출 1,000회
BOOT_IDX = [np.concatenate([_rows[u] for u in _rng.choice(UPS, len(UPS))]) for _ in range(1000)]


def boot(pa, pb):
    """프롬프트 단위 paired bootstrap: BA(pb) − BA(pa). 반환 (점 추정, 2.5%, 97.5%, P(Δ>0))."""
    d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT_IDX])
    return bas(y, pb) - bas(y, pa), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))


def boot_s(b):
    return f"{b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}] P>0 {b[3]:.3f}"


def fold_d(pa, pb):
    return [bas(y[FOLD == k], pb[FOLD == k]) - bas(y[FOLD == k], pa[FOLD == k]) for k in range(5)]


# ---------------------------------------------------------------- 0. 입력·군집
log(f"== 0. 입력과 군집 {el()}")
log(f"  지문 {N}개, fold별 행 수 {np.bincount(FOLD).tolist()}, 프롬프트 {len(UPS)}개")
log(f"  분기 온도 (보정 전, 전체 OOF NLL 최소): " + ", ".join(f"{k} {TEMP[k]}" for k in BR))
log(f"  원래 로짓 dtype: " + ", ".join(f"{k} {RAW[k].dtype}" for k in BR) + " -> 온도·정규화는 원래 dtype, 그 뒤 float64")
assert abs(sk_bas(y, L64["lora"].argmax(1)) - bas(y, L64["lora"].argmax(1))) < 1e-12, "bas != sklearn"
CL = topic_clusters(TEXT, CLUSTER_DISTANCE)
cl_fast = fast_clusters(TEXT, CLUSTER_DISTANCE)
n_cl = len(np.unique(CL))
log(f"  topic_clusters(거리 0.9) 묶음 {n_cl}개 (기대 197) | fast_clusters와 같은 분할: {same_partition(CL, cl_fast)} {el()}")
sizes = pd.Series(CL).value_counts()
log(f"  중심화 대상(크기 2~18) 지문 {sizes[(sizes >= 2) & (sizes <= 18)].sum()}개")

# ---------------------------------------------------------------- 1. 재현 점검
log(f"\n== 1. 재현 점검 (설계 3.6절) {el()}")
R = {"BASE": run(None, clusters=CL)}
P2 = {"BASE": R["BASE"]["G"].argmax(1)}
P3 = {"BASE": R["BASE"]["M3lp"].argmax(1)}
m2b, m3b = bas(y, P2["BASE"]), bas(y, P3["BASE"])
ok1 = abs(m2b - 0.6387) < 5e-5 and abs(m3b - 0.6586) < 5e-5
log(f"  (1) BASE M2(게이트 뒤 OOF BA) {m2b:.4f} (기대 0.6387), BASE M3(test 경로 OOF BA) {m3b:.4f} (기대 0.6586): {ok1}")
r32 = run(None, clusters=CL, L=L32)
p32 = r32["G"].argmax(1)
log(f"      참고: 원래 dtype 경로(블렌드 일부 float32) M2 {bas(y, p32):.4f}, M3 {bas(y, r32['M3lp'].argmax(1)):.4f} | "
    f"주 경로와 게이트 뒤 argmax가 다른 지문 {(p32 != P2['BASE']).sum()}개, "
    f"M3 argmax가 다른 지문 {(r32['M3lp'].argmax(1) != P3['BASE']).sum()}개")
d_raw = {k: dev(L64[k].argmax(1), y)[0] for k in BR}
exp_dev = dict(ng=34.1, lora=12.2, deb=44.4)
ok2 = all(round(d_raw[k], 1) == exp_dev[k] for k in BR)
log(f"  (2) 분기 단독 Dev(평균 |예측 수 − 정답 수|, 보정 전): "
    + ", ".join(f"{k} {d_raw[k]:.2f} (기대 {exp_dev[k]})" for k in BR) + f": {ok2}")
_lp = L64["deb"][FOLD == 0]
_b0 = sinkhorn_balance(_lp, 0.0, 10, 0.5) - _lp
r0 = run(dict(C1, rho=0.0), clusters=CL)
dG = np.abs(r0["G"] - R["BASE"]["G"]).max()
dM3 = np.abs(r0["M3lp"] - R["BASE"]["M3lp"]).max()
dL = max(np.abs(r0["Lc"][k] - L64[k]).max() for k in BR)
ok3 = dG <= 1e-9 and dM3 <= 1e-9 and np.abs(_b0).max() == 0.0
log(f"  (3) ρ 0 보정: sinkhorn bias 최대 |값| {np.abs(_b0).max():.1e} (0이어야 함), 보정 뒤 L_k 최대 차이 {dL:.1e}, "
    f"게이트 뒤 점수 최대 차이 {dG:.1e}, M3 점수 최대 차이 {dM3:.1e} (atol 1e-9): {ok3}")
rn = run(None, clusters=CL, L={k: log_softmax(L64[k], axis=1) for k in BR})
pn, pn3 = rn["G"].argmax(1), rn["M3lp"].argmax(1)
log(f"      수치 잡음 참고: BASE 입력 L_k에 log_softmax만 다시 걸면(행마다 최대 "
    f"{max(np.abs(log_softmax(L64[k], axis=1) - L64[k]).max() for k in BR):.1e} 이동) 게이트 뒤 점수 최대 차이 "
    f"{np.abs(rn['G'] - R['BASE']['G']).max():.1e}, M2 {bas(y, pn):.4f} (argmax 다른 지문 {(pn != P2['BASE']).sum()}개), "
    f"M3 {bas(y, pn3):.4f} (다른 지문 {(pn3 != P3['BASE']).sum()}개)")
ok0 = n_cl == 197
if not (ok0 and ok1 and ok2 and ok3):
    log(f"  묶음 197개: {ok0}")
    fail("재현 점검")
log(f"  재현 점검 통과 {el()}")

# ---------------------------------------------------------------- 2. 군별 결과
log(f"\n== 2. 군별 계산 {el()}")
for g, cfg in GROUPS.items():
    if g == "BASE":
        continue
    R[g] = run(cfg, clusters=CL)
    P2[g], P3[g] = R[g]["G"].argmax(1), R[g]["M3lp"].argmax(1)
    log(f"  {g:9s} M2 {bas(y, P2[g]):.4f} | M3 {bas(y, P3[g]):.4f} {el()}")

B2, B3, FD2, FD3 = {}, {}, {}, {}
log(f"\n== 3. 군별 요약 (Δ = 군 − BASE, 프롬프트 150개 단위 paired bootstrap 1,000회 seed 0: 점 추정 [95% 구간] P(Δ>0)) {el()}")
log(f"  {'군':9s} {'블렌드 BA':>9s} {'M2':>7s} {'M3':>7s} | M2 Δ [95%] P | M3 Δ [95%] P | M2 양수 fold | M3 양수 fold")
for g in GROUPS:
    bl = bas(y, R[g]["blend"].argmax(1))
    if g == "BASE":
        log(f"  {g:9s} {bl:9.4f} {bas(y, P2[g]):7.4f} {bas(y, P3[g]):7.4f} |")
        continue
    B2[g], B3[g] = boot(P2["BASE"], P2[g]), boot(P3["BASE"], P3[g])
    FD2[g], FD3[g] = fold_d(P2["BASE"], P2[g]), fold_d(P3["BASE"], P3[g])
    log(f"  {g:9s} {bl:9.4f} {bas(y, P2[g]):7.4f} {bas(y, P3[g]):7.4f} | {boot_s(B2[g])} | {boot_s(B3[g])} | "
        f"{sum(d > 0 for d in FD2[g])}/5 | {sum(d > 0 for d in FD3[g])}/5")

log(f"\n== 4. 군별 상세 {el()}")
for g in GROUPS:
    if g == "BASE":
        continue
    log(f"  [{g}]")
    log(f"    fold별 M2 Δ: " + ", ".join(f"{d:+.4f}" for d in FD2[g]))
    log(f"    fold별 M3 Δ: " + ", ".join(f"{d:+.4f}" for d in FD3[g]))
    for nm, P in (("게이트 뒤(M2)", P2), ("M3 최종", P3)):
        ch = P["BASE"] != P[g]
        log(f"    {nm} 예측이 바뀐 지문 {ch.sum()}개 | 고침 {(ch & (P[g] == y)).sum()}, 망침 {(ch & (P['BASE'] == y)).sum()}")
    rc = [(LABELS[i], (P2[g][y == i] == i).mean() - (P2["BASE"][y == i] == i).mean()) for i in range(K)]
    rc = [(l, d) for l, d in rc if abs(d) >= 0.01]
    log("    라벨별 recall 변화 (게이트 뒤, |변화| ≥ 0.01): " + (", ".join(f"{l} {d:+.3f}" for l, d in rc) or "없음"))

# ---------------------------------------------------------------- 5. Dev, M1, 수렴
log(f"\n== 5. Dev 표: 평균 |예측 수 − 정답 수| (18라벨 평균), 괄호는 예측 수 최소/최대. 라벨당 정답 수 {np.bincount(y).min()}~{np.bincount(y).max()} {el()}")
log(f"  {'군':9s} | " + " | ".join(f"{k:>13s}" for k in BR) + f" | {'블렌드':>13s} | {'게이트 뒤':>13s} | {'M3 최종':>13s}")
for g in GROUPS:
    log(f"  {g:9s} | " + " | ".join(dev_s(R[g]["Lc"][k].argmax(1), y) for k in BR)
        + f" | {dev_s(R[g]['blend'].argmax(1), y)} | {dev_s(P2[g], y)} | {dev_s(P3[g], y)}")
log("  (BASE 줄의 분기 칸 = 보정 전, 다른 군의 분기 칸 = 그 군의 보정 뒤. 보정하지 않는 분기는 보정 전과 같음)")
log(f"\n  분기 단독 BA (M1, argmax): 보정 전 → 군별 보정 뒤")
log(f"  {'군':9s} | " + " | ".join(f"{k:>6s}" for k in BR))
for g in GROUPS:
    log(f"  {g:9s} | " + " | ".join(f"{bas(y, R[g]['Lc'][k].argmax(1)):6.4f}" for k in BR))


def softmax(a):
    e = np.exp(a - a.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


log(f"\n  보정 뒤 softmax 평균과 균등(1/18 = {1 / K:.4f})의 최대 |차이| (fold마다 계산한 값의 최대, D-all은 전체 행)")
for g in GROUPS:
    groups = [ALL] if (GROUPS[g] or {}).get("mode") == "all" else [np.where(FOLD == k)[0] for k in range(5)]
    log(f"  {g:9s} | " + " | ".join(
        f"{k} {max(np.abs(softmax(R[g]['Lc'][k][i]).mean(0) - 1 / K).max() for i in groups):.5f}" for k in BR))

# ---------------------------------------------------------------- 6. imb 진단
log(f"\n== 6. imb 진단 (설계 3.5절): 라벨마다 q ~ U(0.4, 1.0), 행마다 Bernoulli(q). seed 0~19 (np.random.default_rng(seed)). "
    f"온도 고정, fold 보정·게이트 LR은 남은 행으로, 군집은 전체 군집 라벨을 남은 행에 그대로 {el()}")


def imb_rep(seed):
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.4, 1.0, K)
    rows = np.where(rng.random(N) < q[y])[0]
    yy = y[rows]
    res = {"n": len(rows), "fold_min": int(np.bincount(FOLD[rows]).min())}
    for g in ("BASE", "C1"):
        r = run(GROUPS[g], rows=rows, clusters=CL)
        res[g] = (bas(yy, r["G"].argmax(1)), bas(yy, r["M3lp"].argmax(1)))
    return seed, res


with ProcessPoolExecutor(max_workers=N_JOBS, mp_context=get_context("fork")) as ex:
    IMB = dict(ex.map(imb_rep, range(20)))
log(f"  {'seed':>4s} {'행 수':>5s} {'fold 최소':>8s} | {'BASE M2':>7s} {'C1 M2':>7s} {'Δ':>7s} | {'BASE M3':>7s} {'C1 M3':>7s} {'Δ':>7s}")
dm2, dm3 = [], []
for s in range(20):
    r = IMB[s]
    d2, d3 = r["C1"][0] - r["BASE"][0], r["C1"][1] - r["BASE"][1]
    dm2.append(d2)
    dm3.append(d3)
    log(f"  {s:4d} {r['n']:5d} {r['fold_min']:8d} | {r['BASE'][0]:7.4f} {r['C1'][0]:7.4f} {d2:+7.4f} | "
        f"{r['BASE'][1]:7.4f} {r['C1'][1]:7.4f} {d3:+7.4f}")
dm2, dm3 = np.array(dm2), np.array(dm3)
for nm, d in (("M2", dm2), ("M3", dm3)):
    log(f"  C1 − BASE {nm} Δ: 평균 {d.mean():+.4f}, 최소 {d.min():+.4f}, 최대 {d.max():+.4f}, Δ>0 비율 {np.mean(d > 0):.2f} ({(d > 0).sum()}/20)")
log(f"  imb 끝 {el()}")

# ---------------------------------------------------------------- 7. 조건
log(f"\n== 7. 설계 4장·5장 조건 (판정 대상 C1, 판정은 S2가 합니다) {el()}")
b2, fpos = B2["C1"], sum(d > 0 for d in FD2["C1"])
conds = [
    ("4장 채택 (a) M2 Δ ≥ +0.003", b2[0] >= 0.003, f"M2 Δ {b2[0]:+.4f}"),
    ("4장 채택 (b) P(Δ>0) ≥ 0.90", b2[3] >= 0.90, f"P {b2[3]:.3f}"),
    ("4장 채택 (c) 양수 fold ≥ 4", fpos >= 4, f"양수 fold {fpos}/5"),
    ("4장 기각 (a) M2 Δ ≤ 0", b2[0] <= 0, f"M2 Δ {b2[0]:+.4f}"),
    ("4장 기각 (b) P(Δ>0) < 0.70", b2[3] < 0.70, f"P {b2[3]:.3f}"),
    ("5장 후보 (1) M3 Δ ≥ 0", B3["C1"][0] >= 0, f"M3 Δ {B3['C1'][0]:+.4f}"),
    ("5장 후보 (2a) imb M2 평균 Δ ≥ 0", dm2.mean() >= 0, f"평균 {dm2.mean():+.4f}"),
    ("5장 후보 (2b) imb M3 평균 Δ ≥ 0", dm3.mean() >= 0, f"평균 {dm3.mean():+.4f}"),
]
for nm, v, s in conds:
    log(f"  {nm}: {'참' if v else '거짓'} ({s})")

# ---------------------------------------------------------------- 저장
save = {"y": y, "ids": z["ids"], "fold": FOLD, "clusters": CL, "imb_dM2": dm2, "imb_dM3": dm3}
for g in GROUPS:
    key = g.replace("ρ", "rho").replace("-", "_")
    save[f"M2_{key}"] = R[g]["G"]
    save[f"M3_{key}"] = R[g]["M3lp"]
np.savez_compressed(OUT / "scores.npz", **save)
log(f"\n  저장: {OUT / 'scores.npz'} (키 M2_<군>, M3_<군> = 게이트 뒤 점수, test 경로 점수 행렬) {el()}")
log("### H5 평가 끝")
