"""실험 11-H10 평가 (design.md 3.2~3.5절, 4·5장). CPU만 씁니다. torch는 쓰지 않습니다(피처 npz만 읽음).

동결 DeBERTa Stage 1 평균 풀링 피처(feat, 1024차원) 위에 fold 밖 LR(fr 분기)을 학습하고 네 번째 분기로 섞습니다.
  blend_w = (1 − w) · (0.2·L_ng + 0.6·L_lora + 0.2·L_deb) + w · L_fr,   L_fr = lsm(S_fr, T_fr), T_fr = best_t(S_fr)
회사 게이트는 v10 그대로입니다(1순위 회사 판단·질량 보존은 blend_w로, 게이트 LR 입력은 ng·lora·deb 셋, fold 밖 학습).

- v10 블렌드·게이트, best_t, lsm, boot는 analysis_hard_pairs/ngram_source_balance_eval.py와 같은 계산(H7 h7_eval.py에서 옮겨 씀).
  게이트의 회사별 특화 LR은 입력(gate_keys의 분기)에만 달려 있고 블렌드와 무관하므로, 입력이 같은 군끼리는 한 번 계산해 같이 씁니다
  (다시 계산해도 같은 값입니다. 재현 점검 2·3이 확인합니다).
- 후처리(topic_clusters, sinkhorn_balance, base_lp)와 fast_clusters는 H1 common.py를 import합니다. G2는 H6 gamma_cell.py.
- m 시나리오 규칙은 H7 h7_eval.py(원본 H1 sim.py)와 같은 코드, 난수 default_rng([crc32(이름), seed]).

사용: .venv/bin/python -I -W ignore analysis_v11/H10_deb_feat_lr/h10_eval.py
      옵션(점검용): --feats <가짜 피처 npz> --out <다른 경로> --checks-only --no-diag --R 20 --scen m6,m3 --n-jobs 4
"""
import argparse
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import log_softmax, logsumexp
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_assign"))
from common import (CLUSTER_DISTANCE, IX, K, LABELS, ROOT, SINKHORN, SINKHORN_MIN_ROWS, bas, base_lp,  # noqa: E402
                    fast_clusters, same_partition, sinkhorn_balance, topic_clusters)

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--feats", default=str(ROOT / "out/v11/H10/feats_stage1_train.npz"))
ap.add_argument("--out", default=str(ROOT / "out/v11/H10"))
ap.add_argument("--checks-only", action="store_true")
ap.add_argument("--no-diag", action="store_true", help="점검용: D-C·D-layer를 건너뜀")
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--n-jobs", type=int, default=4)
args = ap.parse_args()

FAIL = "### H10 평가 실패"
DONE = "### H10 평가 끝"
H1_LOG = ROOT / "analysis_v11/H1_assign/logs/sim.log"

FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
W_C1 = 0.2
W_N1 = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
W_DIAG = (0.05, 0.1, 0.15, 0.3)
LAYER_DIAG = (8, 12, 16, 20)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


# ---------------------------------------------------------------- 입력
z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
z4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
zf = np.load(args.feats, allow_pickle=True)
zs1 = np.load(ROOT / "analysis_hard_pairs/out/deb_stage1_train_logits.npz", allow_pickle=True)
y, fold, prompt = z4["y"], z4["fold"], z4["prompt_id"]
N = len(y)
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
NG, LORA, DEB = z10["ng_logits"], z10["lora_logits"], z10["deb_logits"]
FEAT = zf["feat"].astype(np.float64)
HEAD = zf["head_logits"].astype(np.float64)
DEPTHS = [int(d) for d in zf["depths"]]


# ---------------------------------------------------------------- ngram_source_balance_eval.py와 같은 함수
def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s):
    return GRID[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in GRID]))]


# ---------------------------------------------------------------- fr 분기 (design 3.2절, 단계 B 노트북 셀이 같은 코드를 씀)
def _fit_apply(X, y, tr, ap_rows, C):
    """표준화는 tr 행으로만 맞추고, LogisticRegression(C, max_iter=5000)(lbfgs, 다항, 표본 가중치 없음)을 tr에 학습해 ap_rows에 적용.
    log 확률은 log_softmax(decision_function)로 냅니다 (predict_log_proba와 같은 값, 확률 0에서 −inf가 되는 것만 막음)."""
    sc = StandardScaler().fit(X[tr])
    m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X[tr]), y[tr])
    assert list(m.classes_) == list(range(K))
    return log_softmax(m.decision_function(sc.transform(X[ap_rows])), axis=1), int(np.max(m.n_iter_))


def fit_fr(X, y, fold, c_grid=C_GRID, n_jobs=1, all_outer=False):
    """fold k마다: A_k = fold ≠ k에서 내부 4-fold(남은 fold 하나씩 빼기)로 C마다 내부 OOF를 만들고 평균 NLL이 가장 작은 C_k를 고름
    (같으면 작은 C). C_k로 A_k 전체에 다시 학습해 B_k = fold == k에 적용.
    반환 dict: S (OOF log 확률 [N, K]), C_k (fold 0~4), inner_nll [5, len(c_grid)], S_byC (all_outer일 때 C마다 고정한 OOF), n_noconv.
    fit은 서로 독립이라 joblib로 병렬 처리합니다 (BLAS 1스레드면 순서와 무관하게 같은 값)."""
    c_grid = tuple(sorted(c_grid))
    ks = sorted(np.unique(fold).tolist())
    tasks = []  # (종류, k, j, C)
    for k in ks:
        for j in ks:
            if j != k:
                for C in c_grid:
                    tasks.append(("in", k, j, C))
        if all_outer:
            for C in c_grid:
                tasks.append(("out", k, None, C))

    def rows(kind, k, j):
        if kind == "in":
            return np.where((fold != k) & (fold != j))[0], np.where(fold == j)[0]
        return np.where(fold != k)[0], np.where(fold == k)[0]

    res = Parallel(n_jobs=n_jobs)(delayed(_fit_apply)(X, y, *rows(kd, k, j), C) for kd, k, j, C in tasks)
    R = {t: r for t, r in zip(tasks, res)}
    n_noconv = sum(int(r[1] >= 5000) for r in res)
    inner_nll = np.zeros((len(ks), len(c_grid)))
    C_k = []
    for ki, k in enumerate(ks):
        for ci, C in enumerate(c_grid):
            nll = []
            for j in ks:
                if j != k:
                    b = np.where(fold == j)[0]
                    nll.append(-R[("in", k, j, C)][0][np.arange(len(b)), y[b]])
            inner_nll[ki, ci] = float(np.concatenate(nll).mean())
        C_k.append(c_grid[int(np.argmin(inner_nll[ki]))])  # argmin은 같은 값이면 앞(작은 C)을 고름
    S = np.zeros((len(y), K))
    S_byC = {C: np.zeros((len(y), K)) for C in c_grid} if all_outer else None
    final = []
    for ki, k in enumerate(ks):
        a, b = rows("out", k, None)
        if all_outer:
            for C in c_grid:
                S_byC[C][b] = R[("out", k, None, C)][0]
            S[b] = S_byC[C_k[ki]][b]
        else:
            final.append((k, b, C_k[ki]))
    if not all_outer:
        res2 = Parallel(n_jobs=n_jobs)(delayed(_fit_apply)(X, y, *rows("out", k, None), C) for k, _, C in final)
        for (k, b, _), r in zip(final, res2):
            S[b] = r[0]
            n_noconv += int(r[1] >= 5000)
    return dict(S=S, C_k=C_k, inner_nll=inner_nll, S_byC=S_byC, n_noconv=n_noconv, c_grid=c_grid)


def blend_fr(L, L_fr, w):
    """design 3.3절 블렌드. w는 스칼라 또는 행마다의 값 [N]. 단계 B 노트북 셀이 같은 코드를 씀."""
    base = sum(FIXED[k] * L[k] for k in FIXED)
    if L_fr is None:
        return base
    w = np.asarray(w, dtype=float)
    if w.ndim == 1:
        w = w[:, None]
    return (1 - w) * base + w * L_fr


# ---------------------------------------------------------------- v10 회사 게이트 (gated()와 같은 계산을 두 단계로 나눔)
def gate_spec(L, gate_keys=("ng", "lora", "deb")):
    """회사별 특화 LR의 fold 밖 log 확률. L: 온도 보정한 분기 log 확률 dict."""
    spec, spec_acc = {}, {}
    for name, cols in FAMILIES.items():
        feat = np.hstack([L[k][:, cols] for k in gate_keys])
        s = np.zeros((len(y), len(cols)))
        for a, b in folds:
            r = a[np.isin(y[a], cols)]
            s[b] = LogisticRegression(C=1.0, max_iter=3000).fit(
                feat[r], np.searchsorted(cols, y[r])).predict_log_proba(feat[b])
        inC = np.isin(y, cols)
        spec_acc[name] = float((s[inC].argmax(1) == np.searchsorted(cols, y[inC])).mean())
        spec[name] = s
    return spec, spec_acc


def apply_gate(blend, spec):
    out = blend.copy()
    for name, cols in FAMILIES.items():
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec[name], axis=1) + mass
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
    return out


def gated_direct(L, gate_keys=("ng", "lora", "deb")):
    """ngram_source_balance_eval.py gated()를 한 번에 (재현 점검 2용)."""
    blend = sum(FIXED[k] * L[k] for k in FIXED)
    spec, _ = gate_spec(L, gate_keys)
    return blend, apply_gate(blend, spec)


T_NG, T_LORA, T_DEB = best_t(NG), best_t(LORA), best_t(DEB)
L3 = {"ng": lsm(NG, T_NG), "lora": lsm(LORA, T_LORA), "deb": lsm(DEB, T_DEB)}

# ---------------------------------------------------------------- 텍스트(군집)
csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
train = pd.read_csv(csv).set_index("id").loc[z10["ids"]].reset_index()
assert (train.model.map(IX).values == y).all()
TEXT = train.text.values
PROMPT = train.prompt_id.values
ALL = np.arange(N)


def main():
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"== 0. 입력 {el()}")
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(prompt))}개, fold {np.bincount(fold).tolist()}")
    log(f"  피처 {args.feats}: feat {zf['feat'].shape} {zf['feat'].dtype}, feat_layers {zf['feat_layers'].shape} "
        f"{zf['feat_layers'].dtype} (깊이 {DEPTHS}), head_logits {zf['head_logits'].shape}")
    log(f"  분기 온도 (전체 OOF NLL 최소, GRID {GRID}): n-gram {T_NG}, LoRA {T_LORA}, DeBERTa {T_DEB}")
    log(f"  LR: StandardScaler(fold 밖) → LogisticRegression(C, max_iter=5000), C 격자 {C_GRID} (nested 내부 4-fold NLL), "
        f"joblib n_jobs {args.n_jobs}")

    # ------------------------------------------------------------ 재현 점검 1~3 (design 3.5절)
    log(f"\n== 1. 재현 점검 (design 3.5절) {el()}")
    same_y = bool((z10["y"] == y).all())
    same_ids = bool((zf["ids"] == z10["ids"]).all())
    same_fold_len = len(fold) == len(z10["y"]) == len(zf["ids"])
    csv_ids = pd.read_csv(csv).id.values
    same_csv = bool((z10["ids"] == csv_ids).all())
    ok1 = same_y and same_ids and same_fold_len and same_csv
    log(f"  점검 1: y가 oof_v10·oof_v4에서 같음 {same_y}, 행 수가 oof_v4 fold·oof_v10·피처에서 같음 {same_fold_len}, "
        f"피처 ids = oof_v10 ids {same_ids}, oof_v10 ids = train.csv 순서 {same_csv} -> {'통과' if ok1 else '실패'}")
    d_s1 = float(np.abs(zf["head_logits"] - zs1["logits"]).max())
    n_s1 = int((zf["head_logits"].argmax(1) != zs1["logits"].argmax(1)).sum())
    log(f"          참고: 피처 npz head_logits − S1 deb_stage1_train_logits.npz 최대 절대 차이 {d_s1:.3g}, argmax 다름 {n_s1}개, "
        f"Stage 1 헤드 argmax BA {bas(y, HEAD.argmax(1)):.4f}")

    blend_direct, G_direct = gated_direct(L3)
    SPEC3, SPEC3_ACC = gate_spec(L3)
    blend_base = blend_fr(L3, None, 0.0)
    G_base = apply_gate(blend_base, SPEC3)
    split_same = bool(np.array_equal(G_base, G_direct) and np.array_equal(blend_base, blend_direct))
    cl_slow = topic_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    cl_fast = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    part_ok = same_partition(cl_slow, cl_fast)
    m2_base = bas(y, G_base.argmax(1))
    m3_base = bas(y, base_lp(G_base, cl_slow).argmax(1))
    ok2 = f"{m2_base:.4f}" == "0.6387" and f"{m3_base:.4f}" == "0.6586" and split_same
    log(f"  점검 2: BASE M2 (게이트 뒤 argmax OOF BA) {m2_base:.4f} (기대 0.6387), BASE M3 (test 경로 OOF BA: topic_clusters "
        f"거리 0.9 묶음 {len(np.unique(cl_slow))}개, 중심화 0.5 → Sinkhorn) {m3_base:.4f} (기대 0.6586) | 게이트를 두 단계로 나눈 계산 = "
        f"gated() 한 번 계산 (비트까지) {split_same} -> {'통과' if ok2 else '실패'} | fast_clusters와 topic_clusters 분할 같음 {part_ok}")

    # fr 분기 (C1의 L_fr). 점검 3에 필요하므로 여기서 학습
    log(f"\n  fr 분기 학습 (feat, nested C, D-C용 고정 C OOF 포함) {el()}")
    FR = fit_fr(FEAT, y, fold, C_GRID, n_jobs=args.n_jobs, all_outer=True)
    T_FR = best_t(FR["S"])
    L_FR = lsm(FR["S"], T_FR)
    assert np.isfinite(L_FR).all()
    log(f"  fr 학습 끝 {el()} | 수렴 안 한 fit (n_iter = 5000) {FR['n_noconv']}개")

    blend0 = blend_fr(L3, L_FR, 0.0)
    G0 = apply_gate(blend0, SPEC3)
    bit3 = bool(np.array_equal(blend0, blend_base))
    n3 = int((G0.argmax(1) != G_base.argmax(1)).sum())
    ok3 = bit3 and n3 == 0
    log(f"  점검 3: w = 0을 섞기 경로로 계산한 blend_w가 BASE 블렌드와 비트까지 같음 {bit3}, 게이트 뒤 argmax가 BASE와 다른 지문 {n3}개 "
        f"(기준 0) -> {'통과' if ok3 else '실패'}")
    if not (ok1 and ok2 and ok3 and part_ok):
        log(f"{FAIL}: 재현 점검")
        sys.exit(2)
    if args.checks_only:
        log(f"  --checks-only: 점검 1~3만 돌렸습니다 (점검 4는 m 시나리오 뒤). {el()}")
        return

    # ------------------------------------------------------------ 군 계산
    log(f"\n== 2. 군 계산 {el()}")
    log("  fr nested C: fold별 내부 OOF 평균 NLL (C = " + " / ".join(f"{c:g}" for c in FR["c_grid"]) + ") → 고른 C_k")
    for k in range(5):
        log(f"    fold {k}: " + " / ".join(f"{v:.4f}" for v in FR["inner_nll"][k]) + f" → C_{k} = {FR['C_k'][k]:g}")
    log(f"  C1 C_k (fold 0~4): {[float(c) for c in FR['C_k']]}, T_fr {T_FR}")

    def arm(blend, spec, spec_acc, L_fr, T_fr, C_k, w, full=True):
        return dict(blend=blend, G=apply_gate(blend, spec), spec_acc=spec_acc, L_fr=L_fr, T_fr=T_fr, C_k=C_k, w=w, full=full)

    ARMS = {"BASE": arm(blend_base, SPEC3, SPEC3_ACC, None, None, None, 0.0)}
    ARMS["C1"] = arm(blend_fr(L3, L_FR, W_C1), SPEC3, SPEC3_ACC, L_FR, T_FR, FR["C_k"], W_C1)
    # N1: fold k 밖 행에서 게이트 전 blend_w argmax BA가 가장 높은 w (같으면 작은 w)
    BW = {w: blend_fr(L3, L_FR, w) for w in W_N1}
    w_row = np.zeros(N)
    w_k, sel_tab = [], []
    for k, (a, b) in enumerate(folds):
        scores = {w: bas(y[a], BW[w][a].argmax(1)) for w in W_N1}
        best = W_N1[0]
        for w in W_N1[1:]:
            if scores[w] > scores[best]:
                best = w
        w_k.append(best)
        sel_tab.append(scores)
        w_row[b] = best
    ARMS["N1"] = arm(blend_fr(L3, L_FR, w_row), SPEC3, SPEC3_ACC, L_FR, T_FR, FR["C_k"], list(w_k))
    log("  N1 fold k 밖 행의 게이트 전 blend_w argmax BA (w = " + " / ".join(f"{w}" for w in W_N1) + ") → 고른 w_k:")
    for k in range(5):
        log(f"    fold {k}: " + " / ".join(f"{sel_tab[k][w]:.4f}" for w in W_N1) + f" → w_{k} = {w_k[k]}")
    log(f"  N1 고른 w_k (fold 0~4): {w_k}")
    for w in W_DIAG:
        ARMS[f"D-w{w}"] = arm(blend_fr(L3, L_FR, w), SPEC3, SPEC3_ACC, L_FR, T_FR, FR["C_k"], w)
    T_HEAD = best_t(HEAD)
    L_HEAD = lsm(HEAD, T_HEAD)
    ARMS["D-head"] = arm(blend_fr(L3, L_HEAD, W_C1), SPEC3, SPEC3_ACC, L_HEAD, T_HEAD, None, W_C1)
    SPEC4, SPEC4_ACC = gate_spec(dict(L3, fr=L_FR), ("ng", "lora", "deb", "fr"))
    ARMS["D-gate4"] = arm(ARMS["C1"]["blend"], SPEC4, SPEC4_ACC, L_FR, T_FR, FR["C_k"], W_C1)
    log(f"  C1·N1·D-w·D-head·D-gate4 끝 {el()}")
    LAYER_FR = {}
    if not args.no_diag:
        for C in C_GRID:
            S = FR["S_byC"][C]
            T = best_t(S)
            Lc = lsm(S, T)
            ARMS[f"D-C{C:g}"] = arm(blend_fr(L3, Lc, W_C1), SPEC3, SPEC3_ACC, Lc, T, [C] * 5, W_C1, full=False)
        log(f"  D-C 끝 {el()}")
        FL = zf["feat_layers"]
        layer_sets = {f"D-layer{d}": FL[:, DEPTHS.index(d)].astype(np.float64) for d in LAYER_DIAG}
        layer_sets["D-layer평균"] = FL.astype(np.float64).mean(1)
        for nm, X in layer_sets.items():
            r = fit_fr(X, y, fold, C_GRID, n_jobs=args.n_jobs)
            T = best_t(r["S"])
            Lc = lsm(r["S"], T)
            LAYER_FR[nm] = (r, T, Lc)
            ARMS[nm] = arm(blend_fr(L3, Lc, W_C1), SPEC3, SPEC3_ACC, Lc, T, r["C_k"], W_C1, full=False)
            log(f"  {nm} 끝 (C_k {[float(c) for c in r['C_k']]}, T {T}, 수렴 안 한 fit {r['n_noconv']}개) {el()}")
    NAMES = list(ARMS)

    for nm, A in ARMS.items():
        A["p1"] = A["L_fr"].argmax(1) if A["L_fr"] is not None else None
        A["pb"] = A["blend"].argmax(1)
        A["p2"] = A["G"].argmax(1)
        A["M1"] = bas(y, A["p1"]) if A["p1"] is not None else np.nan
        A["Mb"] = bas(y, A["pb"])
        A["M2"] = bas(y, A["p2"])
        if A["full"]:
            A["M3lp"] = base_lp(A["G"], cl_slow)
            A["p3"] = A["M3lp"].argmax(1)
            A["M3"] = bas(y, A["p3"])
        else:
            A["M3"] = np.nan
    log(f"  M3 후처리 끝 {el()}")

    # ------------------------------------------------------------ m 시나리오 (design 3.4절, H7 h7_eval.py와 같은 코드)
    SIM_ARMS = ["BASE", "C1", "N1"]
    G_ALL = {a: ARMS[a]["G"] for a in SIM_ARMS}
    _ns = dict(np=np)
    exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
    G2_FN, center_gamma = _ns["GAMMA_FNS"]["G2"], _ns["center_by_cluster_gamma"]

    def post_g2(S, cl):
        lp = center_gamma(S, cl, G2_FN)
        if len(S) >= SINKHORN_MIN_ROWS:
            lp = sinkhorn_balance(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
        return lp

    POSTS = {"T-v10": base_lp, "T-G2": post_g2}
    SCEN = {}

    def scen(name, group, R1=False):
        def deco(f):
            SCEN[name] = (group, f, R1)
            return f
        return deco

    PROMPTS = np.unique(PROMPT)
    P_ROWS = {p: np.where(PROMPT == p)[0] for p in PROMPTS}

    def sub_m(rng, m):
        keep = []
        for p in PROMPTS:
            mm = m(rng) if callable(m) else m
            r = P_ROWS[p]
            keep.append(rng.choice(r, min(mm, len(r)), replace=False))
        return np.sort(np.concatenate(keep))

    def plain(rows):
        return dict(rows=rows, yy=y[rows])

    for m in (12, 9, 6, 3):
        scen(f"m{m}", "P")(lambda rng, m=m: plain(sub_m(rng, m)))
    scen("m18", "P", R1=True)(lambda rng: plain(ALL.copy()))
    scen("mvar", "P")(lambda rng: plain(sub_m(rng, lambda r: int(r.integers(2, 19)))))

    @scen("imb", "P")
    def _imb(rng):
        q = rng.uniform(0.4, 1.0, K)
        return plain(np.where(rng.random(N) < q[y])[0])

    scen("m2", "H")(lambda rng: plain(sub_m(rng, 2)))

    ORDER = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2"]
    assert set(ORDER) == set(SCEN)
    if args.scen:
        want = args.scen.split(",")
        assert all(s in SCEN for s in want), f"모르는 시나리오: {want}"
        ORDER = [s for s in ORDER if s in want]
    FULL = len(ORDER) == len(SCEN) and args.R == 20 and not args.no_diag

    def make(name, seed):
        rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
        return SCEN[name][1](rng)

    log(f"\n== 3. m 시나리오 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18은 R = 1; 군 {SIM_ARMS} × 후처리 {list(POSTS)}) {el()}")
    recs = []
    for name in ORDER:
        group, _, r1 = SCEN[name]
        for seed in range(1 if r1 else args.R):
            d = make(name, seed)
            rows, yy = d["rows"], d["yy"]
            cl = fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE)
            rec = dict(scen=name, group=group, seed=seed, n=len(rows), n_clusters=len(np.unique(cl)))
            preds = {}
            for pn, fn in POSTS.items():
                for a in SIM_ARMS:
                    preds[(pn, a)] = fn(G_ALL[a][rows], cl).argmax(1)
                    rec[f"ba_{pn}_{a}"] = bas(yy, preds[(pn, a)])
                for a in SIM_ARMS[1:]:
                    rec[f"d_{pn}_{a}"] = rec[f"ba_{pn}_{a}"] - rec[f"ba_{pn}_BASE"]
                    ch = preds[(pn, a)] != preds[(pn, "BASE")]
                    rec[f"chg_{pn}_{a}"] = int(ch.sum())
                    rec[f"fix_{pn}_{a}"] = int((ch & (preds[(pn, a)] == yy)).sum())
                    rec[f"brk_{pn}_{a}"] = int((ch & (preds[(pn, "BASE")] == yy)).sum())
            for a in SIM_ARMS:  # 참고: G2 후처리 − v10 후처리 BASE
                rec[f"d_G2vsV10_{a}"] = rec[f"ba_T-G2_{a}"] - rec["ba_T-v10_BASE"]
            recs.append(rec)
        log(f"  {name:6s} 끝 {el()}")
    df = pd.DataFrame(recs)
    csv_path = out_dir / "sim_runs.csv"
    df.to_csv(csv_path, index=False)
    log(f"  반복별 값: {csv_path} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # 재현 점검 4
    log(f"\n== 4. 재현 점검 4: BASE (T-v10) 평균 BA vs H1 sim.log 1-2절 BASE 열 {el()}")
    lines = H1_LOG.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, s in enumerate(lines) if s.startswith("-- 1-2."))
    i1 = next(i for i, s in enumerate(lines) if s.startswith("-- 1-3."))
    ref = {}
    for s in lines[i0 + 1:i1]:
        t = s.split()
        if len(t) >= 3 and t[1] in ("[P]", "[H]", "[S]"):
            ref[t[0]] = t[2]
    ok4 = True
    for name in ORDER:
        mine = f"{agg.get_group(name)['ba_T-v10_BASE'].mean():.4f}"
        if SCEN[name][2] or args.R == 20:
            same = mine == ref.get(name)
            ok4 &= same
            log(f"  {name:6s} BASE 평균 BA {mine} | sim.log {ref.get(name)} | {'같음' if same else '다름'}")
        else:
            log(f"  {name:6s} BASE 평균 BA {mine} | sim.log {ref.get(name)} | R = {args.R}라 비교 안 함")
    log(f"  점검 4 -> {'통과' if ok4 else '실패'}")
    if not ok4:
        log(f"{FAIL}: 재현 점검")
        sys.exit(2)

    # ------------------------------------------------------------ 저장
    FULL_ARMS = [a for a in NAMES if ARMS[a]["full"]]
    extra = {}
    for nm, (r, T, Lc) in LAYER_FR.items():
        extra[f"L_fr_{nm}"] = Lc
        extra[f"C_k_{nm}"] = np.array(r["C_k"])
    np.savez_compressed(out_dir / "scores.npz", y=y, ids=z10["ids"], fold=fold, arms=np.array(NAMES),
                        L_fr=L_FR, S_fr=FR["S"], T_fr=T_FR, C_k=np.array(FR["C_k"]), inner_nll=FR["inner_nll"],
                        c_grid=np.array(FR["c_grid"]), N1_w_k=np.array(w_k), L_head=L_HEAD, T_head=T_HEAD,
                        **{f"G_{a}": ARMS[a]["G"] for a in NAMES}, **{f"M3lp_{a}": ARMS[a]["M3lp"] for a in FULL_ARMS},
                        **extra)
    log(f"  군별 게이트 뒤 점수 G_<군>, M3 점수 M3lp_<군>, L_fr, S_fr, C_k: {out_dir / 'scores.npz'}")

    # ------------------------------------------------------------ 결과: OOF 지표
    log(f"\n== 5. 군별 OOF 지표 (M1 fr 분기 단독 argmax BA, Mb 게이트 전 blend_w argmax BA, M2 게이트 뒤 argmax BA, "
        f"M3 test 경로 OOF BA) {el()}")
    log(f"  참고: 분기 단독 argmax OOF BA ng {bas(y, NG.argmax(1)):.4f}, lora {bas(y, LORA.argmax(1)):.4f}, "
        f"deb {bas(y, DEB.argmax(1)):.4f}, Stage 1 헤드 {bas(y, HEAD.argmax(1)):.4f}")
    log(f"  {'군':12s} {'w':>14s} {'T_fr':>5s} {'M1':>7s} {'Mb':>7s} {'M2':>7s} {'M3':>7s}  C_k")
    for a in NAMES:
        A = ARMS[a]
        ws = "fold별 " + ",".join(f"{v:g}" for v in A["w"]) if isinstance(A["w"], list) else f"{A['w']:g}"
        ck = "-" if A["C_k"] is None else str([float(c) for c in A["C_k"]])
        f = lambda v: "      -" if np.isnan(v) else f"{v:7.4f}"  # noqa: E731
        log(f"  {a:12s} {ws:>14s} {'-' if A['T_fr'] is None else A['T_fr']:>5} {f(A['M1'])} {f(A['Mb'])} {f(A['M2'])} "
            f"{f(A['M3'])}  {ck}")

    rng = np.random.default_rng(0)
    ups = np.unique(prompt)
    rows_u = {u: np.where(prompt == u)[0] for u in ups}
    BOOT = [np.concatenate([rows_u[u] for u in rng.choice(ups, len(ups))]) for _ in range(1000)]

    def boot_d(pa, pb):
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        return bas(y, pb) - bas(y, pa), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    log("\n-- 5-1. Δ = 군 − BASE: 점 추정 [프롬프트 150개 단위 paired bootstrap 1,000회 seed 0 95% 구간] P(Δ>0)")
    log(f"  {'군':12s} | {'Mb':^36s} | {'M2':^36s} | {'M3':^36s}")
    RES = {}
    for a in NAMES[1:]:
        cells = []
        for m in ("b", "2", "3"):
            if m == "3" and not ARMS[a]["full"]:
                cells.append("-")
                continue
            if m == "b" and not ARMS[a]["full"]:
                cells.append("-")
                continue
            r = boot_d(ARMS["BASE"][f"p{m}"], ARMS[a][f"p{m}"])
            RES[(a, m)] = r
            cells.append(f"{r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}] P {r[3]:.3f}")
        log(f"  {a:12s} | " + " | ".join(f"{c:36s}" for c in cells))

    FULL_DIFF = [a for a in NAMES[1:] if ARMS[a]["full"]]
    log("\n-- 5-2. fold별 M2 Δ (fold 행의 게이트 뒤 argmax BA 차이), 양수 fold 수 (Δ = 0은 양수 아님)")
    POS = {}
    for a in FULL_DIFF:
        dk = [bas(y[b], ARMS[a]["p2"][b]) - bas(y[b], ARMS["BASE"]["p2"][b]) for _, b in folds]
        POS[a] = int(sum(d > 0 for d in dk))
        log(f"  {a:12s} " + " ".join(f"{d:+.4f}" for d in dk) + f" | 양수 {POS[a]}/5")

    log("\n-- 5-3. 게이트 뒤 예측이 BASE와 달라진 지문 수 (고침 = 군이 맞음 / 망침 = BASE가 맞음)")
    pB = ARMS["BASE"]["p2"]
    for a in FULL_DIFF:
        p = ARMS[a]["p2"]
        ch = p != pB
        log(f"  {a:12s} 달라짐 {int(ch.sum()):4d} | 고침 {int((ch & (p == y)).sum()):3d}, 망침 {int((ch & (pB == y)).sum()):3d}")

    log("\n-- 5-4. 라벨별 recall 변화 (게이트 뒤, 군 − BASE, |변화| ≥ 0.01)")
    for a in FULL_DIFF:
        p = ARMS[a]["p2"]
        items = []
        for i in range(K):
            d = (p[y == i] == i).mean() - (pB[y == i] == i).mean()
            if abs(d) >= 0.01:
                items.append(f"{LABELS[i]} {d:+.3f}")
        log(f"  {a:12s} " + (", ".join(items) if items else "(없음)"))

    log("\n-- 5-5. 회사 안 정확도 (정답이 그 회사인 지문에서 회사 열 argmax가 맞는 비율): 게이트 뒤 | 특화 LR")
    log(f"  {'군':12s} " + " | ".join(f"{f:^15s}" for f in FAMILIES))
    for a in ["BASE"] + FULL_DIFF:
        cells = []
        for f, cols in FAMILIES.items():
            inC = np.isin(y, cols)
            acc = (ARMS[a]["G"][inC][:, cols].argmax(1) == np.searchsorted(cols, y[inC])).mean()
            cells.append(f"{acc:.3f} | {ARMS[a]['spec_acc'][f]:.3f}")
        log(f"  {a:12s} " + " | ".join(f"{c:^15s}" for c in cells))

    # ------------------------------------------------------------ 지문 겹침 F1~F5 (design 3.4절, C1의 fr)
    log(f"\n== 6. 지문 겹침 지표 (C1의 fr 분기 L_fr, T_fr {T_FR}) {el()}")
    p_fr = L_FR.argmax(1)
    pG = G_base.argmax(1)
    pG1 = ARMS["C1"]["p2"]
    others = {"BASE 블렌드(게이트 전)": blend_base.argmax(1), "BASE 게이트 뒤": pG, "L_deb": L3["deb"].argmax(1),
              "L_lora": L3["lora"].argmax(1), "Stage 1 헤드": HEAD.argmax(1)}
    log("  F1. 1순위 불일치율 (argmax(L_fr) ≠ argmax(·)인 지문 비율): "
        + ", ".join(f"{k} {float((p_fr != v).mean()):.3f}" for k, v in others.items()))
    wrongB = pG != y
    f2 = wrongB & (p_fr == y)
    log(f"  F2. BASE 게이트 뒤가 틀리고 fr이 맞힌 지문 {int(f2.sum())}개 (BASE 게이트 뒤 틀린 지문 {int(wrongB.sum())}개 중), "
        f"그중 C1 게이트 뒤가 맞힌 지문 {int((f2 & (pG1 == y)).sum())}개")
    f3 = (~wrongB) & (p_fr != y)
    log(f"  F3. BASE 게이트 뒤가 맞히고 fr이 틀린 지문 {int(f3.sum())}개, 그중 C1 게이트 뒤가 틀린 지문 {int((f3 & (pG1 != y)).sum())}개")
    cmp4 = {"L_deb": L3["deb"].argmax(1), "L_lora": L3["lora"].argmax(1), "Stage 1 헤드": HEAD.argmax(1), "fr": p_fr}
    log("  F4. BASE 게이트 뒤가 틀리고 그 분기가 맞힌 지문 수 (비교용): "
        + ", ".join(f"{k} {int((wrongB & (v == y)).sum())}" for k, v in cmp4.items()))
    lp_true = lambda L: L[np.arange(N), y]  # noqa: E731
    ref_lp = {"ng": L3["ng"], "lora": L3["lora"], "deb": L3["deb"], "Stage 1 헤드": L_HEAD}
    log("  F5. 정답 라벨 log 확률(온도 보정 뒤)의 지문 간 Spearman 상관, fr과: "
        + ", ".join(f"{k} {spearmanr(lp_true(L_FR), lp_true(v))[0]:.3f}" for k, v in ref_lp.items()))
    log(f"      참고: deb와 Stage 1 헤드 {spearmanr(lp_true(L3['deb']), lp_true(L_HEAD))[0]:.3f}, "
        f"deb와 lora {spearmanr(lp_true(L3['deb']), lp_true(L3['lora']))[0]:.3f}; "
        f"정답 평균 log 확률 fr {lp_true(L_FR).mean():.4f}, deb {lp_true(L3['deb']).mean():.4f}, "
        f"Stage 1 헤드 {lp_true(L_HEAD).mean():.4f}")

    # ------------------------------------------------------------ 결과: m 시나리오
    log(f"\n== 7. m 시나리오 결과{'' if FULL else ' — 일부 시나리오, R ≠ 20 또는 진단 생략이라 참고용'}")
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    SIMD = {}
    for pn in POSTS:
        log(f"\n-- 7-{list(POSTS).index(pn) + 1}. 후처리 {pn}"
            + (" (중심화 γ 0.5 고정 → Sinkhorn(지문 200개 이상) → argmax, 후보 조건에 씀)" if pn == "T-v10"
               else " (H6 γ(n_c) = 0.5 + 0.5·(n_c − 2)/16 → Sinkhorn → argmax, 참고)"))
        log(f"  평균 BA (반복 평균): {'시나리오':8s} " + " ".join(f"{a:>8s}" for a in SIM_ARMS))
        for name in ORDER:
            g = agg.get_group(name)
            log(f"    {name:6s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{pn}_{a}'].mean():8.4f}" for a in SIM_ARMS))
        log("  평균 Δ = 군 − BASE (같은 표본·같은 후처리): 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 | 달라짐 (고침/망침) 반복 평균")
        for name in ORDER:
            g = agg.get_group(name)
            cells = []
            for a in SIM_ARMS[1:]:
                dv = g[f"d_{pn}_{a}"]
                SIMD[(pn, name, a)] = float(dv.mean())
                cells.append(f"{a} {dv.mean():+.4f} [{dv.min():+.4f},{dv.max():+.4f}] {np.mean(dv > 0):.2f} | "
                             f"{g[f'chg_{pn}_{a}'].mean():6.1f} ({g[f'fix_{pn}_{a}'].mean():5.1f}/{g[f'brk_{pn}_{a}'].mean():5.1f})")
            log(f"    {name:6s} [{SCEN[name][0]}] " + "  ||  ".join(cells))
        for a in SIM_ARMS[1:]:
            dbar = float(np.mean([SIMD[(pn, s, a)] for s in P6])) if P6 else np.nan
            SIMD[(pn, "Pbar", a)] = dbar
            log(f"    {a} P 평균 Δ̄ (P 6개 시나리오 평균 Δ의 같은 가중 평균) {dbar:+.4f}")
    log("\n-- 7-3. 참고: T-G2 후처리 군 − T-v10 후처리 BASE (H6 G2와 함께 쓸 때의 합친 효과), 평균 Δ")
    for name in ORDER:
        g = agg.get_group(name)
        log(f"    {name:6s} " + " | ".join(f"{a}+G2 {g[f'd_G2vsV10_{a}'].mean():+.4f}" for a in SIM_ARMS))
    for a in SIM_ARMS:
        log(f"    {a}+G2 P 평균 Δ̄ {np.mean([agg.get_group(s)[f'd_G2vsV10_{a}'].mean() for s in P6]):+.4f}")

    # ------------------------------------------------------------ 판정 조건 (design 4·5장)
    log(f"\n== 8. 판정 조건 (design 4장, 실행 전 고정){'' if FULL else ' — 참고용 실행'} {el()}")
    d2, lo2, hi2, p2 = RES[("C1", "2")]
    dn1 = RES[("N1", "2")][0]
    c = [d2 >= 0.003, p2 >= 0.90, POS["C1"] >= 4, dn1 > 0]
    log(f"  (a) C1 M2 Δ (게이트 뒤 OOF BA, C1 − BASE) {d2:+.4f} ≥ +0.0030 -> {tf(c[0])}")
    log(f"  (b) C1 M2 bootstrap P(Δ>0) {p2:.3f} ≥ 0.90 -> {tf(c[1])}  (95% 구간 [{lo2:+.4f}, {hi2:+.4f}])")
    log(f"  (c) C1 fold별 M2 Δ > 0인 fold 수 {POS['C1']}/5 ≥ 4 -> {tf(c[2])}")
    log(f"  (d) N1 M2 Δ (점 추정) {dn1:+.4f} > 0 -> {tf(c[3])}  (N1 w_k {w_k})")
    rej = [d2 <= 0, p2 < 0.70]
    log(f"  기각 조건: C1 M2 Δ ≤ 0 {tf(rej[0])}, P < 0.70 {tf(rej[1])}")
    if all(c):
        concl = "채택 ((a)~(d) 모두 참)"
    elif any(rej):
        concl = "기각 (" + ", ".join(n for n, v in zip(["Δ ≤ 0", "P < 0.70"], rej) if v) + ")"
    else:
        concl = "보류 (채택 조건 가운데 거짓: " + ", ".join(n for n, v in zip("abcd", c) if not v) + ")"

    log("\n== 9. v11 후보 조건 (design 5장, 채택일 때만 씀)")
    dm3 = RES[("C1", "3")][0]
    pbar = SIMD.get(("T-v10", "Pbar", "C1"), np.nan)
    dimb = SIMD.get(("T-v10", "imb", "C1"), np.nan)
    k5 = [dm3 >= 0, pbar >= 0, dimb >= -0.003]
    log(f"  (1) C1 M3 Δ (test 경로 OOF BA) {dm3:+.4f} ≥ 0 -> {tf(k5[0])}")
    log(f"  (2) T-v10 C1 P 평균 Δ̄ {pbar:+.4f} ≥ 0 -> {tf(k5[1])}")
    log(f"  (3) T-v10 C1 imb 평균 Δ {dimb:+.4f} ≥ −0.0030 -> {tf(k5[2])}")
    if all(c):
        concl += ", 후보 조건 " + ("모두 참 → 후보 만듦" if all(k5) else "거짓 있음 → 채택(후보 없음)")
    log(f"\n  결론 후보 (design 4장 규칙, 판정은 S2): {concl}{'' if FULL else ' — 참고용 실행'}")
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
