"""실험 14-H27 P0a (design.md 2·3장). CPU만 씁니다. 대회 지문 원문은 출력하지 않습니다.

풀: H4 Stage 1b 230,950행 (analysis_v14/H23_topic_grl/topic_build.py의 load_s1b_pool, 고치지 않고 import).
    R4: id 순서 = out/v14/H23/topic/pool_topic.parquet, 묶음 = 그 파일의 bundle, 라벨별 행 수 = H4(H8 pool_meta 대조).
피처: 문체 27개 (analysis_intra_org/features.py의 FEATURES 순서, feats), log1p(clip(x, 0)) float64 (h7lib.stylo_from_features와 같은 식,
      float32로 내리지 않음 — 설계 2장 "float64"). 캐시 out/v14/H27/stylo27_{pool,train}.npy (4프로세스).
D (3.1): StandardScaler → LogisticRegression(C=1.0, max_iter=5000, lbfgs), 목표 train 1 / 풀 0.
    학습 가중치: train 행 1/2,699, 풀 행 1/(18 × n_label) (--sw-norm 배율; 아래 SW_NORM 참고). 5-fold 교차적합:
    train fold = oof_v4 fold, 풀 fold = 묶음 id(정렬)를 default_rng(0).permutation한 순위 mod 5.
A1·A2 (3.2), 가중치 규칙 3.3 (α ∈ 1, 0.75, 0.5, 0.25, 자르기 10, 18라벨 ESS/N ≥ 0.30), A3 ESS, A4 대리 효과(cross-fit, bootstrap),
R-a~R-e 기록, R7 교집합 점검.

사용법 (저장소 루트에서):
  .venv/bin/python -I -W ignore analysis_v14/H27_pool_iw/p0a_iw.py            # 본 실행 → out/v14/H27/
  .venv/bin/python -I -W ignore analysis_v14/H27_pool_iw/p0a_iw.py --sample 2000 --jobs 1   # 동작 점검(풀 표본, 저장 안 함)
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis_v14" / "H23_topic_grl"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression, SGDClassifier  # noqa: E402
from sklearn.metrics import balanced_accuracy_score as bas  # noqa: E402
from sklearn.metrics import recall_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from common import LABELS  # noqa: E402  (고치지 않음)
import topic_build as tb  # noqa: E402  (H23, 고치지 않음: 풀 재현)

warnings.filterwarnings("ignore")
OUT = ROOT / "out" / "v14" / "H27"
TOPIC = ROOT / "out" / "v14" / "H23" / "topic"
OOF_V4 = ROOT / "analysis_v4" / "oof_v4.npz"
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
K = len(LABELS)
N_POOL = 230_950
ALPHAS = [1.0, 0.75, 0.5, 0.25]
CLIP_U, ESS_MIN, ESS_ALL_MAX, AUC_MIN = 10.0, 0.30, 0.95, 0.60
P_EPS = 1e-6
N_PROXY = 3000
LW_MIN, LW_MAX = 0.545, 3.623
# D 학습 가중치 배율(--sw-norm). 설계 3.1의 비(train 1/n_train, 풀 1/(18·n_label))는 그대로.
#   sum2 : 글자 그대로(두 쪽 합 각 1, 전체 합 2). sklearn LR 목적 = C·Σ s_i·loss_i + ½‖β‖²라 사실상 강한 정규화.
#   mean1: 같은 비를 학습 행 평균 1로 다시 맞춤(전체 합 = 학습 행 수).
SW_NORM = None
RB_COLS = ["style_score", "match_weight", "n_words", "max_sim_train_prompt", "max_cos_train"]
FAIL = "### H27 P0a 실패"
END = "== H27 P0a 끝 =="
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}분]", *a, flush=True)


def stop(msg):
    say(f"{FAIL}: {msg}")
    sys.exit(2)


def md5_arr(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------- 문체 27개
_F = None


def _features_module():
    global _F
    if _F is None:
        spec = importlib.util.spec_from_file_location("intra_org_features", ROOT / "analysis_intra_org" / "features.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _F = mod
    return _F


def _raw_chunk(texts):
    F = _features_module()
    return np.array([[F.feats(t)[k] for k in F.FEATURES] for t in texts], dtype=np.float64).reshape(len(texts), len(F.FEATURES))


def stylo27(texts, jobs, tag):
    texts = list(texts)
    t0 = time.time()
    n_chunk = max(1, min(len(texts), jobs * 64))
    chunks = [texts[i::n_chunk] for i in range(n_chunk)]  # 줄무늬로 나눠 길이 쏠림을 줄임
    if jobs > 1:
        with Pool(jobs) as pool:
            parts = pool.map(_raw_chunk, chunks, chunksize=1)
    else:
        parts = [_raw_chunk(c) for c in chunks]
    raw = np.zeros((len(texts), len(_features_module().FEATURES)), dtype=np.float64)
    for i, p in enumerate(parts):
        raw[i::n_chunk] = p
    X = np.log1p(np.clip(raw, 0, None))
    say(f"문체 27개 {tag}: {len(texts):,}행 {(time.time() - t0) / 60:.1f}분 ({1000 * (time.time() - t0) / max(1, len(texts)) * jobs:.1f}ms/행·프로세스) | "
        f"NaN {int(np.isnan(X).sum())} | md5 {md5_arr(X)}")
    if not np.isfinite(X).all():
        stop(f"문체 {tag}에 NaN/inf")
    return X


# ---------------------------------------------------------------- D 교차적합
def d_weights(is_train, ylab, n_train):
    """3.1: train 행 1/n_train, 풀 행 1/(18 × n_label(풀)). ylab은 풀 행 라벨(train 행은 무시)."""
    sw = np.zeros(len(is_train))
    sw[is_train] = 1.0 / n_train
    pc = np.bincount(ylab[~is_train], minlength=K)
    sw[~is_train] = 1.0 / (K * pc[ylab[~is_train]])
    if SW_NORM == "mean1":
        sw = sw * (len(sw) / sw.sum())
    else:
        assert SW_NORM == "sum2", SW_NORM
    return sw


def fit_d(X, t, sw):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=5000, solver="lbfgs").fit(sc.transform(X), t, sample_weight=sw)
    return sc, lr


def pred_d(model, X):
    sc, lr = model
    return lr.predict_proba(sc.transform(X))[:, 1]


def crossfit_d(Xtr, Xpo, ytr, ypo, ftr, fpo, pid_tr, bund_po, tag, check_r7=True):
    """5-fold 교차적합. fold k 모델 = fold k 밖 train·풀로 학습 → fold k 행 예측. 반환: p_train, p_pool, n_iter 목록."""
    X = np.vstack([Xtr, Xpo])
    t = np.r_[np.ones(len(Xtr), dtype=np.int64), np.zeros(len(Xpo), dtype=np.int64)]
    is_tr = t == 1
    ylab = np.r_[ytr, ypo]
    fold = np.r_[ftr, fpo]
    p = np.full(len(X), np.nan)
    iters = []
    r7 = []
    for k in range(5):
        a, b = fold != k, fold == k
        if check_r7:
            i_pid = len(set(pid_tr[a[:len(Xtr)]]) & set(pid_tr[b[:len(Xtr)]]))
            i_bun = len(set(bund_po[a[len(Xtr):]]) & set(bund_po[b[len(Xtr):]]))
            r7.append((i_pid, i_bun))
            if i_pid or i_bun:
                stop(f"R7 {tag} fold {k}: 학습·예측 train prompt_id 교집합 {i_pid}, 풀 묶음 교집합 {i_bun}")
        sw = d_weights(is_tr[a], ylab[a], int(is_tr[a].sum()))
        m = fit_d(X[a], t[a], sw)
        iters.append(int(m[1].n_iter_[0]))
        p[b] = pred_d(m, X[b])
    if np.isnan(p).any():
        stop(f"{tag}: 예측 안 된 행")
    if check_r7:
        say(f"R7 {tag}: fold별 (train prompt_id 교집합, 풀 묶음 교집합) = {r7} → 모두 0")
    return p[:len(Xtr)], p[len(Xtr):], iters


# ---------------------------------------------------------------- 3.3 가중치 규칙
def r_tilde(p, y):
    p = np.clip(p, P_EPS, 1 - P_EPS)
    r = p / (1 - p)
    out = np.empty_like(r)
    for l in range(K):
        m = y == l
        out[m] = r[m] / r[m].mean()
    return out


def apply_alpha(rt, y, alpha, count=False):
    w = np.empty_like(rt)
    n_clip = 0
    for l in range(K):
        m = y == l
        u = rt[m] ** alpha
        u = u / u.mean()
        n_clip += int((u > CLIP_U).sum())
        u = np.minimum(u, CLIP_U)
        w[m] = u / u.mean()
    return (w, n_clip) if count else w


def ess(w):
    return float(w.sum() ** 2 / (len(w) * (w * w).sum()))


def ess_by_label(w, y):
    return np.array([ess(w[y == l]) for l in range(K)])


def choose_alpha(rt, y, log=True):
    table = []
    for a in ALPHAS:
        w, n_clip = apply_alpha(rt, y, a, count=True)
        e = ess_by_label(w, y)
        table.append((a, e, ess(w), n_clip))
        if log:
            say(f"  α {a:<4}: 라벨별 ESS/N 최소 {e.min():.4f} ({LABELS[int(e.argmin())]}) / 중앙 {np.median(e):.4f} / 최대 {e.max():.4f} | "
                f"전체 ESS/N {ess(w):.4f} | 10에서 자른 행 {n_clip:,} | w 최대 {w.max():.3f}")
    for a, e, _, _ in table:
        if (e >= ESS_MIN).all():
            return a, table
    return None, table


# ---------------------------------------------------------------- A4 대리 효과
def proxy_effect(pool_text, ypo, Xpo, fpo_unused, Xtr, ytr, ftr, train_text, pid_tr, alpha, jobs, sample_n):
    from sklearn.feature_extraction.text import TfidfVectorizer
    rng = np.random.default_rng(0)
    pick = []
    for l in range(K):
        idx = np.flatnonzero(ypo == l)
        pick.append(rng.choice(idx, min(sample_n, len(idx)), replace=False))
    S = np.sort(np.concatenate(pick))
    yS = ypo[S]
    say(f"A4 풀 표본: 라벨마다 {sample_n:,}행 (default_rng(0), 비복원) = {len(S):,}행 | 라벨별 최소 {np.bincount(yS, minlength=K).min()}")
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
    XS = vec.fit_transform([pool_text[i] for i in S])
    XT = vec.transform(train_text)
    say(f"A4 TF-IDF: 풀 표본에만 fit, 어휘 {len(vec.vocabulary_):,} | 풀 {XS.shape} train {XT.shape}")

    def sgd():
        return SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, tol=None, random_state=0, n_jobs=jobs)

    t0 = time.time()
    m0 = sgd().fit(XS, yS)
    pred0 = m0.predict(XT)
    say(f"A4 비가중판 학습 {time.time() - t0:.0f}초 | OOF(전 train 행) BA {bas(ytr, pred0):.4f}")
    pred1 = np.full(len(ytr), -1)
    wstat = []
    n_tr = len(Xtr)
    for k in range(5):
        a = ftr != k
        # D_k: train fold k 밖 + 풀 전체, 3.1 가중치
        Xd = np.vstack([Xtr[a], Xpo])
        t = np.r_[np.ones(int(a.sum()), dtype=np.int64), np.zeros(len(Xpo), dtype=np.int64)]
        sw = d_weights(t == 1, np.r_[ytr[a], ypo], int(a.sum()))
        Dk = fit_d(Xd, t, sw)
        pS = pred_d(Dk, Xpo[S])
        wk = apply_alpha(r_tilde(pS, yS), yS, alpha)
        e = ess_by_label(wk, yS)
        wstat.append(dict(fold=k, ess_min=float(e.min()), ess_all=ess(wk), w_max=float(wk.max())))
        t0 = time.time()
        mk = sgd().fit(XS, yS, sample_weight=wk)
        b = ftr == k
        pred1[b] = mk.predict(XT[b])
        say(f"A4 fold {k}: D_k train {int(a.sum()):,}행 + 풀 {len(Xpo):,}행 | 표본 w ESS/N 라벨 최소 {e.min():.4f} 전체 {ess(wk):.4f} 최대 w {wk.max():.3f} | "
            f"가중판 학습 {time.time() - t0:.0f}초 | fold BA 비가중 {bas(ytr[b], pred0[b]):.4f} 가중 {bas(ytr[b], pred1[b]):.4f}")
    assert (pred1 >= 0).all() and n_tr == len(ytr)
    # 프롬프트 150개 paired bootstrap 1,000회 (h4_eval BOOT와 같은 표본)
    prompts = np.unique(pid_tr)
    rows_of = {p: np.where(pid_tr == p)[0] for p in prompts}
    brng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in brng.choice(prompts, len(prompts))]) for _ in range(1000)]
    d = np.array([bas(ytr[i], pred1[i]) - bas(ytr[i], pred0[i]) for i in BOOT])
    ba0, ba1 = bas(ytr, pred0), bas(ytr, pred1)
    delta = ba1 - ba0
    lo, hi, pp = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(d > 0))
    fd = [float(bas(ytr[ftr == k], pred1[ftr == k]) - bas(ytr[ftr == k], pred0[ftr == k])) for k in range(5)]
    say(f"A4 Δ_proxy = BA(가중판) {ba1:.4f} − BA(비가중판) {ba0:.4f} = {delta:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {pp:.3f} | "
        f"fold별 Δ {[round(v, 4) for v in fd]} (Δ>0 fold {sum(v > 0 for v in fd)}/5)")
    # R-e 라벨별 recall 변화
    r0 = recall_score(ytr, pred0, labels=range(K), average=None, zero_division=0)
    r1 = recall_score(ytr, pred1, labels=range(K), average=None, zero_division=0)
    say("R-e 대리 모델 라벨별 recall (비가중 → 가중, 차이):")
    for l in range(K):
        say(f"  {LABELS[l]:<24} {r0[l]:.4f} → {r1[l]:.4f} ({r1[l] - r0[l]:+.4f})")
    return dict(sample_rows=int(len(S)), vocab=int(len(vec.vocabulary_)), ba_unweighted=float(ba0), ba_weighted=float(ba1),
                delta=float(delta), ci=[lo, hi], p_pos=pp, fold_delta=fd, fold_pos=int(sum(v > 0 for v in fd)), wstat=wstat,
                recall_unweighted=r0.tolist(), recall_weighted=r1.tolist())


# ---------------------------------------------------------------- 기록용 (R-a~R-d)
def auc_balanced(p_tr, p_po, ytr, ypo):
    t = np.r_[np.ones(len(p_tr)), np.zeros(len(p_po))]
    sw = d_weights(t == 1, np.r_[ytr, ypo], len(p_tr))
    s = np.r_[p_tr, p_po]
    return float(roc_auc_score(t, s, sample_weight=sw)), float(roc_auc_score(t, s))


def share_table(name, groups, w, top=10):
    g = pd.Series(groups).fillna("(없음)").astype(str)
    df = pd.DataFrame({"g": g, "w": w})
    agg = df.groupby("g").agg(n=("w", "size"), sw=("w", "sum"))
    agg["row_share"] = agg.n / agg.n.sum()
    agg["w_share"] = agg.sw / agg.sw.sum()
    agg["diff"] = agg.w_share - agg.row_share
    agg["ratio"] = agg.w_share / agg.row_share
    agg = agg.sort_values("diff")
    say(f"R-c {name}: 그룹 {len(agg)}개 | 가중치 몫 − 행 몫 (내려간 쪽 → 올라간 쪽, 평균 w = 몫 비)")
    sel = pd.concat([agg.head(top), agg.tail(top)]) if len(agg) > 2 * top else agg
    sel = sel[~sel.index.duplicated()]
    for gname, r in sel.iterrows():
        say(f"  {str(gname)[:48]:<48} 행 {int(r.n):>7,} | 행 몫 {r.row_share:.4f} → 가중치 몫 {r.w_share:.4f} ({r['diff']:+.4f}, 평균 w {r.ratio:.3f})")
    return {str(k): dict(n=int(v.n), row_share=float(v.row_share), w_share=float(v.w_share), mean_w=float(v.ratio))
            for k, v in agg.iterrows()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="풀 표본 행 수(동작 점검, 저장 안 함)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--proxy-n", type=int, default=N_PROXY)
    ap.add_argument("--sw-norm", choices=["sum2", "mean1"], default=None)
    ap.add_argument("--feats-only", action="store_true", help="문체 캐시만 만들고 끝")
    args = ap.parse_args()
    global SW_NORM
    SW_NORM = args.sw_norm
    if not args.feats_only and SW_NORM is None:
        stop("--sw-norm을 정해야 함 (S2 확인)")
    smoke = args.sample > 0
    say(f"== H27 P0a 시작 ({'점검: 풀 표본 ' + str(args.sample) if smoke else '본 실행'}) | 프로세스 {args.jobs} | D 가중치 정규화 {SW_NORM} ==")
    res = dict(sw_norm=SW_NORM, alphas=ALPHAS, clip=CLIP_U, ess_min=ESS_MIN)

    # ---- train
    train = tb.load_train()
    d4 = np.load(OOF_V4, allow_pickle=True)
    if list(d4["labels"]) != LABELS:
        stop("oof_v4 라벨 순서가 다름")
    ytr = train.model.map(LABELS.index).values.astype(np.int64)
    if not ((train.prompt_id.values == d4["prompt_id"]).all() and (ytr == d4["y"]).all()):
        stop("train.csv 행 순서가 oof_v4와 다름")
    ftr = d4["fold"].astype(np.int64)
    pid_tr = train.prompt_id.astype(str).values
    say(f"train {len(train):,}행, 프롬프트 {len(set(pid_tr))}개, fold 행 수 {np.bincount(ftr).tolist()} (oof_v4)")

    # ---- 풀 (R4)
    pool = tb.load_s1b_pool(train)
    pt = pd.read_parquet(TOPIC / "pool_topic.parquet")
    same_id = len(pt) == len(pool) and bool((pt["id"].astype(str).values == pool["id"].values).all())
    same_b = same_id and bool((pt["bundle"].values == pool["bundle"].values).all())
    lc = np.bincount(pool.y.values, minlength=K)
    say(f"R4 풀 {len(pool):,}행 (기대 {N_POOL:,}) | id 순서 = pool_topic.parquet: {same_id} | bundle 같음: {same_b} | "
        f"라벨별 행 수 최소 {lc.min():,} / 최대 {lc.max():,} (H8 pool_meta = H4 순서·라벨 대조 위에서 통과)")
    if len(pool) != N_POOL or not same_id or not same_b:
        stop("R4 풀 행·id 순서·묶음이 pool_topic.parquet과 다름")
    lbw = (len(pool) / K / lc)[pool.y.values]
    extra = pd.read_parquet(POOL_SRC, columns=["id", "source_dataset", "gen_reasoning"] + RB_COLS)
    extra["id"] = extra["id"].astype(str)
    extra = extra.set_index("id").loc[pool["id"].values].reset_index()
    assert (extra["id"].values == pool["id"].values).all()
    ypo_full = pool.y.values.astype(np.int64)
    bund_full = pool.bundle.values
    c8_full = pt["c8"].values

    # 풀 fold: 묶음 id(정렬) → default_rng(0).permutation 순위 mod 5
    ub, binv = np.unique(bund_full, return_inverse=True)
    perm = np.random.default_rng(0).permutation(len(ub))
    rank = np.empty(len(ub), dtype=np.int64)
    rank[perm] = np.arange(len(ub))
    fpo_full = (rank % 5)[binv]
    say(f"풀 묶음 {len(ub):,}개 → fold 행 수 {np.bincount(fpo_full).tolist()} | 묶음 수 {np.bincount(rank % 5).tolist()}")

    if smoke:
        sel = np.sort(np.random.default_rng(1).choice(len(pool), args.sample, replace=False))
    else:
        sel = np.arange(len(pool))
    ypo, bund, fpo = ypo_full[sel], bund_full[sel], fpo_full[sel]
    pool_text = pool.text.values[sel]

    # ---- 문체 27개
    OUT.mkdir(parents=True, exist_ok=True)
    c_tr, c_po = OUT / "stylo27_train.npy", OUT / "stylo27_pool.npy"
    if not smoke and c_tr.exists() and c_po.exists():
        Xtr, Xpo = np.load(c_tr), np.load(c_po)
        say(f"문체 캐시 읽음: train {Xtr.shape} md5 {md5_arr(Xtr)} | 풀 {Xpo.shape} md5 {md5_arr(Xpo)}")
        if Xpo.shape != (N_POOL, 27) or Xtr.shape != (len(train), 27):
            stop("문체 캐시 모양이 다름")
    else:
        Xtr = stylo27(train.text.values, args.jobs, "train")
        Xpo = stylo27(pool_text, args.jobs, "풀")
        if not smoke:
            np.save(c_tr, Xtr)
            np.save(c_po, Xpo)
            say(f"문체 캐시 저장: {c_tr.relative_to(ROOT)}, {c_po.relative_to(ROOT)}")
    res["stylo_md5"] = dict(train=md5_arr(Xtr), pool=md5_arr(Xpo))
    if args.feats_only:
        say("== H27 P0a 문체 캐시 끝 ==")
        return

    # ---- D 교차적합 (3.1) + A1·A2
    say("== D 교차적합 (3.1) ==")
    p_tr, p_po, iters = crossfit_d(Xtr, Xpo, ytr, ypo, ftr, fpo, pid_tr, bund, "D 문체")
    a1w, a1u = auc_balanced(p_tr, p_po, ytr, ypo)
    say(f"D lbfgs 반복 fold별 {iters} | p: train 평균 {p_tr.mean():.4f} / 풀 평균 {p_po.mean():.4f} | 풀 p 분위 1/50/99% "
        f"{np.percentile(p_po, 1):.4f} / {np.percentile(p_po, 50):.4f} / {np.percentile(p_po, 99):.4f}")
    say(f"A1 전체 AUC(라벨 균형, 3.1 가중치) {a1w:.4f} | 가중치 없는 AUC {a1u:.4f}")
    a2 = np.array([roc_auc_score(np.r_[np.ones((ytr == l).sum()), np.zeros((ypo == l).sum())],
                                 np.r_[p_tr[ytr == l], p_po[ypo == l]]) for l in range(K)])
    say(f"A2 라벨별 AUC: 최소 {a2.min():.4f} ({LABELS[int(a2.argmin())]}) / 중앙 {np.median(a2):.4f} / 최대 {a2.max():.4f} ({LABELS[int(a2.argmax())]})")
    for l in range(K):
        say(f"  A2 {LABELS[l]:<24} train {(ytr == l).sum():>4} vs 풀 {(ypo == l).sum():>6,} | AUC {a2[l]:.4f}")
    res["A1"] = dict(auc_balanced=a1w, auc_unweighted=a1u, lbfgs_iters=iters)
    res["A2"] = dict(per_label={LABELS[l]: float(a2[l]) for l in range(K)}, min=float(a2.min()), median=float(np.median(a2)), max=float(a2.max()))

    # ---- 3.3 가중치 + A3
    say("== 3.3 가중치 규칙 / A3 ==")
    rt = r_tilde(p_po, ypo)
    alpha, table = choose_alpha(rt, ypo)
    res["A3_table"] = [dict(alpha=a, ess_label=e.tolist(), ess_label_min=float(e.min()), ess_all=ea, n_clip=nc) for a, e, ea, nc in table]
    if alpha is None:
        say("α: 넷 다 18라벨 ESS/N ≥ 0.30을 못 맞춤")
        w = apply_alpha(rt, ypo, ALPHAS[-1])
    else:
        w = apply_alpha(rt, ypo, alpha)
    e_lab = ess_by_label(w, ypo)
    e_all = ess(w)
    fw = lbw[sel] * w if not smoke else w * (len(sel) / K / np.bincount(ypo, minlength=K))[ypo]
    say(f"A3 고른 α {alpha} | 라벨별 ESS/N 최소 {e_lab.min():.4f} ({LABELS[int(e_lab.argmin())]}) / 중앙 {np.median(e_lab):.4f} / 최대 {e_lab.max():.4f} | "
        f"전체 ESS/N {e_all:.4f} | w 최소 {w.min():.4f} / 최대 {w.max():.4f}")
    say(f"최종 Stage 1b 행 가중치(라벨 균형 × w): 평균 {fw.mean():.8f} / 최소 {fw.min():.6f} / 최대 {fw.max():.6f} | 전체 ESS/N {ess(fw):.4f} | "
        f"라벨 균형 가중치 최소 {lbw.min():.3f} / 최대 {lbw.max():.3f}")
    res["A3"] = dict(alpha=alpha, ess_label={LABELS[l]: float(e_lab[l]) for l in range(K)}, ess_label_min=float(e_lab.min()),
                     ess_all=e_all, final_mean=float(fw.mean()), final_min=float(fw.min()), final_max=float(fw.max()),
                     final_ess_all=ess(fw), w_min=float(w.min()), w_max=float(w.max()))
    # R-d
    sc_full, lr_full = fit_d(np.vstack([Xtr, Xpo]), np.r_[np.ones(len(Xtr)), np.zeros(len(Xpo))].astype(np.int64),
                             d_weights(np.r_[np.ones(len(Xtr), bool), np.zeros(len(Xpo), bool)], np.r_[ytr, ypo], len(Xtr)))
    F = _features_module()
    coef = lr_full.coef_[0]
    order = np.argsort(-np.abs(coef))
    say("R-d D 표준화 계수 27개 (전체 fit, |계수| 큰 순, + = train 쪽):")
    for j in order:
        say(f"  {list(F.FEATURES)[j]:<16} {coef[j]:+.4f}")
    q = {}
    say("R-d 라벨별 w 분위 1/10/50/90/99% · 최대:")
    for l in range(K):
        wl = w[ypo == l]
        qs = np.percentile(wl, [1, 10, 50, 90, 99])
        q[LABELS[l]] = dict(q=qs.tolist(), max=float(wl.max()))
        say(f"  {LABELS[l]:<24} {' / '.join(f'{v:.3f}' for v in qs)} · 최대 {wl.max():.3f} | ESS/N {e_lab[l]:.4f}")
    res["R_d"] = dict(coef={list(F.FEATURES)[j]: float(coef[j]) for j in range(27)}, w_quantiles=q)

    # R-b
    say("R-b Spearman(w, ·):")
    rb = {}
    ex = extra.iloc[sel].reset_index(drop=True)
    for c in RB_COLS:
        v = ex[c].values.astype(np.float64)
        ok = np.isfinite(v)
        rho = float(spearmanr(w[ok], v[ok]).correlation) if ok.sum() > 2 else float("nan")
        rb[c] = dict(rho=rho, n=int(ok.sum()))
        say(f"  {c:<22} ρ {rho:+.4f} (값 있는 행 {int(ok.sum()):,})")
    res["R_b"] = rb
    # R-c
    res["R_c"] = dict(source_dataset=share_table("source_dataset", ex["source_dataset"].values, w),
                      c8=share_table("H23 c8 주제 군집", c8_full[sel], w),
                      gen_reasoning=share_table("gen_reasoning", ex["gen_reasoning"].values, w))
    kk = ypo == LABELS.index("kimi-k3")
    res["R_c"]["gen_reasoning_kimi"] = share_table("gen_reasoning (kimi-k3 행만)", ex["gen_reasoning"].values[kk], w[kk])

    # ---- A4 (판정)
    say("== A4 대리 효과 (cross-fit) ==")
    if alpha is None:
        say("A4: α가 없어 건너뜀 (P0a-2 거짓)")
        res["A4"] = None
    else:
        res["A4"] = proxy_effect(pool_text, ypo, Xpo, fpo, Xtr, ytr, ftr, train.text.values, pid_tr, alpha, args.jobs,
                                 args.proxy_n if not smoke else min(args.proxy_n, 50))

    # ---- R-a MiniLM (기록만)
    if not smoke:
        say("== R-a MiniLM (기록만) ==")
        pe = np.load(TOPIC / "pool_emb_minilm_rows.npy").astype(np.float64)
        pidx = np.load(TOPIC / "pool_emb_minilm_rowidx.npy")
        te = np.load(TOPIC / "train_emb_minilm.npy").astype(np.float64)
        say(f"R-a 풀 임베딩 {pe.shape} (행 번호 {len(pidx):,}, 유일 {len(np.unique(pidx)):,}) | train {te.shape}")
        ra = {}
        for name, A, B in [("문체만", Xtr, Xpo[pidx]), ("MiniLM만", te, pe), ("문체 + MiniLM", np.hstack([Xtr, te]), np.hstack([Xpo[pidx], pe]))]:
            t0 = time.time()
            ptr_, ppo_, it_ = crossfit_d(A, B, ytr, ypo[pidx], ftr, fpo[pidx], pid_tr, bund[pidx], f"R-a {name}")
            aw, au = auc_balanced(ptr_, ppo_, ytr, ypo[pidx])
            ra[name] = dict(auc_balanced=aw, auc_unweighted=au, iters=it_)
            say(f"R-a {name:<14} (풀 {len(pidx):,}행): AUC(라벨 균형) {aw:.4f} | 가중치 없음 {au:.4f} | lbfgs 반복 {it_} | {time.time() - t0:.0f}초")
        res["R_a"] = ra

    # ---- 저장
    if not smoke:
        pw = pd.DataFrame({"id": pool["id"].values, "lab": pool.model.values, "p": p_po, "w": w})
        pw.to_parquet(OUT / "pool_weights.parquet", index=False)
        res["pool_weights_md5"] = tb.md5_file(OUT / "pool_weights.parquet")
        res["w_md5"] = md5_arr(w)
        say(f"저장 {(OUT / 'pool_weights.parquet').relative_to(ROOT)} ({len(pw):,}행, 행 순서 = pool_topic.parquet) md5 {res['pool_weights_md5']} | w 배열 md5 {res['w_md5']}")

    # ---- 판정
    c1 = a1w >= AUC_MIN
    c2 = alpha is not None and e_all < ESS_ALL_MAX
    c3 = res["A4"] is not None and res["A4"]["delta"] > 0
    res["P0a"] = dict(p1=bool(c1), p2=bool(c2), p3=bool(c3), all=bool(c1 and c2 and c3))
    if not smoke:
        (OUT / "p0a.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        say(f"저장 {(OUT / 'p0a.json').relative_to(ROOT)}")
    a4 = res["A4"]
    say(f"P0a-1 A1 AUC(라벨 균형) {a1w:.4f} ≥ {AUC_MIN}: {c1}")
    say(f"P0a-2 α {alpha} (18라벨 ESS/N 최소 {e_lab.min():.4f} ≥ {ESS_MIN}) 그리고 전체 ESS/N {e_all:.4f} < {ESS_ALL_MAX}: {c2}")
    if a4 is not None:
        say(f"P0a-3 A4 Δ_proxy {a4['delta']:+.4f} [{a4['ci'][0]:+.4f}, {a4['ci'][1]:+.4f}] P(Δ>0) {a4['p_pos']:.3f} "
            f"Δ>0 fold {a4['fold_pos']}/5 > 0: {c3}")
    else:
        say(f"P0a-3 A4 없음: {c3}")
    tag = "(점검 실행, 판정 아님) " if smoke else ""
    say(f"{tag}P0a {'참' if res['P0a']['all'] else '거짓'}")
    say(END)


if __name__ == "__main__":
    main()
