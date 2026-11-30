"""실험 12-H8 공통 함수 (design.md 3.3·3.4·4장·5.1). h8_eval.py, sim_h8.py, unit_tokens.py, (채택 시) 노트북이 같은 코드를 씁니다.

- lm_feats(tok): lm_tokens.py가 저장한 토큰별 값(npz 또는 dict)에서 지문마다 통계 26개(FEAT_NAMES 순서 고정).
  앞 SKIP(8)개 텍스트 토큰을 버리고 t ≥ 9 토큰만 씁니다. 표준편차 ddof 0, 분위수 np.quantile(linear).
- lr_oof: fold k마다 fold 밖 행으로 (길이 잔차 OLS →) StandardScaler → LogisticRegression(C, max_iter 5000) → fold k 행 log 확률.
- to_M: 다른 분기와 같은 온도 T = h1lib.best_t(OOF log 확률, y), M = h1lib.lsm(·, T).
- pair_lr_auc: 두 라벨 행만으로 fold 밖 이진 LR → fold 행 decision_function → AUC(라벨 A = 1) (P0).
h1lib(analysis_v12/H1_blend_w)는 import만 합니다(호출하는 쪽이 sys.path에 넣음).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SKIP = 8
C_FIX, W_FIX = 1.0, 0.1   # 설계 3.4 고정값
FEAT_NAMES = ["lp_mean", "lp_std", "lp_q05", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90",
              "H_mean", "H_std", "H_med", "lpH_mean", "fdg", "V_mean",
              "top1", "top5", "top10", "rank_gt100", "logr_mean", "logr_std",
              "maxp_mean", "p_mean", "surp_frac", "lp_drift", "ws_lp_mean", "ws_top1"]
assert len(FEAT_NAMES) == 26
LOG_001 = np.log(0.01)


def passage_feats(lp, H, V, r, m, ws):
    """한 지문의 t ≥ 9 토큰 값(이미 앞 8개를 뺀 배열)으로 통계 26개."""
    lp, H, V, m = (np.asarray(a, dtype=np.float64) for a in (lp, H, V, m))
    r = np.asarray(r, dtype=np.float64)
    ws = np.asarray(ws, dtype=bool)
    L = len(lp)
    lr = np.log(r)
    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
    h = L // 2   # 홀수면 가운데 토큰은 뒤 절반
    return np.array([
        lp.mean(), lp.std(), *q,
        H.mean(), H.std(), np.median(H),
        (lp + H).mean(), (lp + H).mean() / np.sqrt(V.mean()), V.mean(),
        (r == 1).mean(), (r <= 5).mean(), (r <= 10).mean(), (r > 100).mean(), lr.mean(), lr.std(),
        m.mean(), np.exp(lp).mean(), (lp < LOG_001).mean(),
        lp[h:].mean() - lp[:h].mean(),
        lp[ws].mean() if ws.any() else np.nan, (r[ws] == 1).mean() if ws.any() else np.nan,
    ])


def lm_feats(tok, skip=SKIP):
    """tok: lm_tokens.py 출력 npz 경로 또는 그 키를 가진 dict.
    반환: ids(npz 순서), X(N × 26 float64), names, n_used(지문별 쓴 토큰 수), n_tok(지문별 텍스트 토큰 수)."""
    z = np.load(tok, allow_pickle=True) if isinstance(tok, (str, bytes)) or hasattr(tok, "__fspath__") else tok
    off = np.asarray(z["offsets"])
    cols = {k: np.asarray(z[k]) for k in ("lp", "H", "V", "r", "m", "ws")}
    N = len(off) - 1
    X = np.full((N, 26), np.nan)
    n_used = np.zeros(N, dtype=np.int64)
    for i in range(N):
        a, b = off[i] + skip, off[i + 1]
        if b - a < 2:
            continue
        X[i] = passage_feats(*(cols[k][a:b] for k in ("lp", "H", "V", "r", "m", "ws")))
        n_used[i] = b - a
    return np.asarray(z["ids"]).astype(str), X, list(FEAT_NAMES), n_used, np.diff(off)


def log_word_count(texts):
    """log 단어 수 (공백 분리). 길이 점검·잔차 OLS용, LR 입력 아님."""
    return np.log(np.array([len(t.split()) for t in texts], dtype=np.float64))


def resid_fit(X, z, rows):
    """통계마다 OLS x_j ~ 1 + z를 rows로 맞춤. 반환 (2 × d) 계수."""
    A = np.column_stack([np.ones(len(rows)), z[rows]])
    return np.linalg.lstsq(A, X[rows], rcond=None)[0]


def resid_apply(X, z, beta, rows):
    return X[rows] - np.column_stack([np.ones(len(rows)), z[rows]]) @ beta


def lr_oof(X, y, folds, pid, C=C_FIX, resid_z=None, K=18):
    """fold k마다 fold 밖 행(a)으로 (resid_z가 있으면 잔차 OLS를 a로 맞춰 a·b 모두 잔차로 →) StandardScaler → 다항 LR(C, max_iter 5000)
    → fold k 행(b) predict_log_proba. 반환 dict: lp(N × K), leak(fold별 학습·예측 행 prompt_id 교집합 수), coef(fold별 K × d)."""
    N = len(y)
    out = np.full((N, K), np.nan)
    leak, coef = [], []
    for a, b in folds:
        if resid_z is not None:
            beta = resid_fit(X, resid_z, a)
            Xa, Xb = resid_apply(X, resid_z, beta, a), resid_apply(X, resid_z, beta, b)
        else:
            Xa, Xb = X[a], X[b]
        sc = StandardScaler().fit(Xa)
        m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xa), y[a])
        assert list(m.classes_) == list(range(K)), "학습 행에 없는 클래스가 있습니다."
        out[b] = m.predict_log_proba(sc.transform(Xb))
        leak.append(len(set(pid[a]) & set(pid[b])))
        coef.append(m.coef_.copy())
    return dict(lp=out, leak=leak, coef=coef)


def to_M(lp, y, best_t, lsm):
    """다른 분기와 같은 방식의 온도: T = best_t(LR OOF log 확률, y), M = lsm(LR OOF log 확률, T). best_t·lsm은 h1lib 것을 넘김."""
    T = best_t(lp, y)
    return lsm(lp, T), T


def pair_lr_auc(X, y, folds, pid, ia, ib, C=C_FIX, resid_z=None):
    """설계 5.1: 라벨 ia·ib 행만, fold 밖 이진 LR(타깃 y == ia) → fold 행 decision_function을 모아 AUC(A = 1).
    resid_z가 있으면 잔차 OLS를 그 쌍의 학습 행으로 맞춤. 반환 (AUC, fold별 prompt_id 교집합 수 목록)."""
    pr = np.isin(y, [ia, ib])
    score = np.full(len(y), np.nan)
    leak = []
    for a, b in folds:
        a, b = a[pr[a]], b[pr[b]]
        if resid_z is not None:
            beta = resid_fit(X, resid_z, a)
            Xa, Xb = resid_apply(X, resid_z, beta, a), resid_apply(X, resid_z, beta, b)
        else:
            Xa, Xb = X[a], X[b]
        sc = StandardScaler().fit(Xa)
        m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xa), (y[a] == ia).astype(int))
        score[b] = m.decision_function(sc.transform(Xb))
        leak.append(len(set(pid[a]) & set(pid[b])))
    return float(roc_auc_score(y[pr] == ia, score[pr])), leak


def pair_dz(X, y, pid, ia, ib):
    """같은 프롬프트 짝(docs/08 dz): 프롬프트마다 A 행과 B 행(각 첫 행)의 차이 A − B, dz = 평균 / 표준편차(ddof 1).
    반환 (dz 배열 d개, 짝 수)."""
    diffs = []
    for p in np.unique(pid):
        ra, rb = np.where((pid == p) & (y == ia))[0], np.where((pid == p) & (y == ib))[0]
        if len(ra) and len(rb):
            diffs.append(X[ra[0]] - X[rb[0]])
    d = np.array(diffs)
    sd = d.std(0, ddof=1)
    return np.where(sd > 0, d.mean(0) / np.where(sd > 0, sd, 1), 0.0), len(d)
