"""실험 12-H12 공통 함수 (design.md 3.3~3.5, 4장, 5.1). h12_eval.py, sim_h12.py가 같은 코드를 씁니다.

analysis_v12/H10_tok_eff/h10lib.py를 복사해(import하지 않음) 피처 로딩만 바꿨습니다.
- load_rt_feats: feat_train.py가 저장한 out/v12/H12/rt_feats.npz(설계 3.3)를 OOF ids 순서로.
- stylo27: 문체 통계량 27개 (analysis_v12/H7_trio_stylo/h7lib.py의 load_features_module·stylo_from_features, import만).
- lr_oof: fold k마다 fold 밖 행으로 (길이 잔차 OLS x_j ~ 1 + logwc + lognc →) StandardScaler → LogisticRegression(C, max_iter 5000)
  → fold k 행 log 확률.
- to_M: 다른 분기와 같은 온도 T = h1lib.best_t(OOF log 확률, y), M = h1lib.lsm(·, T).
- pair_lr_auc: 두 라벨 행만으로 fold 밖 이진 LR → fold 행 decision_function → AUC(라벨 A = 1) (P0).
h1lib(analysis_v12/H1_blend_w)·h7lib는 import만 합니다(호출하는 쪽이 sys.path에 넣음).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

C_FIX, W_FIX = 1.0, 0.1   # 설계 3.5 고정값
FEAT_NAMES = ["rep2", "rep3", "rep4", "rep_cw", "start_rep", "zlib",
              "ttr_diff", "novel_back", "novel_diff", "echo2_back", "sl_corr", "wl_diff",
              "last_ratio", "end_q", "end_excl", "end_open", "end_quote", "last_echo", "bookend", "last_conn", "last_you"]
GROUPS = {"REP": list(range(0, 6)), "POS": list(range(6, 12)), "END": list(range(12, 21))}   # 설계 3.3 부분 묶음
RT12 = GROUPS["REP"] + GROUPS["POS"]
assert len(FEAT_NAMES) == 21


def load_rt_feats(path, ids):
    """rt_feats.npz를 ids 순서로. 반환 dict(X, names, logwc, lognc, zlib_version, same_set, same_order)."""
    z = np.load(path, allow_pickle=True)
    t_ids = np.asarray(z["ids"]).astype(str)
    same = len(t_ids) == len(ids) and set(t_ids) == set(ids)
    pos = {s: i for i, s in enumerate(t_ids)}
    o = np.array([pos[s] for s in ids]) if same else np.arange(len(t_ids))
    names = [str(s) for s in z["names"]]
    return dict(X=z["X"][o].astype(np.float64), names=names, logwc=z["logwc"][o], lognc=z["lognc"][o],
                zlib_version=str(z["zlib_version"]), same_set=same, same_order=bool(same and (t_ids == ids).all()))


def stylo27(texts):
    """설계 3.4: features.feats 27개를 FEATURES 순서로 log1p(clip(x, 0)) 뒤 float32 (h7lib 함수). 반환 (S, 이름 목록)."""
    from h7lib import load_features_module, stylo_from_features
    F = load_features_module()
    return stylo_from_features(texts, F), list(F.FEATURES)


def resid_fit(X, z, rows):
    """피처마다 OLS x_j ~ 1 + z를 rows로 맞춤 (z: n 또는 n × q). 반환 ((1 + q) × d) 계수."""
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
