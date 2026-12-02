"""실험 14-H1 공통 함수 (design.md 3.3, 4장, 5.1). h1se_eval.py, sim_h1se.py가 같은 코드를 씁니다.

analysis_v12/H12_rep_tail/h12lib.py를 복사해(import하지 않음) 입력 로딩과 lr_oof만 바꿨습니다.
- load_se: embed.py가 저장한 out/v14/H1/se_emb.npz(train은 OOF ids 순서로 맞춤, 풀 표본, 공개 test).
- stylo27: 문체 통계량 27개 (analysis_v12/H7_trio_stylo/h7lib.py의 load_features_module·stylo_from_features, import만).
- l2n: 행마다 L2 정규화 (문체 임베딩 전처리, 설계 3.3).
- lr_oof: fold k마다 학습 = fold 밖 train 행(가중치 w_train) + 풀 행 전부(가중치 1)
  → (길이 잔차 OLS x_j ~ 1 + logwc + lognc, 학습 행으로 맞춤) → StandardScaler(학습 행) → LogisticRegression(C, max_iter 3000,
  sample_weight) → fold k train 행 predict_log_proba. 풀이 없으면 train만(가중치 1이면 sample_weight 없이, h12lib와 같은 호출).
  OLS와 Scaler는 가중치 없이 학습 행으로 맞춥니다(설계 3.3·4장 "학습 행으로").
- to_M: 다른 분기와 같은 온도 T = h1lib.best_t(OOF log 확률, y), M = h1lib.lsm(·, T).
h1lib(analysis_v12/H1_blend_w)·h7lib는 import만 합니다(호출하는 쪽이 sys.path에 넣음).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

C_FIX, W_FIX, W_TRAIN, MAX_ITER = 1.0, 0.1, 12.0, 3000   # 설계 3.3 고정값
DIM = 768


def load_se(path, ids):
    """se_emb.npz. 반환 dict(X(train, ids 순서), Xp, yp, pool_ids, Xt, test_ids, same_set, same_order, 기타 메타)."""
    z = np.load(path, allow_pickle=True)
    t_ids = np.asarray(z["train_ids"]).astype(str)
    same = len(t_ids) == len(ids) and set(t_ids) == set(ids)
    pos = {s: i for i, s in enumerate(t_ids)}
    o = np.array([pos[s] for s in ids]) if same else np.arange(len(t_ids))
    return dict(X=z["X_train"][o].astype(np.float64), Xp=z["X_pool"].astype(np.float64), yp=z["y_pool"].astype(np.int64),
                pool_ids=np.asarray(z["pool_ids"]).astype(str), Xt=z["X_test"].astype(np.float64),
                test_ids=np.asarray(z["test_ids"]).astype(str), same_set=same, same_order=bool(same and (t_ids == ids).all()),
                meta={k: z[k].item() for k in ("revision", "safetensors_sha256", "torch_version", "transformers_version",
                                               "n_trunc_train", "n_trunc_pool", "n_trunc_test", "sec_train", "sec_pool",
                                               "max_rss_gb", "r2_maxdiff", "r3") if k in z.files})


def stylo27(texts):
    """문체 통계량 27개를 FEATURES 순서로 log1p(clip(x, 0)) 뒤 float32 (h7lib 함수). 반환 (S, 이름 목록)."""
    from h7lib import load_features_module, stylo_from_features
    F = load_features_module()
    return stylo_from_features(texts, F), list(F.FEATURES)


def l2n(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def resid_fit(X, z, rows=None):
    """피처마다 OLS x_j ~ 1 + z (z: n × q). rows가 None이면 X·z 전체 행. 반환 ((1 + q) × d) 계수."""
    Xr, zr = (X, z) if rows is None else (X[rows], z[rows])
    A = np.column_stack([np.ones(len(Xr)), zr])
    return np.linalg.lstsq(A, Xr, rcond=None)[0]


def resid_apply(X, z, beta):
    return X - np.column_stack([np.ones(len(X)), z]) @ beta


def lr_oof(X, y, folds, pid, C=C_FIX, Xp=None, yp=None, resid_z=None, resid_zp=None, w_train=W_TRAIN, K=18):
    """설계 3.3. fold k마다 학습 = train a(가중치 w_train) + 풀 전부(가중치 1, Xp가 있을 때), 예측 = train b.
    resid_z(train n × q)·resid_zp(풀 n_p × q)가 있으면 잔차 OLS를 학습 행(train a + 풀)으로 맞춰 학습·예측 행 모두 잔차로.
    반환 dict: lp(N × K), leak(fold별 학습 train 행과 예측 행 prompt_id 교집합 수), coef(fold별 K × d), n_iter(fold별), n_fit(학습 행 수)."""
    N = len(y)
    out = np.full((N, K), np.nan)
    leak, coef, n_iter, n_fit = [], [], [], []
    for a, b in folds:
        if Xp is not None:
            Xa, ya = np.vstack([X[a], Xp]), np.concatenate([y[a], yp])
            sw = np.concatenate([np.full(len(a), w_train), np.ones(len(yp))])
            za = None if resid_z is None else np.vstack([resid_z[a], resid_zp])
        else:
            Xa, ya = X[a], y[a]
            sw = None if w_train == 1 else np.full(len(a), w_train)
            za = None if resid_z is None else resid_z[a]
        Xb = X[b]
        if resid_z is not None:
            beta = resid_fit(Xa, za)
            Xa, Xb = resid_apply(Xa, za, beta), resid_apply(Xb, resid_z[b], beta)
        sc = StandardScaler().fit(Xa)
        m = LogisticRegression(C=C, max_iter=MAX_ITER).fit(sc.transform(Xa), ya, sample_weight=sw)
        assert list(m.classes_) == list(range(K)), "학습 행에 없는 클래스가 있습니다."
        out[b] = m.predict_log_proba(sc.transform(Xb))
        leak.append(len(set(pid[a]) & set(pid[b])))
        coef.append(m.coef_.copy())
        n_iter.append(int(np.max(m.n_iter_)))
        n_fit.append(len(ya))
    return dict(lp=out, leak=leak, coef=coef, n_iter=n_iter, n_fit=n_fit)


def to_M(lp, y, best_t, lsm):
    """다른 분기와 같은 방식의 온도: T = best_t(LR OOF log 확률, y), M = lsm(LR OOF log 확률, T). best_t·lsm은 h1lib 것을 넘김."""
    T = best_t(lp, y)
    return lsm(lp, T), T
