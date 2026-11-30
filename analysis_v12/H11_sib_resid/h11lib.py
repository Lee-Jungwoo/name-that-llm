"""실험 12-H11 공통 함수 (design.md 3장). h11_eval.py와 sim_h11.py가 함께 씁니다.

- 블렌드·회사 게이트·Sinkhorn: analysis_v12/H1_blend_w/h1lib.py (import만, 고치지 않음).
- 문체 통계량 27개: analysis_v12/H7_trio_stylo/h7lib.py의 load_features_module, stylo_from_features,
  notebook_stylo_raw, load_train_text (import만, 고치지 않음).
- 형제 잔차 (V40A): 회사 F마다 r_F = s_F − 회사 안 평균, 게이트 뒤 G의 F 열에 α_F · r_F를 더하고
  회사 질량(logsumexp)을 원래대로 되돌립니다. 모든 행에 적용합니다(design 3.3).
- α 고르기: 격자 (0, 0.25, 0.5, 1, 2)의 네 회사 조합 625개, Sinkhorn(전체 행) argmax BA로 nested 선택(design 3.4).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "H1_blend_w", HERE.parent / "H7_trio_stylo"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from h1lib import FAMILIES, LABELS, ROOT, W_BASE, Blend, load_base, load_deb, sinkhorn_balance  # noqa: E402,F401
from h7lib import load_features_module, load_train_text, notebook_stylo_raw, stylo_from_features  # noqa: E402,F401

FAM_ORDER = ("gpt", "gemini", "claude", "glm")
assert tuple(FAMILIES) == FAM_ORDER
assert FAMILIES == dict(gpt=[0, 1, 2, 3, 4], gemini=[5, 6, 7, 8], claude=[9, 10, 11, 12, 13], glm=[15, 16])
FAM_COLS = sorted(c for cols in FAMILIES.values() for c in cols)
OTHER = [i for i in range(len(LABELS)) if i not in FAM_COLS]          # qwen3.8-max(14), kimi-k3(17)
assert OTHER == [14, 17]
GRID = (0.0, 0.25, 0.5, 1.0, 2.0)   # design 3.4 고정
C_FIX = 1.0                          # design 3.2 고정


# ---------------------------------------------------------------- 잔차 모델 (design 3.2)
def stylo_resid(S, y, folds, pid, C=C_FIX):
    """RES_S 잔차 모델. 회사 F마다, 바깥 fold k마다: fold k 밖 행 중 정답이 F인 행으로 StandardScaler →
    LogisticRegression(C, max_iter 3000) → fold k 모든 행에 predict_log_proba.
    반환: s (dict F -> N × |F| log 확률), leak (dict F -> fold별 학습 행·예측 행 prompt_id 교집합 수),
    n_train (dict F -> fold별 학습 행 수), coef (dict F -> fold별 coef_ (|F| × 27))."""
    X = S.astype(np.float64)
    N = len(y)
    s, leak, n_train, coef = {}, {}, {}, {}
    for F, cols in FAMILIES.items():
        out = np.full((N, len(cols)), np.nan)
        leak[F], n_train[F], coef[F] = [], [], []
        for a, b in folds:
            rows = a[np.isin(y[a], cols)]
            sc = StandardScaler().fit(X[rows])
            m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[rows]), np.searchsorted(cols, y[rows]))
            assert list(m.classes_) == list(range(len(cols)))
            out[b] = m.predict_log_proba(sc.transform(X[b]))
            leak[F].append(len(set(pid[rows]) & set(pid[b])))
            n_train[F].append(len(rows))
            coef[F].append(m.coef_.copy())
        assert np.isfinite(out).all()
        s[F] = out
    return dict(s=s, leak=leak, n_train=n_train, coef=coef)


def center(s):
    """r_F = s_F − 회사 안 평균 (design 3.2)."""
    return s - s.mean(1, keepdims=True)


# ---------------------------------------------------------------- 적용 식 (design 3.3)
def apply_v40a(G, r_by_F, alpha_by_F):
    """모든 행에서 회사 F 열에 α_F · r_F를 더하고 회사 logsumexp를 되돌림. 다른 열(qwen, kimi)은 그대로.
    α_F = 0이면 그 회사 열을 G 그대로 둡니다(수식상 같은 값이고, 부동소수 반올림 없이 R = G가 되게 하려는 것)."""
    R = G.copy()
    for F, cols in FAMILIES.items():
        al = float(alpha_by_F[F])
        if al == 0.0:
            continue
        sub = G[:, cols]
        M = logsumexp(sub, axis=1, keepdims=True)
        t = sub + al * r_by_F[F]
        R[:, cols] = t - logsumexp(t, axis=1, keepdims=True) + M
    return R


def mass_dev(R, G):
    """R7: 회사별 logsumexp 차이 최댓값, 다른 열(qwen·kimi) 차이 최댓값."""
    dm = max(float(np.abs(logsumexp(R[:, c], 1) - logsumexp(G[:, c], 1)).max()) for c in FAMILIES.values())
    do = float(np.abs(R[:, OTHER] - G[:, OTHER]).max())
    return dm, do


# ---------------------------------------------------------------- α 고르기 (design 3.4)
def _best(bavec, combos, tol=1e-12):
    """BA 큰 것 → (동점, 1e-12 안) α 합 작은 것 → (gpt, gemini, claude, glm) 사전식 작은 것."""
    best = bavec.max()
    cand = [i for i in range(len(combos)) if bavec[i] >= best - tol]
    return min(cand, key=lambda i: (sum(combos[i]), combos[i]))


def pick_alpha(G, r_by_F, y, folds, grid=GRID):
    """조합 c마다 R_c = apply_v40a(G, r, c) → sinkhorn_balance(R_c)(전체 행) argmax.
    nested: fold k마다 나머지 4개 fold 행의 BA가 가장 큰 조합(동점: α 합 작은 것, 그다음 사전식) → fold k 행의 R_c.
    full: 5개 fold 전체 BA로 같은 기준(참고, 낙관).
    반환 dict: combos, sk_ba(조합별 전체 SK BA), picks(fold별 조합 tuple), R_nested, full(조합 tuple),
    R_full, mass(R7: 모든 조합의 회사 질량·다른 열 차이 최댓값)."""
    combos = list(itertools.product(grid, repeat=len(FAM_ORDER)))
    N = len(y)
    # 회사별·α별 블록을 먼저 만들어 두고 조합마다 이어 붙임 (apply_v40a와 같은 값. 맨 끝에서 몇 개 조합을 직접 대조)
    blocks = {}
    for F, cols in FAMILIES.items():
        for al in grid:
            blocks[(F, al)] = apply_v40a(G, r_by_F, {f: (al if f == F else 0.0) for f in FAM_ORDER})[:, cols]
    dm_max = do_max = 0.0
    for F, cols in FAMILIES.items():
        for al in grid:
            tmp = G.copy()
            tmp[:, cols] = blocks[(F, al)]
            dm, do = mass_dev(tmp, G)
            dm_max, do_max = max(dm_max, dm), max(do_max, do)

    def build(c):
        R = G.copy()
        for F, al in zip(FAM_ORDER, c):
            R[:, FAMILIES[F]] = blocks[(F, al)]
        return R

    for c in combos[:: max(1, len(combos) // 7)] + combos[-1:]:
        assert np.array_equal(build(c), apply_v40a(G, r_by_F, dict(zip(FAM_ORDER, c))))
    preds = np.empty((len(combos), N), dtype=np.int16)
    m2 = np.empty((len(combos), N), dtype=np.int16)
    for i, c in enumerate(combos):
        R = build(c)
        preds[i] = sinkhorn_balance(R).argmax(1)
        m2[i] = R.argmax(1)
    sk_ba = np.array([bas(y, p) for p in preds])
    picks, R_nested, in_ba = [], np.zeros_like(G), []
    for a, b in folds:
        bv = np.array([bas(y[a], p[a]) for p in preds])
        i = _best(bv, combos)
        picks.append(combos[i])
        in_ba.append(float(bv[i]))
        R_nested[b] = build(combos[i])[b]
    fi = _best(sk_ba, combos)
    dm, do = mass_dev(R_nested, G)
    return dict(combos=combos, sk_ba=sk_ba, m2_ba=np.array([bas(y, p) for p in m2]), picks=picks, in_ba=in_ba,
                R_nested=R_nested, full=combos[fi], R_full=build(combos[fi]),
                mass=(max(dm_max, dm), max(do_max, do)), build=build)


def fmt_combo(c):
    return "(" + ", ".join(f"{F} {a:g}" for F, a in zip(FAM_ORDER, c)) + ")"
