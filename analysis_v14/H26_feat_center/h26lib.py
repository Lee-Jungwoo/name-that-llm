"""실험 14-H26 공통 함수 (design.md 3·4장). h26_p0.py가 씁니다.

- 입력: out/v14/H14/p0/h14_C0_42_fold0.npz (읽기만), h1lib.load_base() fold 0 행, train.csv text.
- 변환: m 분할(default_rng(26300 + r)), LOO 특징·로짓 중심화, G2 로짓 중심화(gamma_cell.py exec, 고치지 않음).
- 분할: 바깥 prompt 5 fold(default_rng(26100 + r)), 안쪽 4 fold(default_rng(26200 + 10·r + 바깥 fold)).
- LR: StandardScaler → 다항 LogisticRegression(L2, lbfgs, max_iter 3000, tol 1e-6). 차원 > 학습 행 수이면 표준화한
  학습 행렬의 행 공간(그람 행렬 고유분해 = SVD 기저)으로 투영해 같은 LR을 풉니다(대표자 정리, selftest R3로 확인).
- .pt 읽기: torch 없이 zipfile + pickle.Unpickler(persistent_load로 data/<key> 저장소를 numpy로).
참고 코드(h1lib, common, gamma_cell)는 import·exec만 하고 고치지 않습니다.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import log_softmax  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT / "analysis_v12/H1_blend_w", ROOT / "analysis_v11/H1_assign"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from common import fast_clusters  # noqa: E402,F401  (import만)
from h1lib import LABELS, bas, load_base  # noqa: E402  (import만)

_ns = dict(np=np)
exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
GAMMA_FNS, center_by_cluster_gamma = _ns["GAMMA_FNS"], _ns["center_by_cluster_gamma"]
G2 = GAMMA_FNS["G2"]

P0_DIR = ROOT / "out/v14/H14/p0"
NPZ = P0_DIR / "h14_C0_42_fold0.npz"
PT = P0_DIR / "ntl_lora_v14h14_C0_42_fold0.pt"
OUT = ROOT / "out/v14/H26"
K = len(LABELS)
MS = (18, 6, 3)
R = 5
CS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0)      # 4.2 C 격자
BETAS = (0.0, 0.25, 0.5, 1.0)                            # 4.2 β 격자
CLUSTER_DISTANCE = 0.9
L_IX = {l: i for i, l in enumerate(LABELS)}
T4 = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash"),
      ("gemini-3.7-flash", "gemini-3.8-flash")]


# ---------------------------------------------------------------- 데이터
def load_data():
    D = load_base()
    f0 = np.where(D["fold"] == 0)[0]
    z = np.load(NPZ)
    pid = np.asarray(D["pid"])[f0].astype(str)
    prompts = np.unique(pid)
    pidx = np.searchsorted(prompts, pid)
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    ids = z["ids"].astype(str)
    tr = pd.read_csv(csv).set_index("id").loc[ids]
    return dict(D=D, f0=f0, npz_idx=z["idx"], npz_ids=ids, npz_y=z["y"], y=D["y"][f0], ids0=D["ids"].astype(str)[f0],
                feats=z["feats"].astype(np.float32), logits=z["logits"].astype(np.float64), pid=pid, prompts=prompts,
                pidx=pidx, text=tr["text"].values, csv_model=tr["model"].values, csv_pid=tr["prompt_id"].values.astype(str))


# ---------------------------------------------------------------- 분할
def msplit(pidx, m, r):
    """3장: prompt 묶음(18행)을 default_rng(26300 + r)로 섞어 크기 m 부분 묶음으로 나눔.
    반환: sub(부분 묶음 id), j(prompt 안 부분 묶음 번호). 같은 r이면 m 6·3이 같은 섞기를 씀(m 3 묶음은 m 6 묶음 안)."""
    rng = np.random.default_rng(26300 + r)
    n_p = int(pidx.max()) + 1
    sub, jj = np.empty(len(pidx), int), np.empty(len(pidx), int)
    for p in range(n_p):
        rows = np.where(pidx == p)[0]
        perm = rng.permutation(rows)
        for pos, row in enumerate(perm):
            j = pos // m
            sub[row], jj[row] = p * (18 // m) + j, j
    return sub, jj


def outer_folds(r, n_p=30):
    perm = np.random.default_rng(26100 + r).permutation(n_p)
    return [np.sort(perm[6 * k:6 * k + 6]) for k in range(5)]


def inner_folds(r, k, train_prompts):
    perm = np.random.default_rng(26200 + 10 * r + k).permutation(np.sort(train_prompts))
    return [np.sort(perm[6 * i:6 * i + 6]) for i in range(4)]


# ---------------------------------------------------------------- 변환
def loo_center(X, g):
    """c_i = x_i − mean_{j ∈ g(i), j ≠ i} x_j. 묶음 크기 1이면 그대로 두고 single=True."""
    X = np.asarray(X)
    out = X.astype(np.float64 if X.dtype == np.float64 else np.float32, copy=True)
    single = np.zeros(len(X), bool)
    for c in np.unique(g):
        idx = np.where(g == c)[0]
        n = len(idx)
        if n == 1:
            single[idx] = True
            continue
        s = X[idx].sum(0, dtype=np.float64)
        out[idx] = (X[idx] - (s[None, :] - X[idx]) / (n - 1)).astype(out.dtype)
    return out, single


def g2_center(z, g):
    return center_by_cluster_gamma(np.asarray(z, np.float64), np.asarray(g), G2)


def lsm(z):
    return log_softmax(np.asarray(z, np.float64), axis=1)


# ---------------------------------------------------------------- LR
def _prep(Xtr, Xevs):
    """표준화 후 차원 > 행 수이면 학습 행 공간으로 투영. Xevs: 평가 행렬 목록."""
    sc = StandardScaler().fit(np.asarray(Xtr, np.float64))
    A = sc.transform(np.asarray(Xtr, np.float64))
    Es = [sc.transform(np.asarray(x, np.float64)) for x in Xevs]
    if A.shape[1] <= A.shape[0]:
        return A, Es
    w, U = np.linalg.eigh(A @ A.T)
    keep = w > w.max() * 1e-10
    U, s = U[:, keep], np.sqrt(w[keep])
    B = U / s                       # V = Aᵀ U / s → x·V = (x Aᵀ) U / s
    return U * s, [(e @ A.T) @ B for e in Es]


def _lr(C):
    return LogisticRegression(C=C, max_iter=3000, tol=1e-6)


def fit_nested(X, Y, tr, ev, inner, extras=None):
    """4.2: 안쪽 4 fold 이어 붙인 BA로 C 선택(동률이면 작은 C) → 학습 행 전체로 다시 맞춰 평가 행 예측.
    X: 전체 행 특징, Y: 전체 행 라벨(학습 행만 읽음), tr/ev: 행 번호, inner: tr 행마다 안쪽 fold 번호(0~3),
    extras: {이름: 평가 특징 행렬} (같은 머리를 다른 변환의 평가 행에 적용).
    반환: ci, inner_ba(C마다), inner_lp(tr 순서, 고른 C), ev_lp, extras_lp."""
    extras = extras or {}
    ytr = Y[tr]
    inner_lp = np.zeros((len(CS), len(tr), K))
    for i in range(4):
        a, b = np.where(inner != i)[0], np.where(inner == i)[0]
        Pa, (Pb,) = _prep(X[tr[a]], [X[tr[b]]])
        for ci, C in enumerate(CS):
            m = _lr(C).fit(Pa, ytr[a])
            inner_lp[ci][np.ix_(b, m.classes_)] = m.predict_log_proba(Pb)
    ba = [float(bas(ytr, lp.argmax(1))) for lp in inner_lp]
    ci = int(np.argmax(ba))                         # 첫 최대 = 작은 C
    names = list(extras)
    P, Es = _prep(X[tr], [X[ev]] + [extras[n] for n in names])
    m = _lr(CS[ci]).fit(P, ytr)
    assert len(m.classes_) == K

    def pr(E):
        return m.predict_log_proba(E)
    return dict(ci=ci, C=CS[ci], inner_ba=ba, inner_lp=inner_lp[ci], ev_lp=pr(Es[0]),
                extras_lp={n: pr(e) for n, e in zip(names, Es[1:])}, n_iter=int(m.n_iter_.max()), dim=int(P.shape[1]))


def fit_full(X, Y, tr, ev, C):
    """R3: 투영 없이 그대로 푼 LR의 평가 행 확률."""
    sc = StandardScaler().fit(np.asarray(X[tr], np.float64))
    m = _lr(C).fit(sc.transform(np.asarray(X[tr], np.float64)), Y[tr])
    return m.predict_proba(sc.transform(np.asarray(X[ev], np.float64)))


def pick_beta(base_tr, lp_tr, ytr):
    """β: 안쪽 이어 붙인 (L0 + β·LR) BA 최대, 동률이면 작은 β."""
    ba = [float(bas(ytr, (base_tr + b * lp_tr).argmax(1))) for b in BETAS]
    return int(np.argmax(ba)), ba


# ---------------------------------------------------------------- .pt (torch 없이)
def read_pt_head(path=PT):
    zf = zipfile.ZipFile(path)
    pre = zf.namelist()[0].split("/")[0]
    dt = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64, "LongStorage": np.int64,
          "IntStorage": np.int32, "BoolStorage": np.bool_, "ByteStorage": np.uint8}

    def rebuild(storage, offset, size, stride, *a):
        if len(size) == 0:
            return storage[offset]
        return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                               strides=tuple(s * storage.itemsize for s in stride)).copy()

    class Dummy:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, *a):
            pass

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name.endswith("Storage"):
                return name
            if name == "_rebuild_tensor_v2":
                return rebuild
            if name == "_rebuild_parameter":
                return lambda d, *a: d
            if mod == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            return Dummy

        def persistent_load(self, pid):
            _, stype, key, _loc, _n = pid
            raw = zf.read(f"{pre}/data/{key}")
            if stype == "BFloat16Storage":
                return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            return np.frombuffer(raw, dt[stype])

    obj = U(zf.open(f"{pre}/data.pkl")).load()
    st = obj["state"] if "state" in obj else obj
    return np.asarray(st["head.weight"], np.float32), np.asarray(st["head.bias"], np.float32)


# ---------------------------------------------------------------- 지표
def nn_ratio(F, pidx, y):
    """5.1 NN: L2 정규화 cos로 다른 prompt 행 중 가장 가까운 행의 라벨이 같은 비율."""
    u = np.asarray(F, np.float64)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    c = u @ u.T
    c[pidx[:, None] == pidx[None, :]] = -np.inf
    return float((y[c.argmax(1)] == y).mean())


def make_squares(n_p=30):
    rng = np.random.default_rng(26500)
    sq = []
    for _ in range(2000):
        g, h = rng.choice(n_p, 2, replace=False)
        a, b = rng.choice(K, 2, replace=False)
        sq.append((g, h, a, b))
    return np.array(sq)


def square_acc(F, table, sq):
    """앵커 (g, a), 후보 (g, b)·(h, a)·(h, b) 중 cos 최대가 (h, a)인 비율. table[p, label] = 행 번호."""
    u = np.asarray(F, np.float64)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    g, h, a, b = sq.T
    anc = u[table[g, a]]
    cands = np.stack([u[table[g, b]], u[table[h, a]], u[table[h, b]]], 1)
    cos = np.einsum("nd,ncd->nc", anc, cands)
    return float((cos.argmax(1) == 1).mean())


def pair_acc(S, y):
    """목표 4쌍 쌍 안 정확도: 정답이 A 또는 B인 행에서 S[A] > S[B]가 정답 쪽인 비율 (쌍별, 4쌍 합침)."""
    out, hit, n = {}, 0.0, 0
    for a, b in T4:
        ia, ib = L_IX[a], L_IX[b]
        r = np.isin(y, [ia, ib])
        acc = float(np.mean((S[r, ia] - S[r, ib] > 0) == (y[r] == ia)))
        out[f"{a}|{b}"] = acc
        hit += acc * r.sum()
        n += r.sum()
    return out, float(hit / n)


def boot_delta(preds_b, preds_c, y, pidx, n_boot=2000, seed=26400):
    """5.1 bootstrap: prompt 30개 복원 추출, 반복 r의 행을 모두 이어 붙여 같은 prompt 가중치. 반환 Δ 표본 (n_boot,)."""
    n_p = int(pidx.max()) + 1

    def hits(preds):
        H = np.zeros((n_p, K))
        N = np.zeros((n_p, K))
        for p in preds:
            np.add.at(H, (pidx, y), (p == y).astype(float))
            np.add.at(N, (pidx, y), 1.0)
        return H, N
    Hb, N = hits(preds_b)
    Hc, _ = hits(preds_c)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, n_p, n_p), minlength=n_p) for _ in range(n_boot)]).astype(float)
    nn_ = W @ N
    ok = nn_ > 0
    ba = lambda H: np.nanmean(np.where(ok, (W @ H) / np.where(ok, nn_, 1), np.nan), axis=1)  # noqa: E731
    return ba(Hb) - ba(Hc)
