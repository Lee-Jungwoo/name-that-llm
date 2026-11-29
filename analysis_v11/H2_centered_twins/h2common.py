"""실험 11-H2 (Centered Twins) 공통 코드.

- 묶음 중심화: CSR 행렬의 행 묶음마다 TF-IDF 평균(자기 자신 포함)을 절댓값 상위 k개로 자른 뒤 뺍니다.
  결과 행의 0 아닌 자리는 (그 행의 자리) ∪ (잘린 평균의 자리)이고, 행 안은 열 번호 순입니다.
- v10 노트북의 topic_clusters, center_by_cluster (그대로 복사)
- 평가 함수: analysis_hard_pairs/ngram_source_balance_eval.py의 lsm, best_t, gated, boot (그 파일은 import하면 바로
  실행되므로 복사). H1 할당(S1 방식: 묶음마다 scipy 직사각 Hungarian, 18 초과 묶음의 남는 행은 argmax).
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "out" / "v11" / "H2"
LOGS = HERE / "logs"
K_GRID = (500, 1000, 2000, 4000)
CAPTURE_MIN = 0.80
MEM_CAP_GB = 7.0
CHUNK_CELLS = 2e7
MIN_GROUP = 6  # 중심화에 쓰는 묶음 크기(그리고 풀 묶음의 서로 다른 라벨 수) 하한


# ---------------------------------------------------------------- 묶음 중심화
def group_mean(xd, xi, xp, rows):
    """rows 행들의 TF-IDF 평균. 반환: 열(정렬), 평균값, 그 열을 가진 행 수, 그리고 모은 원소(행 번호, 열 위치, 값)."""
    xp = np.asarray(xp, dtype=np.int64)
    st, en = xp[rows], xp[rows + 1]
    lens = en - st
    src = np.concatenate([np.arange(a, b) for a, b in zip(st, en)]) if len(rows) else np.zeros(0, np.int64)
    if len(src) and src[-1] - src[0] + 1 == len(src):
        cols, vals = np.asarray(xi[src[0]:src[-1] + 1]), np.asarray(xd[src[0]:src[-1] + 1], dtype=np.float64)
    else:
        cols, vals = np.asarray(xi[src]), np.asarray(xd[src], dtype=np.float64)
    rid = np.repeat(np.arange(len(rows)), lens)
    u, inv = np.unique(cols, return_inverse=True)
    m = np.bincount(inv, weights=vals, minlength=len(u)) / len(rows)
    cnt = np.bincount(inv, minlength=len(u))
    return u, m, cnt, (rid, inv, vals)


def top_k(m, k):
    """절댓값 상위 k개의 위치(정렬). k None이면 전부."""
    if k is None or k >= len(m):
        return np.arange(len(m))
    return np.sort(np.argsort(-np.abs(m), kind="stable")[:k])


def center_block(xd, xi, xp, rows, k):
    """한 묶음(rows)의 중심화 행들. 반환: data(float64), indices(int32), 행마다 원소 수."""
    u, m, _, (rid, inv, vals) = group_mean(xd, xi, xp, rows)
    sel = top_k(m, k)
    n = len(rows)
    step = max(1, int(CHUNK_CELLS // max(len(u), 1)))  # 큰 묶음은 행을 나눠 (밀집 부분 행렬 <= CHUNK_CELLS칸)
    ds, cs, ls = [], [], []
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        e = (rid >= r0) & (rid < r1)
        D = np.zeros((r1 - r0, len(u)))
        D[rid[e] - r0, inv[e]] = vals[e]
        D[:, sel] -= m[sel]
        mask = np.zeros((r1 - r0, len(u)), bool)
        mask[rid[e] - r0, inv[e]] = True
        mask[:, sel] = True
        r, c = np.nonzero(mask)  # 행 우선 순서 -> 행 안은 열 번호 순 (u가 정렬돼 있음)
        ds.append(D[r, c]); cs.append(u[c].astype(np.int32)); ls.append(np.bincount(r, minlength=r1 - r0))
    return np.concatenate(ds), np.concatenate(cs), np.concatenate(ls)


def added_curve(xd, xi, xp, rows, kmax):
    """k = 1..kmax에서 중심화가 이 묶음에 더하는 원소 수: sum_{j<=k} (n - c_j), c_j = 상위 j번째 평균 열을 가진 행 수."""
    u, m, cnt, _ = group_mean(xd, xi, xp, rows)
    order = np.argsort(-np.abs(m), kind="stable")
    add = np.cumsum(len(rows) - cnt[order])
    out = np.empty(kmax, np.int64)
    L = min(kmax, len(add))
    out[:L] = add[:L]
    out[L:] = add[-1] if len(add) else 0
    return out


def capture(xd, xi, xp, rows, ks):
    """절댓값 상위 k개가 평균의 제곱 노름에서 차지하는 비율."""
    _, m, _, _ = group_mean(xd, xi, xp, rows)
    v = np.sort(np.abs(m))[::-1] ** 2
    t = v.sum()
    return [float(v[:k].sum() / t) for k in ks]


def center_matrix(X_parts, groups, k, out_prefix=None, n_feat=None):
    """groups(행 번호 배열의 목록) 순서대로 중심화 행을 이어 붙인 CSR 부분 (data float32, indices int32, indptr int64).

    out_prefix를 주면 상한 크기의 .npy memmap에 직접 채우고(중간 복사본 없음) 실제 nnz만큼 잘라서 돌려줍니다.
    """
    xd, xi, xp = X_parts
    xp64 = np.asarray(xp, dtype=np.int64)
    n_rows = int(sum(len(g) for g in groups))
    base = int(sum((xp64[g + 1] - xp64[g]).sum() for g in groups))
    if out_prefix is None:
        chunks_d, chunks_i, lens_all = [], [], []
        for g in groups:
            d, i, l = center_block(xd, xi, xp, g, k)
            chunks_d.append(d.astype(np.float32)); chunks_i.append(i); lens_all.append(l)
        lens_all = np.concatenate(lens_all)
        indptr = np.concatenate([[0], np.cumsum(lens_all)]).astype(np.int64)
        return np.concatenate(chunks_d), np.concatenate(chunks_i), indptr
    from numpy.lib.format import open_memmap
    cap = base + n_rows * (k if k is not None else n_feat)
    data = open_memmap(f"{out_prefix}_data.npy", mode="w+", dtype=np.float32, shape=(cap,))
    indices = open_memmap(f"{out_prefix}_indices.npy", mode="w+", dtype=np.int32, shape=(cap,))
    indptr = np.zeros(n_rows + 1, np.int64)
    off, r0 = 0, 0
    for g in groups:
        d, i, l = center_block(xd, xi, xp, g, k)
        data[off:off + len(d)] = d; indices[off:off + len(i)] = i
        indptr[r0 + 1:r0 + len(g) + 1] = off + np.cumsum(l)
        off += len(d); r0 += len(g)
    data.flush(); indices.flush()
    np.save(f"{out_prefix}_indptr.npy", indptr)
    return data[:off], indices[:off], indptr


def load_centered(prefix):
    indptr = np.load(f"{prefix}_indptr.npy")
    nnz = int(indptr[-1])
    return np.load(f"{prefix}_data.npy", mmap_mode="r")[:nnz], np.load(f"{prefix}_indices.npy", mmap_mode="r")[:nnz], indptr


def groups_of(labels, rows=None):
    """같은 값끼리 묶은 행 번호 목록(값 순서). rows를 주면 그 행들만."""
    rows = np.arange(len(labels)) if rows is None else np.asarray(rows)
    lab = np.asarray(labels)[rows]
    order = np.argsort(lab, kind="stable")
    _, starts = np.unique(lab[order], return_index=True)
    return [rows[s] for s in np.split(order, starts[1:])]


def dense_center(Z, labels):
    """밀집 행렬 Z의 행에서 같은 묶음 평균(자기 포함)을 뺍니다."""
    Z = np.asarray(Z, dtype=np.float64)
    _, inv = np.unique(np.asarray(labels), return_inverse=True)
    s = np.zeros((inv.max() + 1, Z.shape[1]))
    np.add.at(s, inv, Z)
    return Z - (s / np.bincount(inv)[:, None])[inv]


# ---------------------------------------------------------------- v10 노트북 (그대로)
def topic_clusters(texts, distance):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32).fit_transform(texts).toarray()
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                   distance_threshold=distance).fit_predict(X)


def center_by_cluster(lp, clusters, strength):
    out = lp.copy()
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        if 2 <= len(idx) <= 18:
            out[idx] = lp[idx] - strength * lp[idx].mean(0)
    return out


def purity(clusters, prompt):
    """묶음 안 최빈 프롬프트 비율(행 가중)."""
    tot = 0
    for c in np.unique(clusters):
        _, cnt = np.unique(prompt[clusters == c], return_counts=True)
        tot += cnt.max()
    return tot / len(prompt)


# ---------------------------------------------------------------- 평가 (ngram_source_balance_eval.py에서 복사)
from scipy.special import log_softmax, logsumexp  # noqa: E402

GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
EVAL_LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
               "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
               "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
               "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
FAMILIES = {p: [i for i, l in enumerate(EVAL_LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}


class Eval:
    def __init__(self):
        v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
        self.y, self.fold, self.prompt = v4["y"], v4["fold"], v4["prompt_id"]
        self.folds = [(np.where(self.fold != k)[0], np.where(self.fold == k)[0]) for k in range(5)]
        self.z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
        assert (self.z["y"] == self.y).all()
        self.L_other = {k: self.lsm(self.z[f"{k}_logits"], self.best_t(self.z[f"{k}_logits"])) for k in ("lora", "deb")}

    @staticmethod
    def lsm(x, t):
        x = x / t
        return x - logsumexp(x, axis=1, keepdims=True)

    def best_t(self, s, rows=None):
        y = self.y
        rows = np.arange(len(y)) if rows is None else rows
        return GRID[int(np.argmin([-self.lsm(s[rows], t)[np.arange(len(rows)), y[rows]].mean() for t in GRID]))]

    def gated(self, ng):
        """v10 커널과 같은 블렌드 + 회사 게이트에서 n-gram 로짓만 바꿉니다."""
        from sklearn.linear_model import LogisticRegression
        y = self.y
        L = {"ng": self.lsm(ng, self.best_t(ng)), **self.L_other}
        blend = sum(FIXED[k] * L[k] for k in FIXED)
        out = blend.copy()
        for name, cols in FAMILIES.items():
            feat = np.hstack([L[k][:, cols] for k in ("ng", "lora", "deb")])
            spec = np.zeros((len(y), len(cols)))
            for a, b in self.folds:
                r = a[np.isin(y[a], cols)]
                spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(
                    feat[r], np.searchsorted(cols, y[r])).predict_log_proba(feat[b])
            sub = out[:, cols]
            mass = logsumexp(sub, axis=1, keepdims=True)
            new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass
            out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
        return blend, out

    def boot(self, pa, pb, n=1000, seed=0):
        """프롬프트 단위 paired bootstrap: BA(pb) − BA(pa). 반환 (점 추정, 2.5%, 97.5%, P>0)."""
        from sklearn.metrics import balanced_accuracy_score as bas
        y, prompt = self.y, self.prompt
        rng = np.random.default_rng(seed)
        ups = np.unique(prompt)
        rows = {u: np.where(prompt == u)[0] for u in ups}
        d = []
        for _ in range(n):
            idx = np.concatenate([rows[u] for u in rng.choice(ups, len(ups))])
            d.append(bas(y[idx], pb[idx]) - bas(y[idx], pa[idx]))
        d = np.array(d)
        return bas(y, pb) - bas(y, pa), np.percentile(d, 2.5), np.percentile(d, 97.5), np.mean(d > 0)


def assign_s1(lp, groups):
    """H1 할당 (S1 방식): 묶음마다 −lp 합 최소의 직사각 Hungarian. 18 초과 묶음의 남는 행은 argmax."""
    from scipy.optimize import linear_sum_assignment
    pred = lp.argmax(1)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) < 2:
            continue
        r, c = linear_sum_assignment(-lp[idx])
        pred[idx[r]] = c
    return pred

