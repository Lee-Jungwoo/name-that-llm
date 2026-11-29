"""08_hard_pairs.md 6장: v10 OOF로 헷갈리는 쌍을 다시 봅니다. CPU만 씁니다(약 15분).

입력
  - data/train.csv, analysis_v4/oof_v4.npz (fold), analysis_v{8,9,10}/oof_v*.npz (세 분기 OOF 로짓)
  - Open Pool: ntl_open_pool.parquet (경로를 첫 번째 인자로). hard_pairs.py와 같은 행을 쓰고, train 지문과 같은 지문은 뺍니다.
계산
  1. 버전별 게이트 뒤 BA와 BA 손실 분해(같은 회사 오답, 묶음 세 개)
  2. v10 분기별 라벨 recall과 예측 수(정답 150), 최종 예측도 같이
  3. 8쌍의 쌍 AUC: 분기별(v10), 최종(v8 / v9 / v10)
  4. 학습 없이 할 수 있는 것: 세 분기 로짓 54개 스태킹 LR, 라벨별 bias 18개, fable-5 · GLM 3-way 게이트 (모두 fold 밖에서 학습)
  5. 묶음 전용 TF-IDF 분류기(풀로 학습)의 train 쌍 AUC와 v10 최종 쌍 AUC 비교
  6. 풀 안 held-out(prompt_canon 그룹) AUC, 같은 출처 안 AUC, train AUC, source_dataset만으로 낸 AUC
  7. 공유 출처 + 출처 안 균형 표본 vs 같은 크기 무작위 표본으로 학습했을 때 train AUC

사용: python analysis_hard_pairs/v10_followup.py <ntl_open_pool.parquet> > analysis_hard_pairs/logs/v10_followup.log
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import log_softmax, logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
IX = {l: i for i, l in enumerate(LABELS)}
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
GROUPS = {"fable-5 + GLM": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
          "gemini flash 3": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
          "gpt-5.6 3": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]

v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold = v4["y"], v4["fold"]
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
N = np.bincount(y)


def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s):
    return GRID[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in GRID]))]


def gated(path):
    """hard_pairs.py와 같은 블렌드 + 회사 게이트. (게이트 뒤 log 점수, 분기별 log 확률, 블렌드, ids)"""
    z = np.load(path, allow_pickle=True)
    assert (z["y"] == y).all()
    L = {k: lsm(z[f"{k}_logits"], best_t(z[f"{k}_logits"])) for k in ("ng", "lora", "deb")}
    blend = sum(FIXED[k] * L[k] for k in FIXED)
    out = blend.copy()
    for name, cols in FAMILIES.items():
        feat = np.hstack([L[k][:, cols] for k in ("ng", "lora", "deb")])
        spec = np.zeros((len(y), len(cols)))
        for a, b in folds:
            r = a[np.isin(y[a], cols)]
            spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(
                feat[r], np.searchsorted(cols, y[r])).predict_log_proba(feat[b])
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
    return out, L, blend, z["ids"]


def conf(p):
    C = np.zeros((18, 18), int)
    np.add.at(C, (y, p), 1)
    return C


def fam(i):
    return next((k for k, c in FAMILIES.items() if i in c), LABELS[i])


def pair_auc(S, A, B):
    a, b = IX[A], IX[B]
    m = np.isin(y, [a, b])
    return roc_auc_score((y[m] == a).astype(int), S[m][:, a] - S[m][:, b])


V = {v: gated(ROOT / f"analysis_{v}/oof_{v}.npz") for v in ("v8", "v9", "v10")}
assert all((V[v][3] == V["v8"][3]).all() for v in V)
O10, L10, B10, ids = V["v10"]

# ---------------------------------------------------------------- 1. BA 손실 분해
print("== 1. 게이트 뒤 BA와 BA 손실 분해 (BA 손실 = 1 − BA = 라벨별 오답률 평균)")
for v, (O, _, _, _) in V.items():
    p = O.argmax(1)
    C = conf(p)
    loss = 1 - bas(y, p)
    within = sum(C[i, j] / N[i] for i in range(18) for j in range(18) if i != j and fam(i) == fam(j)) / 18
    s = f"{v:4s} BA {bas(y, p):.4f} | 손실 {loss:.4f}, 같은 회사 오답 {within:.4f} ({within / loss:.0%})"
    for g, labs in GROUPS.items():
        cl = [IX[l] for l in labs]
        w = sum(C[i, j] / N[i] for i in cl for j in cl if i != j) / 18
        s += f" | {g} 안 {w:.4f} ({w / loss:.0%})"
    print(s)

# ---------------------------------------------------------------- 2. 분기별 recall과 예측 수
print("\n== 2. v10 분기별 단독 argmax: recall / 예측 수 (정답 150, claude-fable-5만 149)")
P = {k: L10[k].argmax(1) for k in ("ng", "lora", "deb")}
P["final"] = O10.argmax(1)
print(f"  {'라벨':24s} " + " ".join(f"{k:>14s}" for k in P))
for i in range(18):
    print(f"  {LABELS[i]:24s} " + " ".join(f"{(P[k][y == i] == i).mean():.3f} / {(P[k] == i).sum():3d}" for k in P))
for k in P:
    cnt = np.bincount(P[k], minlength=18)
    print(f"  {k:5s}: BA {bas(y, P[k]):.4f}, 예측 수 범위 {cnt.min()} ~ {cnt.max()}, |예측 수 − 정답 수| 평균 {np.abs(cnt - N).mean():.1f}")

# ---------------------------------------------------------------- 3. 쌍 AUC
print("\n== 3. 쌍 AUC (A, B 지문 약 300개를 log p(A) − log p(B)로 줄 세움)")
print(f"  {'A · B':42s} {'ng':>6s} {'lora':>6s} {'deb':>6s} | {'v8':>6s} {'v9':>6s} {'v10':>6s}")
for A, B in PAIRS:
    br = " ".join(f"{pair_auc(L10[k], A, B):6.3f}" for k in ("ng", "lora", "deb"))
    fi = " ".join(f"{pair_auc(V[v][0], A, B):6.3f}" for v in V)
    print(f"  {A + ' · ' + B:42s} {br} | {fi}")

# ---------------------------------------------------------------- 4. 학습 없이 할 수 있는 것
print("\n== 4. 학습 없이 (모두 fold 밖에서 학습, v10 OOF)")
print(f"  고정 블렌드 {bas(y, B10.argmax(1)):.4f} | 게이트 뒤 {bas(y, O10.argmax(1)):.4f}")
ok = {k: P[k] == y for k in P}
print(f"  세 분기 중 하나라도 1순위가 정답 {np.mean(ok['ng'] | ok['lora'] | ok['deb']):.3f} | LoRA·DeBERTa 중 하나 "
      f"{np.mean(ok['lora'] | ok['deb']):.3f} | 최종 정확도 {ok['final'].mean():.3f}")
X = np.hstack([L10[k] for k in ("ng", "lora", "deb")])
for c in (0.03, 0.1, 0.3, 1.0):
    st = np.zeros((len(y), 18))
    for a, b in folds:
        st[b] = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(X[a], y[a]).predict_log_proba(X[b])
    print(f"  스태킹 LR(로짓 54개, C = {c}): BA {bas(y, st.argmax(1)):.4f}")


def fit_bias(S, yy, it=300, lr=0.05):
    """라벨 균형 가중 cross-entropy를 줄이는 라벨별 bias 18개"""
    b = np.zeros(18)
    w = 1 / np.bincount(yy, minlength=18)[yy]
    for _ in range(it):
        q = np.exp(S + b)
        q /= q.sum(1, keepdims=True)
        g = (q * w[:, None]).sum(0) - np.bincount(yy, weights=w, minlength=18)
        b -= lr * g / w.sum() * 18
    return b


pb = np.zeros(len(y), int)
for a, b in folds:
    pb[b] = (B10[b] + fit_bias(B10[a], y[a])).argmax(1)
print(f"  블렌드 + 라벨별 bias 18개: BA {bas(y, pb):.4f}")
cols = [IX[l] for l in GROUPS["fable-5 + GLM"]]
feat = np.hstack([L10[k][:, cols] for k in ("ng", "lora", "deb")])
spec = np.zeros((len(y), 3))
for a, b in folds:
    r = a[np.isin(y[a], cols)]
    spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(feat[r], np.searchsorted(cols, y[r])).predict_log_proba(feat[b])
base = O10.argmax(1)
for al in (0.25, 0.5, 0.75, 1.0):
    out = O10.copy()
    sub = out[:, cols]
    mass = logsumexp(sub, axis=1, keepdims=True)
    new = log_softmax((1 - al) * (sub - mass) + al * spec, axis=1) + mass
    out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
    p = out.argmax(1)
    print(f"  게이트 뒤 + fable-5 · GLM 3-way 게이트 α = {al}: BA {bas(y, p):.4f}, 바뀐 지문 {(p != base).sum()}, "
          f"고침 {((p == y) & (base != y)).sum()}, 망침 {((p != y) & (base == y)).sum()}", flush=True)

# ---------------------------------------------------------------- 풀
train = pd.read_csv(ROOT / "data/train.csv").set_index("id").loc[ids].reset_index()
assert (train.model.map(IX).values == y).all()
pool = pd.read_parquet(sys.argv[1], columns=["text", "model", "prompt_canon", "flag_kb_proxy_after_ruling", "source_dataset"])
pool = pool[(~pool.flag_kb_proxy_after_ruling.astype(str).eq("True")) & (pool.prompt_canon != "")]
pool = pool.drop_duplicates("text")
pool = pool[~pool.text.isin(set(train.text))].reset_index(drop=True)
print(f"\n풀: {len(pool):,}개 (hard_pairs.py와 같은 행에서 train 지문과 같은 지문 제외)")


class Tfidf:
    """단어 1·2-gram + 문자 2~5-gram TF-IDF"""

    def fit(self, texts):
        self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=300000,
                                 sublinear_tf=True, lowercase=False)
        return hstack([self.w.fit_transform(texts), self.c.fit_transform(texts)]).tocsr()

    def __call__(self, texts):
        return hstack([self.w.transform(texts), self.c.transform(texts)]).tocsr()


def balanced(P, seed=0):
    k = P.model.value_counts().min()
    return P.groupby("model", group_keys=False).sample(k, random_state=seed)


# ---------------------------------------------------------------- 5. 묶음 전용 분류기
print("\n== 5. 묶음 전용 TF-IDF + LR (풀의 그 라벨 지문 전부로 학습, class_weight balanced, C = 4) → train 쌍 AUC")
for labs in (["gemini-3.7-flash", "gemini-3.8-flash"], GROUPS["fable-5 + GLM"]):
    Pp = pool[pool.model.isin(labs)]
    T = train[train.model.isin(labs)]
    tf = Tfidf()
    clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(tf.fit(Pp.text), Pp.model)
    lp = clf.predict_log_proba(tf(T.text))
    cl = list(clf.classes_)
    print(f"  풀 {Pp.model.value_counts().to_dict()}")
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            A, B = labs[i], labs[j]
            m = T.model.isin([A, B]).values
            yy = (T.model[m] == A).values.astype(int)
            s_sp = lp[m][:, cl.index(A)] - lp[m][:, cl.index(B)]
            rows = T.index[m]
            s10 = O10[rows, IX[A]] - O10[rows, IX[B]]
            zs = lambda s: (s - s.mean()) / s.std()
            print(f"  {A} · {B}: 전용 {roc_auc_score(yy, s_sp):.3f} | v10 최종 {roc_auc_score(yy, s10):.3f} | "
                  f"v10 + 전용 (표준화 점수 합) {roc_auc_score(yy, zs(s10) + zs(s_sp)):.3f}", flush=True)

# ---------------------------------------------------------------- 6. 풀 안 vs train, 출처
print("\n== 6. 쌍마다 풀로 TF-IDF + LR (클래스 균형, C = 4): 풀 held-out(prompt_canon 그룹 20%) / 같은 출처 안 / train, "
      "source_dataset만으로 낸 AUC")
for A, B in PAIRS:
    Pp = balanced(pool[pool.model.isin([A, B])])
    src_frac = Pp.groupby("source_dataset").model.apply(lambda s: (s == A).mean())
    auc_src = roc_auc_score(Pp.model == A, Pp.source_dataset.map(src_frac))
    n_src = Pp.source_dataset.nunique()
    n_shared = int((Pp.groupby("source_dataset").model.nunique() == 2).sum())
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(Pp, groups=Pp.prompt_canon))
    Ptr, Pte = Pp.iloc[tr], Pp.iloc[te]
    tf = Tfidf()
    clf = LogisticRegression(C=4.0, max_iter=3000).fit(tf.fit(Ptr.text), Ptr.model == A)
    s_te = clf.decision_function(tf(Pte.text))
    a_pool = roc_auc_score(Pte.model == A, s_te)
    within = [(s, roc_auc_score(d.model == A, s_te[Pte.index.get_indexer(d.index)]), len(d))
              for s, d in Pte.groupby("source_dataset") if d.model.nunique() == 2 and len(d) >= 200]
    w_auc = np.average([w[1] for w in within], weights=[w[2] for w in within]) if within else float("nan")
    T = train[train.model.isin([A, B])]
    a_tr = roc_auc_score(T.model == A, clf.decision_function(tf(T.text)))
    print(f"  {A + ' · ' + B:42s} 클래스당 {len(Pp) // 2:6,d} | 풀 held-out {a_pool:.3f} | 같은 출처 안(지문 200개 이상 출처 "
          f"{len(within)}개, 가중 평균) {w_auc:.3f} | train {a_tr:.3f} | 출처만 {auc_src:.3f} (출처 {n_src}개, 두 모델이 다 있는 출처 {n_shared}개)",
          flush=True)
    for s, a, n in within:
        print(f"      {s}: {a:.3f} (지문 {n})")

# ---------------------------------------------------------------- 7. 공유 출처 + 출처 안 균형
print("\n== 7. 같은 크기 표본으로 학습한 train AUC: 모든 출처 무작위 vs 공유 출처만 + 출처마다 두 모델 수를 같게")
for A, B in (PAIRS[0], PAIRS[2], PAIRS[3], PAIRS[7]):
    Pp = pool[pool.model.isin([A, B])]
    T = train[train.model.isin([A, B])]
    shared = Pp.groupby("source_dataset").model.nunique().pipe(lambda s: s[s == 2].index)
    S = Pp[Pp.source_dataset.isin(shared)]
    S = pd.concat([balanced(d) for _, d in S.groupby("source_dataset")])
    k = len(S) // 2
    R = Pp.groupby("model", group_keys=False).sample(k, random_state=0)
    res = []
    for D in (R, S):
        tf = Tfidf()
        clf = LogisticRegression(C=4.0, max_iter=3000).fit(tf.fit(D.text), D.model == A)
        res.append(roc_auc_score(T.model == A, clf.decision_function(tf(T.text))))
    print(f"  {A + ' · ' + B:42s} 클래스당 {k:6,d} | 무작위 {res[0]:.3f} | 공유 출처 균형 {res[1]:.3f} | 차이 {res[1] - res[0]:+.3f}",
          flush=True)
