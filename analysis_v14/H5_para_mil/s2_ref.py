# S2 기준 숫자 (v14-H5 design.md 2장): 문장 창 분할 분포, 창 행렬 크기 비율, fold 0 분기 사이 불일치율.
# 읽기만 합니다. 대회 지문 원문은 출력하지 않습니다.
#  A. train·test 지문: 줄바꿈 수, 문장 수(노트북 문체 셀 SENT_RE), 단어 수, 설계 3.1절 창 규칙의 창 수 분포.
#  B. n-gram 풀 표본(out/pool/cache_n5000, v8 시드 0 표본 88,107행): 문체 캐시 S_pool의 n_sents(log1p)로 창 수 분포.
#  C. 창 행렬 크기: train 2,699행으로 4뷰 TF-IDF(노트북 VIEWS 그대로)를 맞추고, 글 단위 대 창 단위 0 아닌 원소 수 비율.
#  D. fold 0(540행) 분기 사이 1순위 불일치율, 단독 BA, V11 SK 오답 200개 중 단독 정답 수.
import sys, re, time
import numpy as np, pandas as pd
sys.path.insert(0, "analysis_v12/H1_blend_w")
sys.path.insert(0, "analysis_v14/H5_para_mil")
from h1lib import Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas
from seg import split_windows, SENT_RE  # 설계 3.1절 규칙 (S2 작성, S3가 그대로 씀)
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp

t0 = time.time()
q = lambda a, ps=(5, 25, 50, 75, 95, 99): np.percentile(a, ps).round(1).tolist()
tr = pd.read_csv("data/name-that-llm/train.csv"); te = pd.read_csv("data/name-that-llm/test.csv")
print("A. 지문 분포 (분위 5/25/50/75/95/99)")
for name, df in (("train", tr), ("test(로컬 3행)", te)):
    t = df.text.astype(str)
    ns = t.map(lambda s: len([x for x in SENT_RE.split(s.strip()) if x]))
    nw = t.str.split().str.len()
    W = t.map(split_windows)
    m = W.map(len)
    ww = np.concatenate([[len(w.split()) for w in ws] for ws in W])
    print(f"  {name}: 행 {len(df)} | 줄바꿈 있는 지문 {(t.str.count(chr(10)) > 0).sum()} | 단어 {q(nw)} | 문장 {q(ns)}")
    print(f"    창 수 {q(m)} | 창 1개 지문 비율 {(m == 1).mean():.3f} | 창 수 분포 {np.bincount(m).tolist()} | 창 합 {m.sum()}")
    print(f"    창 단어 수 {q(ww)} | 창 문장 수 평균 {(ns / m).mean():.2f}")
    if name == "train":
        tr_m = m.values; tr_W = W

print("B. n-gram 풀 표본 (cache_n5000 S_pool의 n_sents, n_words)")
S = np.expm1(np.load("out/pool/cache_n5000/S_pool.npy").astype(np.float64))
pn_s = np.rint(S[:, 1]).astype(int); pn_w = np.rint(S[:, 0]).astype(int)
from seg import n_windows
pm = np.array([n_windows(a, b) for a, b in zip(pn_s, pn_w)])
print(f"  행 {len(S)} | 단어 {q(pn_w)} | 문장 {q(pn_s)} | 창 수 {q(pm)} | 창 1개 비율 {(pm == 1).mean():.3f}")
print(f"  창 수 분포 {np.bincount(pm).tolist()} | 창 합 {pm.sum():,} (글 대비 {pm.sum() / len(S):.2f}배)")
St = np.expm1(np.load("out/pool/cache_n5000/S_train.npy").astype(np.float64))
tm2 = np.array([n_windows(int(round(a)), int(round(b))) for a, b in zip(St[:, 1], St[:, 0])])
print(f"  점검: S_train으로 셈한 train 창 수 = A의 창 수 같은 행 {(tm2 == tr_m).mean():.4f}")

print("C. 창 행렬 크기 (train 2,699행으로 맞춘 노트북 4뷰)")
exec(re.search(r"FUNCTION_WORDS = .*?\n\n\nVIEWS = \[.*?\n\]\n", "".join(
    "".join(c["source"]) for c in __import__("json").load(open("name_that_llm_v11.ipynb"))["cells"]), re.S).group(0))
docs = tr.text.astype(str).tolist(); wins = [w for ws in tr_W for w in ws]
nd = nw_ = 0
for vname, fn, opts, wt in VIEWS:
    v = TfidfVectorizer(lowercase=False, sublinear_tf=True, min_df=2, dtype=np.float32, **opts)
    prep = (lambda ts: [fn(x) for x in ts]) if fn else list
    Xd = v.fit_transform(prep(docs)); Xw = v.transform(prep(wins))
    nd += Xd.nnz; nw_ += Xw.nnz
    print(f"  {vname}: 글 nnz {Xd.nnz:,} | 창 nnz {Xw.nnz:,} | 비율 {Xw.nnz / Xd.nnz:.3f}")
print(f"  4뷰 합 비율 {nw_ / nd:.3f} | 행 비율 {len(wins) / len(docs):.2f}")

print("D. fold 0 분기 (540행)")
D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
sk = sinkhorn_balance(b.gate(b.blend(W_BASE))).argmax(1)
f0 = fold == 0; w0 = f0 & (sk != y)
v4 = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)["lora_oof"]
BR = {"ng v8": D["ng"], "4B v9": D["lora"], "deb H4": deb, "v4 4B": v4}
P = {k: z.argmax(1) for k, z in BR.items()}
print(f"  V11 SK fold 0 BA {bas(y[f0], sk[f0]):.4f}, 오답 {int(w0.sum())}")
for k, p in P.items():
    print(f"  {k:7s} 단독 BA {bas(y[f0], p[f0]):.4f} | SK 오답 중 정답 {int((w0 & (p == y)).sum())} | 불일치 "
          + " ".join(f"vs {k2} {np.mean(p[f0] != p2[f0]):.4f}" for k2, p2 in P.items() if k2 != k))
print(f"  시간 {time.time() - t0:.0f}초")
