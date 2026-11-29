"""08_hard_pairs.md 5.7절: 헷갈리는 쌍의 길이 의존은 어느 분기에서 오고, 그 길이 규칙을 어디서 배웠는가. CPU만 씁니다.

입력
  - data/train.csv, analysis_v4/oof_v4.npz (fold), analysis_v10/oof_v10.npz (v10 세 분기 OOF)
  - 예전 OOF(분기마다 학습 데이터가 다른 것): analysis_v4/oof_v1.npz(n-gram train만), out/v5/ngram_oof_alpha*.npz
    (n-gram 풀 45,000행), out/pool/ngram_oof_n*.npz(n-gram 풀 88,107~128,107행), analysis_v8/oof_v8.npz
    (LoRA·DeBERTa Stage 1이 풀 45,000행 표본). 파일이 없으면 그 줄은 건너뜁니다.
  - Open Pool: 첫 번째 인자(모델이 학습한 11/18 고정판). 두 번째 인자를 주면 같은 풀 계산(3장)만 그 판으로도 해서
    문서의 기존 숫자(11/25 판으로 낸 dz, 출처만 AUC)와 맞는지 봅니다. 필터는 hard_pairs.py와 같고 train 지문은 뺍니다.
계산
  1. 쌍마다 분기(ng, lora, deb), 블렌드, 게이트 뒤의 쌍 점수 s = log p(A) − log p(B)에 대해
     ρ(s, 단어 수), 라벨 안 ρ, 기대 ρ, 짝 차이 ρ, 쌍 AUC, 단어 수 사분위 구간 안 AUC, 단어 수 회귀 잔차 AUC
  2. train의 진짜 길이 신호: 단어 수만 AUC, ρ(라벨, 단어 수), 같은 프롬프트 짝에서 A가 더 긴 비율, 짝 dz
  3. 예전 OOF로 분기마다 학습 데이터(train만 / 풀 표본 크기 / 문체 길이 피처)에 따라 길이 의존이 어떻게 바뀌는지
  4. 풀의 라벨·길이 상관: 단어 수만 AUC를 (a) 풀 전체 (b) 같은 출처 안 (c) 같은 prompt_canon 짝 안에서.
     출처 평균 길이만으로 낸 AUC, 출처만으로 낸 AUC(5.4절 방식)도 같이
  5. 풀만으로 학습한 쌍별 TF-IDF + LR(5.4절 7번과 같은 표본: 모든 출처 무작위 / 공유 출처 + 출처 안 균형)이
     train에서 보이는 길이 의존

사용: python -I -W ignore analysis_hard_pairs/length_diag.py data/open-pool/ntl_open_pool.parquet \
          [out/pool_new_20261125/ntl_open_pool.parquet] > analysis_hard_pairs/logs/length_diag.log
"""
import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import log_softmax, logsumexp
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score

T0 = time.time()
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
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
FOCUS = PAIRS[:4]
WR = re.compile(r"[A-Za-z’']+")  # hard_pairs.py와 같은 단어 수
OUT = Path(__file__).resolve().parent / "out"  # CSV (git에서 빠짐)
OUT.mkdir(exist_ok=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


# ---------------------------------------------------------------- v10 블렌드 + 게이트 (v10_followup.py와 같음)
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold = v4["y"], v4["fold"]
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]


def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s):
    return GRID[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in GRID]))]


z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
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
print(f"v10 OOF BA: 블렌드 {bas(y, blend.argmax(1)):.4f} -> 게이트 뒤 {bas(y, out.argmax(1)):.4f} (문서 0.6320 -> 0.6387)")

TRAIN_CSV = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
train = pd.read_csv(TRAIN_CSV).set_index("id").loc[z["ids"]].reset_index()
assert (train.model.map(IX).values == y).all()
nw = train.text.map(lambda t: len(WR.findall(t))).values.astype(float)
prompt = train.prompt_id.values
SCORES = {"ng": L["ng"], "lora": L["lora"], "deb": L["deb"], "블렌드": blend, "게이트 뒤": out}


# ---------------------------------------------------------------- 지표
def rk(x):
    return pd.Series(x).rank().values


def pair_stats(S, A, B):
    """쌍 점수 s = S[A] − S[B] (A, B 지문만)에 대한 길이 지표."""
    a, b = IX[A], IX[B]
    m = np.isin(y, [a, b])
    s, n, yy, pr = S[m, a] - S[m, b], nw[m], (y[m] == a).astype(int), prompt[m]
    r = {}
    r["rho"] = spearmanr(s, n).statistic
    # 라벨 안 ρ: A 지문끼리, B 지문끼리 잰 ρ의 지문 수 가중 평균. 라벨이 같은데도 길이에 따라 점수가 움직이는 정도
    r["rho_in"] = np.average([spearmanr(s[yy == c], n[yy == c]).statistic for c in (1, 0)],
                             weights=[(yy == 1).sum(), (yy == 0).sum()])
    # 기대 ρ: 점수가 라벨을 통해서만 길이와 엮였다면(라벨이 주어지면 점수와 길이가 독립) 나올 순위 상관
    #         = corr(rank s, y) × corr(y, rank n)
    r["rho_exp"] = np.corrcoef(rk(s), yy)[0, 1] * np.corrcoef(yy, rk(n))[0, 1]
    r["auc"] = roc_auc_score(yy, s)
    q = pd.qcut(n, 4, labels=False, duplicates="drop")
    w = [(roc_auc_score(yy[q == k], s[q == k]), (q == k).sum()) for k in np.unique(q) if len(set(yy[q == k])) == 2]
    r["auc_bin"] = np.average([v for v, _ in w], weights=[c for _, c in w])
    coef = np.polyfit(n, s, 1)
    r["auc_res"] = roc_auc_score(yy, s - np.polyval(coef, n))
    # 같은 프롬프트 짝: Δs = s(A 지문) − s(B 지문), Δn = 단어 수(A 지문) − 단어 수(B 지문)
    d = pd.DataFrame(dict(p=pr, yy=yy, s=s, n=n)).pivot_table(index="p", columns="yy", values=["s", "n"]).dropna()
    ds, dn = (d["s"][1] - d["s"][0]).values, (d["n"][1] - d["n"][0]).values
    r["rho_pair"] = spearmanr(ds, dn).statistic
    r["pair_acc"] = np.mean(ds > 0)
    r["n"] = m.sum()
    return r


def label_stats(A, B):
    a, b = IX[A], IX[B]
    m = np.isin(y, [a, b])
    n, yy, pr = nw[m], (y[m] == a).astype(int), prompt[m]
    d = pd.DataFrame(dict(p=pr, yy=yy, n=n)).pivot_table(index="p", columns="yy", values="n").dropna()
    dn = (d[1] - d[0]).values
    return dict(auc_len=roc_auc_score(yy, n), rho_lab=spearmanr(yy, n).statistic,
                longer=np.mean(dn > 0) + 0.5 * np.mean(dn == 0), dz=dn.mean() / dn.std(ddof=1), pairs=len(dn),
                mA=n[yy == 1].mean(), mB=n[yy == 0].mean())


HDR = (f"    {'':12s} {'ρ':>6s} {'라벨 안 ρ':>9s} {'기대 ρ':>7s} {'짝 차이 ρ':>9s} | {'쌍 AUC':>6s} {'구간 안':>7s} "
       f"{'잔차':>6s} {'AUC−구간':>8s} | {'짝 정확도':>8s}")


def fmt(name, r):
    return (f"    {name:12s} {r['rho']:+6.2f} {r['rho_in']:+9.2f} {r['rho_exp']:+7.2f} {r['rho_pair']:+9.2f} | "
            f"{r['auc']:6.3f} {r['auc_bin']:7.3f} {r['auc_res']:6.3f} {r['auc'] - r['auc_bin']:+8.3f} | {r['pair_acc']:8.3f}")


print("""
정의 (쌍마다 A, B 두 라벨의 train 지문 약 300개, 점수 s = log p(A) − log p(B), 단어 수는 hard_pairs.py와 같음)
  ρ          Spearman ρ(s, 단어 수). +면 길수록 A 쪽
  라벨 안 ρ  A 지문끼리, B 지문끼리 잰 ρ(s, 단어 수)의 가중 평균. 라벨이 같은데도 길이를 따라 점수가 움직이는 정도
  기대 ρ     점수가 라벨을 통해서만 길이와 엮였다면 나올 ρ = corr(rank s, 라벨) × corr(라벨, rank 단어 수)
  짝 차이 ρ  같은 프롬프트 짝(train 150짝)에서 ρ(Δs, Δ단어 수). Δ = A 지문 값 − B 지문 값
  쌍 AUC     s로 A·B를 가른 AUC
  구간 안    쌍 안의 단어 수 사분위 4구간마다 잰 쌍 AUC의 지문 수 가중 평균
  잔차       s를 단어 수에 1차 회귀(OLS)한 잔차로 잰 AUC
  AUC−구간   쌍 AUC − 구간 안 AUC. 길이 차이로 얻는 몫
  짝 정확도  같은 프롬프트 짝에서 A 지문의 s가 B 지문의 s보다 큰 비율""")

# ---------------------------------------------------------------- 1·2. v10 분기별 길이 의존과 train의 진짜 신호
print(f"\n== 1. v10 분기별 길이 의존 (train OOF) + 2. train의 진짜 길이 신호 {el()}")
rows = []
for A, B in PAIRS:
    ls = label_stats(A, B)
    print(f"\n  {A} · {B}")
    print(f"    train 진짜 신호: 단어 수만 AUC {ls['auc_len']:.3f} | ρ(라벨, 단어 수) {ls['rho_lab']:+.2f} | 같은 프롬프트 짝 "
          f"{ls['pairs']}개 중 A가 더 긴 비율 {ls['longer']:.3f} (동률 0.5), 짝 dz {ls['dz']:+.2f} | 평균 단어 수 A {ls['mA']:.1f} / B {ls['mB']:.1f}")
    print(HDR)
    for k, S in SCORES.items():
        r = pair_stats(S, A, B)
        print(fmt(k, r))
        rows.append(dict(A=A, B=B, branch=k, **r, **ls))
pd.DataFrame(rows).to_csv(OUT / "length_diag_branches.csv", index=False)

print("\n  요약: 쌍마다 |라벨 안 ρ|가 가장 큰 분기(ng / lora / deb 중)")
df = pd.DataFrame(rows)
for (A, B), d in df[df.branch.isin(["ng", "lora", "deb"])].groupby(["A", "B"], sort=False):
    d = d.assign(a=d.rho_in.abs()).sort_values("a", ascending=False)
    print(f"    {A + ' · ' + B:42s} " + " > ".join(f"{r.branch} {r.rho_in:+.2f}" for r in d.itertuples()))

# ---------------------------------------------------------------- 3. 예전 OOF: 학습 데이터에 따른 변화
print(f"\n== 3. 분기마다 학습 데이터를 바꾼 예전 OOF (모두 커널 fold, 쌍 점수는 로짓 차. 온도는 ρ·AUC에 영향 없음) {el()}")
HIST = {
    "n-gram": [
        ("v1: train만, 문체 없음", "analysis_v4/oof_v1.npz", "oof_ng"),
        ("v5 α0: 풀 45k, 문체 없음", "out/v5/ngram_oof_alpha0.npz", "oof_ng"),
        ("v5 α0.2: 풀 45k + 문체", "out/v5/ngram_oof_alpha0.2.npz", "oof_ng"),
        ("v5 α0.2 길이 피처 뺌", "out/v5/ngram_oof_alpha0.2_nolen.npz", "oof_ng"),
        ("n5000: 풀 88k + 문체", "out/pool/ngram_oof_n5000.npz", "oof_ng"),
        ("n5000_tw: train 가중 2배", "out/pool/ngram_oof_n5000_tw.npz", "oof_ng"),
        ("v8~v10 커널 (n5000_bal)", "analysis_v10/oof_v10.npz", "ng_logits"),
        ("n7500_bal: 풀 128k", "out/pool/ngram_oof_n7500_bal.npz", "oof_ng"),
    ],
    "LoRA": [
        ("v4~v8: Stage 1 풀 45k", "analysis_v8/oof_v8.npz", "lora_logits"),
        ("v9~v10: Stage 1 풀 231k", "analysis_v10/oof_v10.npz", "lora_logits"),
    ],
    "DeBERTa": [
        ("v7~v9: Stage 1 풀 45k", "analysis_v8/oof_v8.npz", "deb_logits"),
        ("v10: Stage 1 풀 231k", "analysis_v10/oof_v10.npz", "deb_logits"),
    ],
}
hist_rows = []
for br, items in HIST.items():
    print(f"\n  [{br}]  칸: OOF BA(단독 argmax) | 쌍마다 ρ / 라벨 안 ρ / 쌍 AUC / 구간 안 AUC")
    print(f"    {'':28s} {'BA':>6s} | " + " | ".join(f"{A[:11]}·{B[:13]:13s}" for A, B in FOCUS))
    for name, path, key in items:
        p = ROOT / path
        if not p.exists():
            print(f"    {name:28s} (파일 없음: {path})")
            continue
        Z = np.load(p, allow_pickle=True)
        S = Z[key].astype(float)
        assert S.shape == (len(y), 18)
        cells = []
        for A, B in FOCUS:
            r = pair_stats(S, A, B)
            cells.append(f"{r['rho']:+.2f} {r['rho_in']:+.2f} {r['auc']:.3f} {r['auc_bin']:.3f}")
            hist_rows.append(dict(branch=br, run=name, A=A, B=B, ba=bas(y, S.argmax(1)), **r))
        print(f"    {name:28s} {bas(y, S.argmax(1)):6.4f} | " + " | ".join(f"{c:24s}" for c in cells))
pd.DataFrame(hist_rows).to_csv(OUT / "length_diag_history.csv", index=False)

# ---------------------------------------------------------------- 4. 풀의 라벨·길이 상관
train_texts = set(train.text)


def load_pool(path):
    md5 = hashlib.md5(Path(path).read_bytes()).hexdigest()
    pool = pd.read_parquet(path, columns=["text", "model", "prompt_canon", "flag_kb_proxy_after_ruling", "source_dataset"])
    n0 = len(pool)
    pool = pool[(~pool.flag_kb_proxy_after_ruling.astype(str).eq("True")) & (pool.prompt_canon != "")]
    pool = pool.drop_duplicates("text")
    n1 = len(pool)
    pool = pool[~pool.text.isin(train_texts)].reset_index(drop=True)
    pool["nw"] = pool.text.map(lambda t: len(WR.findall(t))).astype(float)
    print(f"\n  풀 {path}: md5 {md5}, 원래 {n0:,}행 -> 필터 뒤 {n1:,}행 -> train 지문과 같은 지문 {n1 - len(pool)}개 빼고 {len(pool):,}행")
    return pool


def pool_length(pool, A, B, detail):
    P = pool[pool.model.isin([A, B])]
    yy = (P.model == A).values
    r = dict(nA=int(yy.sum()), nB=int((~yy).sum()), mA=P.nw[yy].mean(), mB=P.nw[~yy].mean())
    r["a"] = roc_auc_score(yy, P.nw)  # (a) 풀 전체
    within = [(s, roc_auc_score(d.model == A, d.nw), len(d), (d.model == A).mean(), d.nw[d.model == A].mean(),
               d.nw[d.model == B].mean()) for s, d in P.groupby("source_dataset") if d.model.nunique() == 2 and len(d) >= 200]
    r["b"] = np.average([w[1] for w in within], weights=[w[2] for w in within]) if within else np.nan
    r["b_src"], r["b_cov"] = len(within), sum(w[2] for w in within) / len(P)
    # 출처 평균 길이만: 지문마다 그 출처(A·B 지문)의 평균 단어 수를 점수로
    r["src_len"] = roc_auc_score(yy, P.groupby("source_dataset").nw.transform("mean"))
    # 출처만(5.4절과 같은 방식: 클래스 균형 표본에서 출처마다 A 비율)
    k = P.model.value_counts().min()
    Pb = P.groupby("model", group_keys=False).sample(k, random_state=0)
    frac = Pb.groupby("source_dataset").model.apply(lambda s: (s == A).mean())
    r["src_only"] = roc_auc_score(Pb.model == A, Pb.source_dataset.map(frac))
    # (c) 같은 prompt_canon 짝: 모델마다 prompt_canon 첫 지문(hard_pairs.py의 pivot_table aggfunc first와 같음)
    da = P[P.model == A].drop_duplicates("prompt_canon").set_index("prompt_canon").nw
    db = P[P.model == B].drop_duplicates("prompt_canon").set_index("prompt_canon").nw
    kk = da.index.intersection(db.index)
    dn = da.loc[kk].values - db.loc[kk].values
    r["c"] = np.mean(dn > 0) + 0.5 * np.mean(dn == 0)
    r["c_pairs"], r["c_dz"] = len(dn), dn.mean() / dn.std(ddof=1)
    if detail:
        for s, a_, n_, f_, ma, mb in sorted(within, key=lambda w: -w[2]):
            print(f"        출처 {s}: 지문 {n_}, A 비율 {f_:.2f}, 단어 수 A {ma:.0f} / B {mb:.0f}, 단어 수만 AUC {a_:.3f}")
        # 지문이 많은 출처의 구성: 한쪽 모델만 있는 출처가 길이 차이를 얼마나 만드는지
        g = P.groupby("source_dataset").agg(n=("nw", "size"), fA=("model", lambda s: (s == A).mean()), len_=("nw", "mean"))
        g = g.sort_values("n", ascending=False).head(8)
        print("        지문 수 상위 출처(두 모델 합): " + "; ".join(f"{s} {r_.n} (A {r_.fA:.2f}, {r_.len_:.0f}단어)" for s, r_ in g.iterrows()))
    return r


print(f"\n== 4. 풀의 라벨·길이 상관: 단어 수만으로 낸 AUC (+ = A가 더 김) {el()}")
print("  (a) 풀 전체 | (b) 같은 출처 안: 지문 200개 이상이고 두 모델이 다 있는 출처마다 잰 AUC의 지문 수 가중 평균 |")
print("  (c) 같은 prompt_canon 짝 안: A 지문이 더 긴 짝의 비율(동률 0.5) = 짝 안 AUC | 출처 평균 길이만: 지문 점수 = 그 출처의 평균 단어 수 |")
print("  출처만: 5.4절과 같은 방식(클래스 균형 표본에서 출처마다 A 비율) | train: 단어 수만 AUC와 짝에서 A가 더 긴 비율")
pool_rows = []
POOLS = sys.argv[1:]
pool_main = None
for pi, path in enumerate(POOLS):
    pool = load_pool(path)
    if pi == 0:
        pool_main = pool
    print(f"    {'A · B':42s} {'(a) 전체':>8s} {'(b) 출처 안':>11s} {'(c) 짝 안':>9s} {'짝 dz':>6s} {'짝 수':>6s} | "
          f"{'출처 평균 길이':>13s} {'출처만':>6s} {'출처 수(b)':>10s} {'(b) 몫':>6s} | {'train 길이만':>11s} {'train 짝':>8s} | 평균 단어 수 풀 A / B")
    for A, B in PAIRS:
        r = pool_length(pool, A, B, detail=False)
        ls = label_stats(A, B)
        print(f"    {A + ' · ' + B:42s} {r['a']:8.3f} {r['b']:11.3f} {r['c']:9.3f} {r['c_dz']:+6.2f} {r['c_pairs']:6,d} | "
              f"{r['src_len']:13.3f} {r['src_only']:6.3f} {r['b_src']:10d} {r['b_cov']:6.2f} | {ls['auc_len']:11.3f} {ls['longer']:8.3f} | "
              f"{r['mA']:.1f} / {r['mB']:.1f}", flush=True)
        pool_rows.append(dict(pool=path, A=A, B=B, **r, train_auc_len=ls["auc_len"], train_longer=ls["longer"]))
    if pi == 0:
        print("\n    네 쌍의 출처별 내역 (첫 번째 풀)")
        for A, B in FOCUS:
            print(f"      {A} · {B}")
            pool_length(pool, A, B, detail=True)
pd.DataFrame(pool_rows).to_csv(OUT / "length_diag_pool.csv", index=False)


# ---------------------------------------------------------------- 5. 풀만으로 학습한 TF-IDF의 길이 의존
class Tfidf:
    """v10_followup.py와 같은 단어 1·2-gram + 문자 2~5-gram TF-IDF"""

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


print(f"\n== 5. 풀만으로 학습한 쌍별 TF-IDF + LR (C = 4, v10_followup.py 7번과 같은 표본)의 train 길이 의존 {el()}")
print("  무작위: 모든 출처에서 클래스당 k개 | 출처 균형: 두 모델이 다 있는 출처만, 출처마다 두 모델 수를 같게(합이 클래스당 k개)")
print("  칸: 학습 표본의 단어 수만 AUC | train에서 ρ / 라벨 안 ρ / 쌍 AUC / 구간 안 AUC")
for A, B in FOCUS:
    Pp = pool_main[pool_main.model.isin([A, B])]
    shared = Pp.groupby("source_dataset").model.nunique().pipe(lambda s: s[s == 2].index)
    Sb = Pp[Pp.source_dataset.isin(shared)]
    Sb = pd.concat([balanced(d) for _, d in Sb.groupby("source_dataset")])
    k = len(Sb) // 2
    R = Pp.groupby("model", group_keys=False).sample(k, random_state=0)
    for nm, D in (("무작위", R), ("출처 균형", Sb)):
        tf = Tfidf()
        clf = LogisticRegression(C=4.0, max_iter=3000).fit(tf.fit(D.text), D.model == A)
        S = np.zeros((len(y), 18))
        m = np.isin(y, [IX[A], IX[B]])
        S[m, IX[A]] = clf.decision_function(tf(train.text[m].tolist()))
        r = pair_stats(S, A, B)
        print(f"    {A + ' · ' + B:42s} {nm:6s} 클래스당 {k:6,d} | 표본 길이만 AUC {roc_auc_score(D.model == A, D.nw):.3f} | "
              f"train ρ {r['rho']:+.2f} 라벨 안 ρ {r['rho_in']:+.2f} 쌍 AUC {r['auc']:.3f} 구간 안 {r['auc_bin']:.3f} {el()}", flush=True)

# ---------------------------------------------------------------- 6. 길이 몫을 다시 매기면 쌍 AUC가 오르는가
print(f"\n== 6. 쌍 점수의 길이 몫을 지우거나 다시 매긴 쌍 AUC (train OOF, 커널 fold 밖에서 학습) {el()}")
print("  원래: s 그대로 | 라벨 안 기울기 제거: s − β·단어 수, β는 fold 밖 지문에서 라벨마다 따로 잰 s~단어 수 기울기의 평균")
print("  s + 단어 수 LR: fold 밖에서 로지스틱 회귀 라벨 ~ [s, 단어 수]를 학습해 낸 점수 (길이의 몫을 데이터가 정하게 함)")
print(f"    {'A · B':42s} {'분기':8s} {'원래':>6s} {'기울기 제거':>10s} {'s + 단어 수 LR':>13s}")
for A, B in FOCUS:
    a, b = IX[A], IX[B]
    m = np.where(np.isin(y, [a, b]))[0]
    yy, n, fm = (y[m] == a).astype(int), nw[m], fold[m]
    for k in ("ng", "lora", "deb", "블렌드", "게이트 뒤"):
        s = SCORES[k][m, a] - SCORES[k][m, b]
        s_rm, s_lr = np.zeros(len(m)), np.zeros(len(m))
        for f in range(5):
            tr, te = fm != f, fm == f
            beta = np.mean([np.polyfit(n[tr & (yy == c)], s[tr & (yy == c)], 1)[0] for c in (0, 1)])
            s_rm[te] = s[te] - beta * n[te]
            X = np.c_[s, n / 100.0]
            s_lr[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], yy[tr]).decision_function(X[te])
        print(f"    {A + ' · ' + B:42s} {k:8s} {roc_auc_score(yy, s):6.3f} {roc_auc_score(yy, s_rm):10.3f} "
              f"{roc_auc_score(yy, s_lr):13.3f}")

# ---------------------------------------------------------------- 7. Stage 1만 학습한 DeBERTa (train을 보기 전)
print(f"\n== 7. DeBERTa v10 Stage 1만(풀 230,950행만 학습, train을 보지 않음) vs Stage 2 뒤 OOF {el()}")
S1P = Path(__file__).resolve().parent / "out" / "deb_stage1_train_logits.npz"
if not S1P.exists():
    print(f"  (파일 없음: {S1P}. deb_stage1_train_logits.py를 먼저 돌리면 이 절이 채워집니다)")
else:
    Z1 = np.load(S1P, allow_pickle=True)
    pos = pd.Series(np.arange(len(Z1["ids"])), index=Z1["ids"]).loc[z["ids"]].values
    S1 = Z1["logits"][pos].astype(float)
    print(f"  단독 argmax BA: Stage 1만 {bas(y, S1.argmax(1)):.4f} | Stage 2 뒤 OOF {bas(y, L['deb'].argmax(1)):.4f}")
    print(HDR)
    for A, B in PAIRS:
        print(f"  {A} · {B}")
        print(fmt("Stage 1만", pair_stats(S1, A, B)))
        print(fmt("Stage 2 뒤", pair_stats(L["deb"], A, B)))

# ---------------------------------------------------------------- 8. 18라벨에서 길이 보정: 게이트 뒤 로짓 + 라벨별 β·log 단어 수
print(f"\n== 8. 게이트 뒤 로그 확률에 라벨별 길이 항을 더하면 BA가 오르는가 (커널 fold 밖에서 학습) {el()}")
print("  점수 = 게이트 뒤 log p + β_k · z (+ c_k), z = 표준화한 log 단어 수. β, c는 fold 밖 지문에서 다항 로그우도 최대화(L2 λ)")
from scipy.optimize import minimize

zlen = np.log(nw)
zlen = (zlen - zlen.mean()) / zlen.std()


def fit_len(base, zz, yy, with_c, lam):
    K = base.shape[1]

    def f(p):
        beta, c = p[:K], (p[K:] if with_c else 0)
        s = base + beta[None] * zz[:, None] + c
        lp = s - logsumexp(s, axis=1, keepdims=True)
        nll = -lp[np.arange(len(yy)), yy].mean() + lam * (p ** 2).sum()
        g = np.exp(lp)
        g[np.arange(len(yy)), yy] -= 1
        g /= len(yy)
        gb = (g * zz[:, None]).sum(0) + 2 * lam * p[:K]
        return nll, (np.r_[gb, g.sum(0) + 2 * lam * p[K:]] if with_c else gb)

    p0 = np.zeros(2 * K if with_c else K)
    return minimize(f, p0, jac=True, method="L-BFGS-B").x


def apply_len(base, zz, p):
    K = base.shape[1]
    return base + p[:K][None] * zz[:, None] + (p[K:] if len(p) > K else 0)


base0 = out - logsumexp(out, axis=1, keepdims=True)
print(f"    {'변형':28s} {'OOF BA':>7s}  (기준 게이트 뒤 {bas(y, out.argmax(1)):.4f})")
for with_c in (False, True):
    for lam in (0.0, 0.001, 0.01):
        pred = np.zeros_like(base0)
        for a_, b_ in folds:
            p = fit_len(base0[a_], zlen[a_], y[a_], with_c, lam)
            pred[b_] = apply_len(base0[b_], zlen[b_], p)
        print(f"    {('β + c' if with_c else 'β만') + f', λ {lam}':28s} {bas(y, pred.argmax(1)):7.4f}", flush=True)
p_all = fit_len(base0, zlen, y, False, 0.001)
print("  전체 지문으로 맞춘 β(λ 0.001, β만). 음수 = 게이트 뒤 점수가 그 라벨 쪽으로 길이를 이미 너무 많이 씀(긴 지문에서 깎음)")
print("    " + " | ".join(f"{l} {b:+.2f}" for l, b in zip(LABELS, p_all)))

print(f"\n끝 {el()}")
