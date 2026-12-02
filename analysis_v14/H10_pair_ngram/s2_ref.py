# S2 기준 숫자 (design.md 2장): 대조 수준(v11 안 n-gram·LoRA v9, 밖 v4 4B의 쌍 로짓 차를 β 0.5로 재분배)과
# 전문가 학습 데이터 후보 행 수(11/30 판 풀 S5 정제 + matched_v14 짝 파일). OOF와 풀 일부 열만 읽습니다(가벼움).
# h1lib·s2_p0_ref(H9)는 import만 합니다. 지문 원문은 출력하지 않습니다.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(ROOT / "analysis_corpus"))
from h1lib import LABELS, Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas  # noqa: E402
from common import norm  # noqa: E402

D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
G = b.gate(b.blend(W_BASE))
SK = sinkhorn_balance(G)
print("V11 게이트 뒤 BA", round(bas(y, G.argmax(1)), 4), "SK BA", round(bas(y, SK.argmax(1)), 4))
L = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash")]
TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
from scipy.special import expit  # noqa: E402


def top2(S):
    return np.sort(np.argsort(-S, 1)[:, :2], 1)


def pair_T(z, m, ya):
    nll = [-np.mean(np.where(ya[m], np.log(expit(z[m] / t) + 1e-12), np.log(expit(-z[m] / t) + 1e-12))) for t in TGRID]
    return TGRID[int(np.argmin(nll))]


def redistribute(G, zmap, beta):
    out = G.copy(); t2 = top2(G)
    for (a, bb), (z, T) in zmap.items():
        A = (t2 == np.sort([a, bb])).all(1)
        M = np.logaddexp(G[A, a], G[A, bb])
        d = (1 - beta) * (G[A, a] - G[A, bb]) + beta * z[A] / T
        out[A, a] = M + np.log(expit(d)); out[A, bb] = M + np.log(expit(-d))
    return out


t2G = top2(G)
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
print("\n== 대조: 분기의 쌍 로짓 차를 β로 섞기 (게이트 뒤, Sinkhorn 앞, design 3.2와 같은 식)")
for name, Z in (("NGP n-gram v8(블렌드 안)", D["ng"]), ("V9P LoRA v9(블렌드 안)", D["lora"]), ("D4P v4 4B(블렌드 밖)", v4["lora_oof"])):
    zmap = {}
    for a_, b_ in PAIRS:
        a, bb = L[a_], L[b_]
        inpair = np.isin(y, [a, bb]); ya = y == a
        z = Z[:, a] - Z[:, bb]
        T = pair_T(z, inpair, ya); zmap[(a, bb)] = (z, T)
        S = (t2G == np.sort([a, bb])).all(1) & inpair
        dm = 0.5 * (G[:, a] - G[:, bb]) + 0.5 * z / T
        print(f"  {name} {a_}·{b_}: T {T} | 섞은 쌍 안 정확도(S {S.sum()}행) {float(((dm[S] > 0) == ya[S]).mean()):.4f} "
              f"| 섞은 쌍 AUC(정답 쌍 안 {inpair.sum()}행) {roc_auc_score(ya[inpair], dm[inpair]):.4f}")
    for sub, keys in (("gemini 쌍만", [(L[PAIRS[0][0]], L[PAIRS[0][1]])]), ("4쌍", list(zmap))):
        for beta in (0.25, 0.5, 0.75, 1.0):
            G2_ = redistribute(G, {k: zmap[k] for k in keys}, beta)
            print(f"  {name} {sub} β {beta}: 게이트 뒤 BA {bas(y, G2_.argmax(1)):.4f} | SK BA {bas(y, sinkhorn_balance(G2_).argmax(1)):.4f}")
    assert np.abs(redistribute(G, zmap, 0.0) - G).max() < 1e-9

# ---- 전문가 학습 데이터 후보 (design 3.3) ----
print("\n== 전문가 학습 데이터 후보 행 수 (11/30 판 풀, S5 정제 규칙 + glm-5.3 low 제외, train 정규화 중복 제외)")
LOW_FID = {"gemini-3.7-flash": {"prvsiyan/prvsiyans-extended-name-that-llm-dataset"},
           "gemini-3.8-flash": {"adurey/ntl-proxy-gen-20261031", "bingli283/ntl-gen-pilot-v1", "kilupy/ntl-18-model-corpus"},
           "glm-5.3": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
           "glm-5.3-flash": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
           "claude-fable-5": {"bingli283/ntl-gen-pilot-v1"}}
P30 = ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet"
cols = ["text", "model", "prompt_canon", "source_dataset", "gen_reasoning", "max_sim_train_prompt", "max_cos_train",
        "flag_near_train_prompt", "flag_train_prompt_regen"]
p = pq.read_table(P30, columns=cols, filters=[("model", "in", list(LOW_FID))]).to_pandas()
p["text"] = p["text"].fillna("").astype(str)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv"); tr_norm = set(train.text.astype(str).map(norm))
p["norm"] = p.text.map(norm)
n0 = p.model.value_counts()
p = p[~p.norm.isin(tr_norm)]
n1 = p.model.value_counts()
bad = np.zeros(len(p), bool)
for m, s in LOW_FID.items():
    bad |= ((p.model == m) & p.source_dataset.isin(s)).values
leak_ok = ((p.max_sim_train_prompt.fillna(0.0) < 0.1840) & (p.max_cos_train.fillna(0.0) < 0.30)
           & ~p.flag_near_train_prompt.fillna(False).astype(bool) & ~p.flag_train_prompt_regen.fillna(False).astype(bool)).values
low = ((p.model == "glm-5.3") & (p.gen_reasoning == "low")).values
pc = p[~bad & leak_ok & ~low]
print(f"  {'라벨':18s} {'풀':>7s} {'train중복 뒤':>10s} {'저충실도':>7s} {'누수':>6s} {'glm low':>7s} {'정제 뒤':>7s} {'colajia':>7s}")
for m in LOW_FID:
    mm = (p.model == m).values
    print(f"  {m:18s} {n0.get(m, 0):7,d} {n1.get(m, 0):10,d} {int((bad & mm).sum()):7,d} {int((~leak_ok & mm).sum()):6,d} "
          f"{int((low & mm).sum()):7,d} {int((pc.model == m).sum()):7,d} {int(pc[pc.model == m].source_dataset.str.contains('colajia', case=False).sum()):7,d}")
FILES = {("gemini-3.7-flash", "gemini-3.8-flash"): "pair_gemini37_38_matched_clean.parquet",
         ("glm-5.3", "glm-5.3-flash"): "pair_glm53_flash_matched_clean.parquet",
         ("claude-fable-5", "glm-5.3"): "pair_fable_glm53_matched_clean.parquet",
         ("claude-fable-5", "glm-5.3-flash"): "pair_fable_glm53flash_matched_clean.parquet"}
print("\n  쌍별: 정제 풀 두 라벨 행 / 짝 파일 행(glm-5.3 low 제외 뒤) / 짝 파일 중 정제 풀에 없는 행(정규화 텍스트) / 합집합 / train 중복")
pn = set(pc.norm)
for (a_, b_), f in FILES.items():
    mf = pd.read_parquet(ROOT / "data/aug_pairs/matched_v14" / f)
    mf["text"] = mf["text"].fillna("").astype(str)
    if "gen_reasoning" in mf.columns:
        mf = mf[~((mf.model == "glm-5.3") & (mf.gen_reasoning == "low"))]
    mn = mf.text.map(norm)
    ext = ~mn.isin(pn)
    pool_ab = pc[pc.model.isin([a_, b_])]
    u = pd.concat([pool_ab[["norm", "model"]], pd.DataFrame({"norm": mn[ext].values, "model": mf.model[ext].values})])
    u = u.drop_duplicates("norm")
    print(f"  {a_}·{b_}: 풀 {len(pool_ab):,} ({a_} {int((pool_ab.model == a_).sum()):,} / {b_} {int((pool_ab.model == b_).sum()):,}) | "
          f"짝 {len(mf):,} | 짝 중 풀 밖 {int(ext.sum()):,} (출처 {mf.source_dataset[ext].value_counts().head(4).to_dict()}) | "
          f"합집합 {len(u):,} ({a_} {int((u.model == a_).sum()):,} / {b_} {int((u.model == b_).sum()):,}) | "
          f"짝 파일 train 중복 {int(mn.isin(tr_norm).sum())} | colajia {int(mf.source_dataset.str.contains('colajia', case=False).sum())} | "
          f"정제 풀 프롬프트 수 {a_} {pool_ab[pool_ab.model == a_].prompt_canon.nunique():,} / {b_} {pool_ab[pool_ab.model == b_].prompt_canon.nunique():,}")
