# 실험 14-H20 외부 행 E 만들기 (design.md 3장, S2가 실험 전에 만들어 고정).
# E = 7라벨 × 150행 = 1,050행 (fold 0 Stage 2 학습 행 2,159의 0.486배):
#   어려운 3라벨(claude-fable-5, glm-5.3, glm-5.3-flash): S5 3자 짝 75개(같은 프롬프트 3행) + 짝 없는 ystsuji 정제 행 75행
#     (fable = ystsuji Claude Code F2, glm 두 개 = ystsuji maniceet F2)
#   Claude 형제 4라벨(opus-4-6, opus-4-8, opus-5, sonnet-5): ystsuji Claude Code F2 150행씩 (생성 경로 지름길 상쇄용)
# 누수 점검: 정규화 텍스트(analysis_corpus/common.py norm)가 train과 같은 행 제외, train 프롬프트 중심 TF-IDF 유사도 ≥ 0.1840 또는
#   train 지문 최대 코사인 ≥ 0.30 제외(S5 F2 문턱, 벡터라이저는 S5 audit_v14_ystsuji.py 설정을 train + 후보 행으로 다시 맞춤).
# 사용: python analysis_v14/H20_lora_s2_aug/build_ext.py   (저장소 루트, CPU 1분 안)
import hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v14/H20/data"
OUT.mkdir(parents=True, exist_ok=True)
HARD = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]
SIB = ["claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"]
N_PER, N_TRI = 150, 75
SEED = 20020


def norm(s):  # analysis_corpus/common.py norm 과 같은 식 (그 모듈은 노트북을 읽어 무거워 식만 옮김)
    return re.sub(r"\W+", " ", s.lower()).strip()


train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
fold = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"]
tri = pd.read_parquet(ROOT / "data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet")
cc = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet")
mn = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet")
for name, d in [("triples", tri), ("cc", cc), ("maniceet", mn)]:
    print(f"입력 {name}: {len(d):,}행, 라벨 {d.model.value_counts().to_dict()}")
tri = tri.assign(origin="triple", src_id="", src_dataset=tri.source_dataset)
cc = cc.assign(origin="cc", src_id=cc["id"].astype(str), src_dataset=cc["source"])
mn = mn.assign(origin="maniceet", src_id=mn["id"].astype(str), src_dataset=mn["source"])
cols = ["text", "model", "origin", "src_dataset", "src_id", "prompt_canon"]
cand = pd.concat([tri[cols], cc[cols], mn[cols]], ignore_index=True)
cand["norm"] = cand.text.map(norm)

# 누수 점검 값 (모든 후보 행)
vec = TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"[a-z]{3,}", sublinear_tf=True, min_df=2, dtype=np.float32)
vec.fit(pd.concat([train.text, cand.text]))
Xt = vec.transform(train.text)
pids = np.array(sorted(train.prompt_id.unique()))
pidx = np.searchsorted(pids, train.prompt_id.values)
C = np.zeros((len(pids), Xt.shape[1]), dtype=np.float32)
for i in range(len(pids)):
    C[i] = np.asarray(Xt[pidx == i].sum(0)).ravel()
C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
pid_fold = np.array([np.bincount(fold[pidx == i]).argmax() for i in range(len(pids))])
assert all(len(set(fold[pidx == i])) == 1 for i in range(len(pids))), "한 train 프롬프트가 두 fold에 걸침"
Xe = vec.transform(cand.text)
S = np.asarray(Xe @ C.T)
cand["sim_train_prompt_h20"] = S.max(1)
cand["near_prompt_fold"] = pid_fold[S.argmax(1)]
cand["max_cos_train_h20"] = np.asarray((Xe @ Xt.T).max(1).todense()).ravel()
tr_norm = set(train.text.map(norm))
cand["dup_train"] = cand.norm.isin(tr_norm)
cand["ok"] = (~cand.dup_train) & (cand.sim_train_prompt_h20 < 0.1840) & (cand.max_cos_train_h20 < 0.30) & (cand.norm.str.len() > 0)
for o, g in cand.groupby("origin"):
    print(f"점검 {o}: train 중복 {int(g.dup_train.sum())}, 프롬프트 유사 ≥ 0.1840 {int((g.sim_train_prompt_h20 >= 0.1840).sum())}, "
          f"지문 코사인 ≥ 0.30 {int((g.max_cos_train_h20 >= 0.30).sum())}, 통과 {int(g.ok.sum()):,}/{len(g):,}")

rng = np.random.default_rng(SEED)
parts = []
# 3자 짝 75개: 세 행 모두 통과한 프롬프트만
t = cand[cand.origin == "triple"]
good = t.groupby("prompt_canon").ok.all()
good = good[good & (t.groupby("prompt_canon").size() == 3)].index.values
good = np.sort(good)
pick_p = np.sort(rng.choice(good, N_TRI, replace=False))
pt = t[t.prompt_canon.isin(pick_p)].copy()
pt["unit"] = pt.prompt_canon.map({p: i for i, p in enumerate(pick_p)})
assert len(pt) == 3 * N_TRI and (pt.model.value_counts() == N_TRI).all()
parts.append(pt)
print(f"3자 짝: 통과 프롬프트 {len(good):,}개 중 {N_TRI}개")
used_norm = set(t.norm)  # 3자 짝 파일 전체 텍스트와 겹치는 짝 없는 행은 뺌
used_prompts = set(pick_p)
# 짝 없는 행
for lab, origin, n in [("claude-fable-5", "cc", N_PER - N_TRI), ("glm-5.3", "maniceet", N_PER - N_TRI),
                       ("glm-5.3-flash", "maniceet", N_PER - N_TRI)] + [(s, "cc", N_PER) for s in SIB]:
    g = cand[(cand.origin == origin) & (cand.model == lab) & cand.ok & ~cand.norm.isin(used_norm) & ~cand.prompt_canon.isin(used_prompts)]
    g = g.drop_duplicates("norm")
    idx = np.sort(rng.choice(len(g), n, replace=False))
    s = g.iloc[idx].copy()
    s["unit"] = -1
    parts.append(s)
    print(f"짝 없는 {lab} ({origin}): 후보 {len(g):,}행 중 {n}행")
E = pd.concat(parts, ignore_index=True)
assert E.norm.is_unique, "E 안 정규화 중복"
assert not E.norm.isin(tr_norm).any()
lab_order = HARD + SIB
E["model"] = pd.Categorical(E.model, lab_order)
E = E.sort_values(["model", "origin", "unit", "src_id", "norm"], kind="stable").reset_index(drop=True)
E["model"] = E.model.astype(str)

# v9 Stage 1 풀(11/18 판 전체, 노트북 필터 전)과 겹침: 보고만 (이미 Stage 1에서 본 행일 수 있음)
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model"])
pool_norm = set(pool.text.map(norm))
E["in_pool1118"] = E.norm.isin(pool_norm)
E = E.drop(columns=["norm"])
E.to_parquet(OUT / "ext_rows.parquet", index=False)
md5 = hashlib.md5((OUT / "ext_rows.parquet").read_bytes()).hexdigest()

print("\n== E 요약 ==")
print(pd.crosstab(E.model, E.origin).loc[lab_order].to_string())
print("\n11/18 풀 겹침(이미 Stage 1에서 봤을 수 있는 행):", E.groupby("model").in_pool1118.sum().loc[lab_order].to_dict())
print("출처 데이터셋:", E.src_dataset.value_counts().to_dict())
print(f"누수 값 최댓값: 프롬프트 유사 {E.sim_train_prompt_h20.max():.6f} (< 0.1840), 지문 코사인 {E.max_cos_train_h20.max():.4f} (< 0.30), train 중복 0")
print("가장 가까운 train 프롬프트의 fold별 E 행 수·최대 유사:",
      {int(k): (int(len(g)), round(float(g.sim_train_prompt_h20.max()), 6)) for k, g in E.groupby("near_prompt_fold")})
w = E.text.str.split().str.len()
print("단어 수 평균 (라벨별):", w.groupby(E.model).mean().round(1).loc[lab_order].to_dict(),
      "| train 같은 라벨:", train[train.model.isin(lab_order)].text.str.split().str.len().groupby(train.model).mean().round(1).to_dict())
print(f"\next_rows.parquet {len(E):,}행 md5 {md5}")
json.dump(dict(rows=len(E), md5=md5, seed=SEED, per_label=E.model.value_counts().to_dict()), open(OUT / "ext_rows_manifest.json", "w"),
          ensure_ascii=False, indent=1)
