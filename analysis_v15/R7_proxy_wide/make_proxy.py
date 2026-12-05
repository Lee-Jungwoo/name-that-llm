"""재는 일 v15-R7 대리 test 넓히기 (design.md 2장). analysis_v14/H41_test_folds/make_proxy.py를 복사해 뒤쪽만 더했습니다.

앞쪽(후보 모으기, 걸러내기, H41 2,700행 뽑기)은 H41 원문 그대로입니다. H41 대리 파일은 읽기만 하고, 다시 뽑은 2,700행의 id가 그 파일과 같은지 봅니다.
더한 것
- 새 행: 후보에서 H41 2,700행과, 정규화 본문 sha1이 H22 교차 인코더 학습 짝 파일(data/aug_pairs/matched_v14/의 다섯 개)에 있는 행을 빼고,
  프롬프트 단위로 섞어(rng = default_rng(crc32(b"r7_proxy"))) 라벨당 최대 200행까지 뽑습니다. tier = 뽑힐 때 그 라벨이 150행 미만이면 1, 아니면 2.
- 출력 (out/v15/R7/proxy/)
  r7_proxy.parquet            새 행 (id, text, model, prompt_key, prompt_key_orig, source, tier)
  r7_candidates_ids.parquet   정제 뒤 후보 전체 (id, sha1, model, prompt_key, prompt_key_orig, origin, in_h41, in_r7_new, in_xenc_pairs). R8이 씁니다
  r7_h41_overlap.parquet      H41 2,700행 (id, in_xenc_pairs, prompt_key, prompt_key_orig)
- prompt_key는 프롬프트 id가 빈 키('dhruvtibarewal:')를 "row:" + id로 바꾼 값입니다(design.md 2-1). prompt_key_orig가 H41 규칙의 원래 키입니다.
사용: .venv/bin/python -I analysis_v15/R7_proxy_wide/make_proxy.py  (로그는 stdout)
"""
import hashlib
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
H41_FILE = ROOT / "out/v14/H41/proxy/h41_proxy.parquet"   # 읽기만
OUT = ROOT / "out/v15/R7/proxy"
PAIR_DIR = ROOT / "data/aug_pairs/matched_v14"
PAIR_FILES = ["pair_gemini37_38_matched_clean", "pair_glm53_flash_matched_clean", "pair_fable_glm53_matched_clean",
              "pair_fable_glm53flash_matched_clean", "triples_fable_glm53_flash_v14"]  # name_that_llm_v14_H22.ipynb가 읽는 짝 파일
R7_PER_LABEL, R7_TIER1 = 200, 150
R7_SEED = zlib.crc32(b"r7_proxy")
NEW_POOL = ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet"
FIX_POOL = ROOT / "data/open-pool/ntl_open_pool.parquet"
UNION = ROOT / "data/aug_pairs/ystsuji_pool_union/ntl_stage1_pool_union.parquet"
TRAIN = ROOT / "data/name-that-llm/train.csv"
PER_LABEL = 150
SEED = zlib.crc32(b"h41_proxy")
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]


def norm_sha1(s):
    return hashlib.sha1(" ".join(str(s).lower().split()).encode("utf-8")).hexdigest()


def first_nonnull(df, cols):
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    for c in cols:
        if c in df.columns:
            v = df[c].where(df[c].notna() & (df[c].astype(str) != ""), None)
            out = out.where(out.notna(), v)
    return out


print(f"난수 seed crc32(b'h41_proxy') = {SEED}, 라벨당 최대 {PER_LABEL}행")
train = pd.read_csv(TRAIN)
wc_tr = train.text.astype(str).str.split().str.len()
WMIN, WMAX = int(wc_tr.min()), int(wc_tr.max())
assert (WMIN, WMAX) == (36, 274), (WMIN, WMAX)
TRAIN_P = set(train.prompt_id.astype(str))
print(f"train {len(train)}행, 프롬프트 {len(TRAIN_P)}개, 단어 수 범위 {WMIN}~{WMAX}")

fix = pd.read_parquet(FIX_POOL, columns=["id", "text"])
FIX_IDS = set(fix.id.astype(str))
BAN_SHA = set(fix.text.map(norm_sha1)) | set(train.text.map(norm_sha1))
print(f"고정 풀 {len(fix):,}행 | 금지 sha1 (고정 풀 ∪ train) {len(BAN_SHA):,}개 | {time.time() - T0:.0f}초")
del fix

cols_new = ["id", "text", "model", "prompt_group", "prompt_canon", "source_dataset",
            "flag_train_prompt_regen", "flag_near_train_prompt"]
a = pd.read_parquet(NEW_POOL, columns=cols_new)
n_a = len(a)
a = a[~a.id.astype(str).isin(FIX_IDS)].copy()
print(f"갱신 풀 {n_a:,}행 → 고정 풀에 없는 id {len(a):,}행")
a["origin"] = "open_pool_20261130_new"
a["src"] = a.source_dataset.astype(str)

cols_u = ["id", "text", "model", "pool_origin", "source", "prompt_group", "prompt_canon", "v5_prompt_key"]
u = pd.read_parquet(UNION, columns=cols_u)
n_u = len(u)
u = u[u.pool_origin.isin(["nlm_pool_v5", "claude_code_gen"])].copy()
print(f"union {n_u:,}행 → pool_origin nlm_pool_v5·claude_code_gen {len(u):,}행 {u.pool_origin.value_counts().to_dict()}")
u["origin"] = u.pool_origin.astype(str)
u["src"] = u.source.astype(str)
u["flag_train_prompt_regen"] = False
u["flag_near_train_prompt"] = False

keep = ["id", "text", "model", "prompt_group", "prompt_canon", "origin", "src", "flag_train_prompt_regen", "flag_near_train_prompt"]
c = pd.concat([a[keep].assign(v5_prompt_key=None), u[keep + ["v5_prompt_key"]]], ignore_index=True)
del a, u
c["text"] = c.text.fillna("").astype(str)
c["id"] = c.id.astype(str)
print(f"후보 합계 {len(c):,}행 | 출처별 {c.origin.value_counts().to_dict()}")


def drop(mask, why):
    global c
    n = int(mask.sum())
    by = c[mask].origin.value_counts().to_dict()
    c = c[~mask].reset_index(drop=True)
    print(f"  제외 {why}: {n:,}행 {by} → 남음 {len(c):,}")


drop(~c.model.isin(LABELS), "18라벨 밖")
drop(c.src.str.startswith("openai_codex_stage1_gap_fill_"), "source openai_codex_stage1_gap_fill_*")
wc = c.text.str.split().str.len()
drop((wc < WMIN) | (wc > WMAX), f"단어 수 {WMIN}~{WMAX} 밖")
c["sha1"] = c.text.map(norm_sha1)
drop(c.sha1.isin(BAN_SHA), "정규화 본문 sha1이 고정 풀 또는 train에 있음")
tail = c.prompt_group.fillna("").astype(str).str.split(":").str[-1]
m_tp = tail.isin(TRAIN_P) | c.prompt_canon.astype(str).isin(TRAIN_P) | c.v5_prompt_key.astype(str).isin(TRAIN_P)
drop(m_tp.values, "prompt_group 끝·prompt_canon·v5_prompt_key가 train prompt_id와 같음")
drop((c.flag_train_prompt_regen.fillna(False).astype(bool) | c.flag_near_train_prompt.fillna(False).astype(bool)).values,
     "flag_train_prompt_regen 또는 flag_near_train_prompt 참")
drop(c.sha1.duplicated(keep="first").values, "후보 안 같은 sha1 (처음 것만 남김)")

c["prompt_key"] = first_nonnull(c, ["prompt_canon", "v5_prompt_key", "prompt_group"])
c["prompt_key"] = c.prompt_key.where(c.prompt_key.notna(), "row:" + c.id).astype(str)
print(f"정제 뒤 후보 {len(c):,}행, 프롬프트 {c.prompt_key.nunique():,}개")
print("정제 뒤 라벨별 후보:", c.model.value_counts().reindex(LABELS).fillna(0).astype(int).to_dict())

rng = np.random.default_rng(SEED)
keys = np.array(sorted(c.prompt_key.unique()))
order = rng.permutation(len(keys))
by_key = c.groupby("prompt_key").indices
cnt = dict.fromkeys(LABELS, 0)
pick = []
for j in order:
    if min(cnt.values()) >= PER_LABEL:
        break
    idx = by_key[keys[j]]
    idx = idx[rng.permutation(len(idx))]
    for i in idx:
        lab = c.model.iat[i]
        if cnt[lab] < PER_LABEL:
            cnt[lab] += 1
            pick.append(i)
px = c.iloc[sorted(pick)].reset_index(drop=True)
px["source"] = px.origin + "|" + px.src
px = px[["id", "text", "model", "prompt_key", "source"]]
assert px.id.is_unique


# ================================================================ R7: 여기부터 더한 부분
assert (len(c), c.prompt_key.nunique()) == (52077, 14405), (len(c), c.prompt_key.nunique())  # H41 로그의 정제 뒤 후보와 같음
h41 = pd.read_parquet(H41_FILE)
assert list(px.id) == list(h41.id.astype(str)) and list(px.model) == list(h41.model) and list(px.prompt_key) == list(h41.prompt_key), \
    "다시 뽑은 H41 2,700행이 h41_proxy.parquet과 다릅니다."
assert (px.text.values == h41.text.fillna("").astype(str).values).all()
print(f"\nH41 대리 재현: 다시 뽑은 {len(px):,}행의 id·라벨·프롬프트·본문이 {H41_FILE.relative_to(ROOT)}와 같음 (그 파일은 읽기만)")

pair_sha = set()
for f in PAIR_FILES:
    t = pd.read_parquet(PAIR_DIR / f"{f}.parquet", columns=["text"]).text.fillna("").astype(str)
    hs = set(t.map(norm_sha1))
    pair_sha |= hs
    print(f"  교차 인코더 짝 파일 {f}: {len(t):,}행, 본문 sha1 {len(hs):,}개")
print(f"교차 인코더 학습 짝 파일 다섯 개의 본문 sha1 합 {len(pair_sha):,}개")
c["in_h41"] = c.id.isin(set(px.id))
c["in_xenc_pairs"] = c.sha1.isin(pair_sha)
assert int(c.in_h41.sum()) == len(px)
print(f"후보 {len(c):,}행 가운데 H41 {int(c.in_h41.sum()):,}행 | 본문이 짝 파일에 있는 행 {int(c.in_xenc_pairs.sum()):,}행 "
      f"{c[c.in_xenc_pairs].model.value_counts().to_dict()} | H41 행 중 짝 파일에 있는 행 {int((c.in_h41 & c.in_xenc_pairs).sum())}행 "
      f"{c[c.in_h41 & c.in_xenc_pairs].model.value_counts().to_dict()}")

# design.md 2-1 (고침): 프롬프트 id가 빈 키(':'로 끝남. 후보에서는 'dhruvtibarewal:' 하나, 1,240행, 프롬프트 정보 없음)는 여러 프롬프트가 한 키로 뭉친 것이라
# "프롬프트 모름"으로 보고 H41 원문의 빈 키 규칙("row:" + id)과 같게 행마다 따로 둡니다. H41 2,700행 뽑기(위)는 원래 키 그대로입니다.
c["prompt_key_orig"] = c.prompt_key
degen = c.prompt_key.str.endswith(":")
print(f"프롬프트 id가 빈 키: {c[degen].prompt_key.value_counts().to_dict()} (그중 H41 행 {int((degen & c.in_h41).sum())}행) → 'row:' + id로 바꿈")
c["prompt_key"] = c.prompt_key.where(~degen, "row:" + c.id)
r = c[~c.in_h41 & ~c.in_xenc_pairs].reset_index(drop=True)
print(f"새 행 후보(H41·짝 파일 겹침 제외) {len(r):,}행, 프롬프트 {r.prompt_key.nunique():,}개")
print("새 행 후보 라벨별:", r.model.value_counts().reindex(LABELS).fillna(0).astype(int).to_dict())
print(f"난수 seed crc32(b'r7_proxy') = {R7_SEED}, 라벨당 최대 {R7_PER_LABEL}행 (단 1 = 앞 {R7_TIER1}행)")
rng = np.random.default_rng(R7_SEED)
keys = np.array(sorted(r.prompt_key.unique()))
order = rng.permutation(len(keys))
by_key = r.groupby("prompt_key").indices
cnt = dict.fromkeys(LABELS, 0)
pick, tier = [], []
for j in order:
    if min(cnt.values()) >= R7_PER_LABEL:
        break
    idx = by_key[keys[j]]
    idx = idx[rng.permutation(len(idx))]
    for i in idx:
        lab = r.model.iat[i]
        if cnt[lab] < R7_PER_LABEL:
            tier.append(1 if cnt[lab] < R7_TIER1 else 2)
            cnt[lab] += 1
            pick.append(i)
o = np.argsort(pick, kind="stable")
nx = r.iloc[np.array(pick)[o]].reset_index(drop=True)
nx["tier"] = np.array(tier, dtype=np.int8)[o]
nx["source"] = nx.origin + "|" + nx.src
nx = nx[["id", "text", "model", "prompt_key", "prompt_key_orig", "source", "tier", "sha1"]]

# 확인 (design.md 6장 P1)
train_ids = set(train.id.astype(str))
assert nx.id.is_unique and not set(nx.id) & set(px.id) and not set(nx.id) & FIX_IDS and not set(nx.id) & train_ids
assert not set(nx.sha1) & pair_sha and not set(nx.sha1) & BAN_SHA and not set(nx.sha1) & set(c.sha1[c.in_h41])
lab_n = nx.model.value_counts().reindex(LABELS).fillna(0).astype(int)
lab_1 = nx[nx.tier == 1].model.value_counts().reindex(LABELS).fillna(0).astype(int)
assert lab_n.max() <= R7_PER_LABEL and lab_1.max() <= R7_TIER1
wcn = nx.text.str.split().str.len()
assert wcn.min() >= WMIN and wcn.max() <= WMAX

OUT.mkdir(parents=True, exist_ok=True)
dest = OUT / "r7_proxy.parquet"
nx.drop(columns=["sha1"]).to_parquet(dest, index=False)
c["in_r7_new"] = c.id.isin(set(nx.id))
cand = c[["id", "sha1", "model", "prompt_key", "prompt_key_orig", "origin", "in_h41", "in_r7_new", "in_xenc_pairs"]]
cand.to_parquet(OUT / "r7_candidates_ids.parquet", index=False)
ov = px[["id"]].merge(c[["id", "in_xenc_pairs", "prompt_key", "prompt_key_orig"]], on="id", how="left")  # prompt_key = 고친 키 (평가의 묶음 단위)
assert list(ov.id) == list(px.id) and ov.in_xenc_pairs.notna().all() and list(ov.prompt_key_orig) == list(px.prompt_key)
ov.to_parquet(OUT / "r7_h41_overlap.parquet", index=False)

both = pd.concat([px.assign(prompt_key=ov.prompt_key.values, part="h41"), nx.assign(part="new")], ignore_index=True)
ppk = nx.groupby("prompt_key").size()
shared = set(nx.prompt_key) & set(ov.prompt_key)
print(f"\n== 새 대리 행: {len(nx):,}행 (단 1 {int((nx.tier == 1).sum()):,} / 단 2 {int((nx.tier == 2).sum()):,}), 프롬프트 {nx.prompt_key.nunique():,}개 "
      f"→ {dest.relative_to(ROOT)} ({dest.stat().st_size / 2**20:.2f}MB)")
print("라벨별 행 수 (새 행 / 그중 단 1 / H41과 합):")
for k in LABELS:
    print(f"  {k:<24} {lab_n[k]:>4} / {lab_1[k]:>4} / {lab_n[k] + PER_LABEL:>4}")
print(f"200행에 못 미친 라벨: {({k: int(v) for k, v in lab_n.items() if v < R7_PER_LABEL}) or '없음'}")
print("출처(origin)별 행 수:", nx.source.str.split("|").str[0].value_counts().to_dict())
print("출처(source)별 행 수 (상위 20):")
print(nx.source.value_counts().head(20).to_string())
print("프롬프트당 행 수 분포 (행 수: 프롬프트 수):", ppk.value_counts().sort_index().to_dict())
print(f"원래 키가 'dhruvtibarewal:'인 새 행 {int((nx.prompt_key_orig == 'dhruvtibarewal:').sum())}행")
print(f"프롬프트당 행 수 평균 {ppk.mean():.2f}, 중앙값 {ppk.median():.0f}, 최대 {ppk.max()} | 단어 수 최소 {wcn.min()} / 중앙 {int(wcn.median())} / 최대 {wcn.max()}")
print(f"H41 행과 프롬프트를 나눠 가진 새 행: 프롬프트 {len(shared):,}개, 새 행 {int(nx.prompt_key.isin(shared).sum()):,}행, H41 행 {int(ov.prompt_key.isin(shared).sum()):,}행")
bpk = both.groupby("prompt_key").size()
print(f"합친 표본: {len(both):,}행, 프롬프트 {both.prompt_key.nunique():,}개, 프롬프트당 행 수 평균 {bpk.mean():.2f} / 최대 {bpk.max()} | "
      f"라벨별 최소 {both.model.value_counts().min()} / 최대 {both.model.value_counts().max()}")
print(f"후보 id 목록: {(OUT / 'r7_candidates_ids.parquet').relative_to(ROOT)} {len(cand):,}행 (in_h41 {int(cand.in_h41.sum()):,}, in_r7_new {int(cand.in_r7_new.sum()):,}, "
      f"in_xenc_pairs {int(cand.in_xenc_pairs.sum()):,}) | H41 겹침 표시: {(OUT / 'r7_h41_overlap.parquet').relative_to(ROOT)} {int(ov.in_xenc_pairs.sum())}행 / {len(ov):,}")
for f in ("r7_proxy.parquet", "r7_candidates_ids.parquet", "r7_h41_overlap.parquet"):
    print(f"  md5 {hashlib.md5((OUT / f).read_bytes()).hexdigest()}  {f}")
print(f"R7 proxy 끝 [{time.time() - T0:.0f}초]")
sys.exit(0)
