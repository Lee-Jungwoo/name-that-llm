"""v14-H41 대리 test 집합 (design.md 4.1). v9 LoRA·DeBERTa H4·n-gram 어느 것도 본 적 없는 라벨 있는 행.

후보
- 갱신 풀 data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet 중 고정 풀 data/open-pool/ntl_open_pool.parquet에 없는 행(id 기준)
- data/aug_pairs/ystsuji_pool_union/ntl_stage1_pool_union.parquet 중 pool_origin이 nlm_pool_v5 또는 claude_code_gen인 행
제외 (차례대로 세어 기록)
- 18라벨 밖
- source(갱신 풀은 source_dataset, union은 source)가 openai_codex_stage1_gap_fill_* 인 행
- 단어 수(text.split())가 train 범위(36~274) 밖
- 정규화 본문(소문자, 공백 하나로)의 sha1이 고정 풀 또는 train에 있음
- prompt_group의 마지막 부분(':' 기준)·prompt_canon·v5_prompt_key가 train prompt_id와 같음, flag_train_prompt_regen·flag_near_train_prompt 참
- 후보 안 같은 sha1은 처음 것만 남김 (기록)
추출: prompt_key(prompt_canon → v5_prompt_key → prompt_group → "row:"+id 첫 값) 단위로 섞어(rng = default_rng(crc32(b"h41_proxy")))
그 차례대로 프롬프트의 행을 모두 넣되, 라벨이 이미 150행이면 그 라벨 행은 넣지 않음.

출력: out/v14/H41/proxy/h41_proxy.parquet (id, text, model, prompt_key, source)
사용: .venv/bin/python -I analysis_v14/H41_test_folds/make_proxy.py  (로그는 stdout)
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
OUT = ROOT / "out/v14/H41/proxy"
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

OUT.mkdir(parents=True, exist_ok=True)
dest = OUT / "h41_proxy.parquet"
px.to_parquet(dest, index=False)

lab_n = px.model.value_counts().reindex(LABELS).fillna(0).astype(int)
ppk = px.groupby("prompt_key").size()
print(f"\n== 대리 test 집합: {len(px):,}행, 프롬프트 {px.prompt_key.nunique():,}개 → {dest.relative_to(ROOT)} "
      f"({dest.stat().st_size / 2**20:.2f}MB)")
print("라벨별 행 수:")
for k, v in lab_n.items():
    print(f"  {k:<24} {v}")
n50 = int((lab_n >= 50).sum())
print(f"50행 이상 라벨 {n50}개 / 18" + ("" if n50 >= 12 else "  (12개 미만: BA는 있는 라벨만으로 냄)"))
print("출처(origin)별 행 수:", px.source.str.split("|").str[0].value_counts().to_dict())
print("출처(source)별 행 수 (상위 30):")
print(px.source.value_counts().head(30).to_string())
print("프롬프트당 행 수 분포 (행 수: 프롬프트 수):", ppk.value_counts().sort_index().to_dict())
print(f"프롬프트당 행 수 평균 {ppk.mean():.2f}, 중앙값 {ppk.median():.0f}, 최대 {ppk.max()}")
wcp = px.text.str.split().str.len()
print(f"단어 수 최소 {wcp.min()} / 중앙 {int(wcp.median())} / 최대 {wcp.max()}")
print(f"H41 proxy 끝 [{time.time() - T0:.0f}초]")
sys.exit(0)
