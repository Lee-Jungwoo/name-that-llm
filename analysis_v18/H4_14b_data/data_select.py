"""v18-H4 (나) Stage 1 풀 고르기 (CPU만, 설계 design.md 3장). 지문 원문은 출력하지 않습니다.

풀 D = 아래 넷의 합(정규화 본문 norm으로 중복 제거, 먼저 나온 것 남김):
  1. nlm_pool_v5 (dhruvtibarewal/nlm-matched-clean, MIT; 행마다 상류 라이선스) 가운데 지금 Stage 1 풀(고정판 230,950행)에 있는 행.
     (고정판 행은 대리(proxy) 후보가 아니었음: R7 후보 = 고정판 밖 행만.)
  2. out/v15/H4/h4_new_rows.parquet 38,193행 (S1이 만든 "대리 6,295행과 그 prompt_key를 모두 뺀" 풀 밖 공개 행;
     claude_code_gen·open_pool_20261130_new·nlm_pool_v5, CC BY-SA 4.0 / MIT).
  3. adisak/kimi-k3-reasoning-passages reasoning_effort high, F2 거름판 (CC BY 4.0), 2,097행.
  4. markbarney/five-models-1k (CC BY 4.0) 가운데 glm-5.3(reasoning low, 충실도 낮음 docs/12) 뺀 행.
빼는 것: 18라벨 밖, train 정규화 본문 같음, test(3행) 정규화 본문 같음, train prompt_id 행(고정판 규칙),
  감사 제외(docs/12_aug_pairs_v14.md 5번·2.3절, 결과 전): 2번의 nlm_pool_v5 출처 행 가운데 gemini-3.7-flash·kimi-k3·src ayhampar/*·prvsiyan/*,
  그리고 open-pool-v13의 gemini37_unverified.parquet(관리자가 경로 미확인으로 뺀 행)와 본문이 같은 고정판 밖 행,
  "대리 위험" 행(대리 후보 출처 = 고정판 밖 open-pool-v13·nlm_pool_v5·ystsuji filtered_v14 행 가운데 h4_new_rows에 없는 것)과
  본문이 같은 행, 그 행들의 프롬프트(prompt_canon/prompt_key)와 같은 프롬프트의 3·4번 행, 고정판·v5 라벨이 서로 다른 행.
출력: out/v18/H4/h4v18_stage1_pool.parquet (text, model, origin, in_fixed, norm_md5) 와 요약 json.
실행: OMP_NUM_THREADS=4 python -I analysis_v18/H4_14b_data/data_select.py  (토큰 길이는 5,000행씩 나눠 셈, 최대 RSS 6GiB 아래가 목표)
"""
import gc
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v18/H4"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]  # train_h5.py와 같은 순서
L2I = {n: i for i, n in enumerate(LABELS)}
SRC = dict(
    fixed=("data/open-pool/ntl_open_pool.parquet", "10d1c13b5a9f9a8c3c2cf64a1d4508b8"),
    v13=("data/open-pool-v13/ntl_open_pool.parquet", None),
    v5=("data/nlm-matched-clean/nlm_pool_v5.parquet", "caa4624d3a12868225cb2ac41af84881"),
    v2=("data/nlm-matched-clean/nlm_pool_v2.parquet", None),
    mc=("data/nlm-matched-clean/nlm_matched_clean.parquet", None),
    h4new=("out/v15/H4/h4_new_rows.parquet", "39fab83b6ee42043ab5fec22001ca586"),
    adisak=("data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet", None),
    mb=("data/aug_pairs/markbarney_five_models_1k/passages.csv", None),
    ys_cc=("data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet", None),
    ys_glm=("data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet", None),
    ys_v5=("data/aug_pairs/filtered_v14/ystsuji_nlm_v5_novel_f2_filtered.parquet", None),
    ys_codex=("data/aug_pairs/filtered_v14/ystsuji_openai_codex_f2_filtered.parquet", None),
    g37u=("data/open-pool-v13/gemini37_unverified.parquet", None),
)
REF_FIXED_BUNDLE = "58d29eeda2a767fca6fe003c90a3df50"  # H3m·H5·H11 Stage 1 행 묶음 md5 (230,950행)


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(key, cols=None):
    p = ROOT / SRC[key][0]
    df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p, columns=cols)
    m = md5_file(p)
    if SRC[key][1] is not None:
        assert m == SRC[key][1], (key, m)
    INFO["files"][key] = dict(path=SRC[key][0], md5=m, rows=len(df))
    return df


t0 = time.time()
INFO = dict(files={})
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
TRAIN_N = set(train.text.map(norm))
TEST_N = set(test.text.fillna("").astype(str).map(norm))
TRAIN_PID = set(train.prompt_id.astype(str))

# ---- 지금 Stage 1 풀 (H5 train_h5.py 규칙 그대로 다시 만들고 묶음 md5 대조) ----
fx = read("fixed", ["id", "text", "model", "prompt_group", "prompt_canon", "flag_kb_proxy"])
fx = fx[fx.model.isin(LABELS)].reset_index(drop=True)
fx = fx[~fx.text.map(norm).isin(TRAIN_N)].reset_index(drop=True)
tail = fx.prompt_group.fillna("").astype(str).str.split(":").str[-1]
fx = fx[~tail.isin(TRAIN_PID).values].reset_index(drop=True)
bundle = hashlib.md5("".join(hashlib.md5(t.encode()).hexdigest() for t in fx.text).encode()).hexdigest()
print(f"지금 Stage 1 풀: {len(fx):,}행, 묶음 md5 {bundle} = {REF_FIXED_BUNDLE} {bundle == REF_FIXED_BUNDLE}", flush=True)
assert len(fx) == 230950 and bundle == REF_FIXED_BUNDLE
fx["n"] = fx.text.map(norm)
FIX_N = set(fx.n)
FIX_LAB = dict(zip(fx.n, fx.model))
fx_raw_all = read("fixed", ["text", "prompt_canon"])  # 고정판 전체(231,036) 본문: 대리 후보 판정용
FIXRAW_N = set(fx_raw_all.text.map(norm))
FIX_PROMPTS = set(fx_raw_all.prompt_canon.dropna().astype(str))
del fx_raw_all
gc.collect()

# ---- 대리 위험 집합: 대리 후보 출처(고정판 밖 행) 가운데 h4_new_rows에 없는 행 ----
h4 = read("h4new")
h4["n"] = h4.text.map(norm)
H4_N = set(h4.n)
v13 = read("v13", ["text", "prompt_canon"])
v13["n"] = v13.text.map(norm)
v5 = read("v5")
v5["n"] = v5.text.map(norm)
ys = {k: read(k) for k in ["ys_cc", "ys_glm", "ys_v5", "ys_codex"]}
risk_rows = []
v13_out = v13[~v13.n.isin(FIXRAW_N)]
risk_rows.append(("open_pool_v13_밖", v13_out[~v13_out.n.isin(H4_N)]))
v5_out = v5[~v5.n.isin(FIXRAW_N)]
risk_rows.append(("nlm_v5_밖", v5_out[~v5_out.n.isin(H4_N)]))
for k, d in ys.items():
    d = d.assign(n=d.text.map(norm))
    d = d[~d.n.isin(FIXRAW_N)]
    risk_rows.append((k, d[~d.n.isin(H4_N)]))
RISK_N, RISK_P = set(), set()
INFO["proxy_risk"] = {}
for name, d in risk_rows:
    RISK_N |= set(d.n)
    for c in ["prompt_canon", "prompt_key", "v5_prompt_key"]:
        if c in d.columns:
            RISK_P |= set(d[c].dropna().astype(str))
    INFO["proxy_risk"][name] = len(d)
print(f"대리 위험 본문 {len(RISK_N):,}개, 대리 위험 프롬프트 키 {len(RISK_P):,}개 | 출처별 {INFO['proxy_risk']}", flush=True)
V13_N = set(v13.n)
del v13, v13_out, risk_rows
gc.collect()

# ---- 후보 1: v5 ∩ 고정 Stage 1 풀 ----
INFO["v5"] = dict(raw=len(v5), labels_ok=int(v5.model.isin(LABELS).sum()))
v5 = v5[v5.model.isin(LABELS)].drop_duplicates("n").reset_index(drop=True)
in_fix = v5.n.isin(FIX_N)
INFO["v5"].update(dedup=len(v5), in_fixed_stage1=int(in_fix.sum()), outside=int((~in_fix).sum()),
                  outside_in_h4new=int(v5[~in_fix].n.isin(H4_N).sum()))
d1 = v5[in_fix].copy()
lab_same = d1.n.map(FIX_LAB) == d1.model
INFO["v5"]["label_mismatch_vs_fixed"] = int((~lab_same).sum())
d1 = d1[lab_same.values]
d1 = d1.assign(origin="nlm_pool_v5∩fixed", in_fixed=True)[["text", "model", "origin", "in_fixed", "n"]]

# ---- 후보 2: h4_new_rows (감사 제외 적용) ----
V5_SRC = dict(zip(v5.n, v5.src))
h4["src"] = h4.n.map(V5_SRC)
g37u = read("g37u", ["text"])
G37U_N = set(g37u.text.map(norm))
del g37u
audit = (h4.origin == "nlm_pool_v5") & (h4.model.isin(["gemini-3.7-flash", "kimi-k3"])
                                        | h4.src.fillna("").str.contains(r"^(?:ayhampar|prvsiyan)/", regex=True))
g37 = h4.n.isin(G37U_N)
INFO["h4new_audit"] = dict(rows=len(h4), nlm_v5_3_7_kimi_ayhampar_prvsiyan=int(audit.sum()), in_gemini37_unverified=int(g37.sum()),
                           either=int((audit | g37).sum()), by_model_dropped=h4[audit | g37].model.value_counts().to_dict())
d2 = h4[~(audit | g37).values]
d2 = d2.assign(origin="h4new:" + d2.origin, in_fixed=False)[["text", "model", "origin", "in_fixed", "n"]]

# ---- 후보 3: adisak high ----
ad = read("adisak")
ad = ad[ad.reasoning_effort == "high"].copy()
ad["n"] = ad.text.map(norm)
d3 = ad.assign(origin="adisak_kimi_high", in_fixed=ad.n.isin(FIX_N))[["text", "model", "origin", "in_fixed", "n"]]

# ---- 후보 4: markbarney (glm-5.3 low 뺌, 대리 위험 프롬프트 뺌) ----
mb = read("mb")
INFO["mb"] = dict(raw=len(mb))
mb = mb[mb.text.notna() & (mb.model != "glm-5.3")].copy()
mb["n"] = mb.text.astype(str).map(norm)
INFO["mb"].update(no_glm53=len(mb), prompt_in_risk=int(mb.prompt_id.astype(str).isin(RISK_P).sum()),
                  in_fixed=int(mb.n.isin(FIX_N).sum()), in_v13=int(mb.n.isin(V13_N).sum()))
mb = mb[~mb.prompt_id.astype(str).isin(RISK_P)]
d4 = mb.assign(origin="markbarney_5m", in_fixed=mb.n.isin(FIX_N))[["text", "model", "origin", "in_fixed", "n"]]

# ---- 합치기·거르기 ----
D = pd.concat([d1, d2, d3, d4], ignore_index=True)
steps = {"합침": len(D)}
D = D[D.model.isin(LABELS)]; steps["18라벨"] = len(D)
D = D[~D.n.isin(TRAIN_N)]; steps["train 본문 같음 뺌"] = len(D)
D = D[~D.n.isin(TEST_N)]; steps["test 본문 같음 뺌"] = len(D)
D = D[~(D.n.isin(RISK_N) & ~D.in_fixed)]; steps["대리 위험 본문 뺌(고정판 밖 행만)"] = len(D)
D = D[~(D.n.isin(G37U_N) & ~D.in_fixed)]; steps["gemini37_unverified 본문 뺌(고정판 밖 행만)"] = len(D)
D = D.drop_duplicates("n", keep="first").reset_index(drop=True); steps["norm 중복 뺌"] = len(D)
INFO["steps"] = steps
print("거르기:", steps, flush=True)

# ---- 숫자 ----
D["norm_md5"] = [hashlib.md5(x.encode()).hexdigest() for x in D.n]
D["row_md5"] = [hashlib.md5(t.encode()).hexdigest() for t in D.text]
cnt = D.model.value_counts().reindex(LABELS).fillna(0).astype(int)
fcnt = fx.model.value_counts().reindex(LABELS).fillna(0).astype(int)
INFO["D"] = dict(rows=len(D), in_fixed=int(D.in_fixed.sum()), frac_in_fixed=round(float(D.in_fixed.mean()), 4),
                 fixed_covered=round(float(D.in_fixed.sum() / len(fx)), 4), fixed_not_in_D=int(len(fx) - D.in_fixed.sum()),
                 by_origin=D.origin.value_counts().to_dict(),
                 per_label={k: int(v) for k, v in cnt.items()}, fixed_per_label={k: int(v) for k, v in fcnt.items()},
                 overlap_train=int(D.n.isin(TRAIN_N).sum()), overlap_test=int(D.n.isin(TEST_N).sum()),
                 overlap_risk_outside_fixed=int((D.n.isin(RISK_N) & ~D.in_fixed).sum()),
                 words_mean=round(float(D.text.str.split().str.len().mean()), 1),
                 fixed_words_mean=round(float(fx.text.str.split().str.len().mean()), 1))
w = (len(D) / K_ if (K_ := (cnt > 0).sum()) else 1) / np.maximum(cnt.values, 1)
INFO["D"]["balance_weight_min_max"] = [round(float(w[cnt.values > 0].min()), 3), round(float(w[cnt.values > 0].max()), 3)]
fw = (len(fx) / 18) / np.maximum(fcnt.values, 1)
INFO["D"]["fixed_balance_weight_min_max"] = [round(float(fw.min()), 3), round(float(fw.max()), 3)]
bundle_D = hashlib.md5("".join(D.row_md5).encode()).hexdigest()
INFO["D"]["bundle_md5"] = bundle_D
# 참고: nlm_pool_v2 / matched_clean / 그 밖 공개 파일이 고정판과 얼마나 겹치는지
D_N = set(D.n)
INFO["D"]["in_gemini37_unverified"] = int(D.n.isin(G37U_N).sum())
for k in ["v2", "mc"]:
    d = read(k, ["text", "model"])
    nn = d.text.map(norm)
    INFO.setdefault("ref_overlap_fixed", {})[k] = dict(rows=len(d), in_fixed=int(nn.isin(FIX_N).sum()), in_D=int(nn.isin(D_N).sum()))
for k, d in ys.items():
    nn = d.text.map(norm)
    INFO.setdefault("ref_overlap_fixed", {})[k] = dict(rows=len(d), in_fixed=int(nn.isin(FIX_N).sum()), in_h4new=int(nn.isin(H4_N).sum()),
                                                       in_D=int(nn.isin(D_N).sum()))
# 토큰 길이 (Qwen3-14B 토크나이저, 접두 없이)
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/linux/jw/models/Qwen3-14B-Base")
    def tlen(texts):
        texts = list(texts)
        L = np.concatenate([np.array([len(x) for x in tok(texts[i:i + 5000], add_special_tokens=False)["input_ids"]])
                            for i in range(0, len(texts), 5000)])
        return dict(mean=round(float(L.mean()), 1), p50=int(np.median(L)), p99=int(np.percentile(L, 99)), max=int(L.max()), over383=int((L > 383).sum()))
    INFO["D"]["tokens"] = tlen(D.text)
    INFO["D"]["fixed_tokens"] = tlen(fx.text)
except Exception as e:  # 토큰 길이는 참고
    INFO["D"]["tokens_error"] = repr(e)

OUT.mkdir(parents=True, exist_ok=True)
outp = OUT / "h4v18_stage1_pool.parquet"
D[["text", "model", "origin", "in_fixed", "norm_md5", "row_md5"]].to_parquet(outp, index=False)
INFO["out"] = dict(path=str(outp.relative_to(ROOT)), md5=md5_file(outp), rows=len(D))
INFO["sec"] = round(time.time() - t0, 1)
(OUT / "h4v18_data_select.json").write_text(json.dumps(INFO, ensure_ascii=False, indent=1))
print(json.dumps(INFO, ensure_ascii=False, indent=1))
print("### H4v18 DATA SELECT DONE", flush=True)
