"""v15-R10 준비 (design 3절, 5.1절): 서버에서 Base 토크나이저로 기대값을 만들어 r10_expect.json에 씁니다.
학습 노트북(name_that_llm_v12_H6.ipynb)의 셀을 그대로 exec해 Stage 1 표본을 뽑고(예산 A, seed 42), 토큰 id를 두 토크나이저로 계산합니다.
- Stage 1 표본의 지문 md5 목록이 v12-H6 K1 기록(out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz)과 같은지
- Stage 1 표본 + train의 토큰 id(echo 뒤)가 Qwen3-8B-Base 토크나이저와 Qwen3-Embedding-8B 토크나이저에서 같은지
모델 가중치는 읽지 않습니다. 1코어, 약 1GB, 약 2분.
사용: <python(torch·transformers 있는 venv)> -I prep_r10.py   (저장소 루트에서)
"""
import hashlib, json, os, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import r10lib as L

T0 = time.time()
TOK = ROOT / "out/v15/R10/tok"
for d, want in (("base", L.REF_TOK_MD5), ("emb", L.EMB_TOK_MD5)):
    for n, m in want.items():
        got = hashlib.md5(open(TOK / d / n, "rb").read()).hexdigest()
        assert got == m, f"{TOK / d / n} md5 {got} != {m}"
assert hashlib.md5(open(ROOT / "data/open-pool/ntl_open_pool.parquet", "rb").read()).hexdigest() == L.POOL_MD5

tmp = Path(tempfile.mkdtemp(prefix="r10prep_"))
(tmp / "in/name-that-llm").mkdir(parents=True)
(tmp / "in/open-pool").mkdir()
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, tmp / "in/name-that-llm" / f)
os.symlink(ROOT / "data/open-pool/ntl_open_pool.parquet", tmp / "in/open-pool/ntl_open_pool.parquet")
for k in [k for k in os.environ if k.startswith("NTL_")]:
    del os.environ[k]
os.environ.update(NTL_INPUT=str(tmp / "in"), NTL_WORK=str(tmp), TOKENIZERS_PARALLELISM="false")

nb = json.load(open(ROOT / "name_that_llm_v12_H6.ipynb", encoding="utf-8"))
G = {"__name__": "__main__"}
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] != "code":
        continue
    if s.startswith("import gc, glob") or s.startswith("COMP = locate_competition_dir()") or s.startswith("import torch"):
        exec(compile(s, "<v12_H6 cell>", "exec"), G)
    elif s.startswith("FUNCTION_WORDS = set("):
        exec(compile(s.split("class MultiViewVectorizer")[0], "<v12_H6 cell sample_pool>", "exec"), G)
    if s.startswith("import torch"):
        break
exec(compile(L.TOK_HASH_SRC, "<r10 hook>", "exec"), G)
import numpy as np
from transformers import AutoTokenizer

CFG = G["CFG"]
assert (CFG["lora_pool_mode"], CFG["lora_pool_per_label"], CFG["seed"], CFG["echo_input"], CFG["max_len"]) == ("sample", 2500, 42, True, 384), CFG
lp, w = G["lora_stage1_pool"]()
texts = lp.text.tolist()
labels = lp.model.map(G["L2I"]).values
z = np.load(ROOT / "out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz")
md5s = np.array([hashlib.md5(t.encode()).hexdigest() for t in texts], dtype="U32")
same_rows = len(md5s) == len(z["md5"]) and bool((md5s == z["md5"]).all()) and bool((labels == z["label"]).all())
print(f"Stage 1 표본 {len(texts):,}행 | v12-H6 K1 stage1_rows.npz({len(z['md5']):,}행)와 지문 md5·라벨이 같은가: {same_rows}")
assert same_rows and len(texts) == 44984

tb = AutoTokenizer.from_pretrained(str(TOK / "base"), padding_side="right")
te = AutoTokenizer.from_pretrained(str(TOK / "emb"), padding_side="right")
for t in (tb, te):
    if t.pad_token is None:
        t.pad_token = t.eos_token
print("pad 토큰: base", tb.pad_token, tb.pad_token_id, "| emb", te.pad_token, te.pad_token_id, "| eos: base", tb.eos_token_id, "| emb", te.eos_token_id)
out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "pool_md5": L.POOL_MD5, "n_rows": len(texts), "rows_md5": G["r10_rows_md5"](texts),
       "label_min": int(np.bincount(labels).min()), "label_max": int(np.bincount(labels).max()),
       "pad_token_id": {"base": tb.pad_token_id, "emb": te.pad_token_id}}
train_texts = G["train"].text.tolist()
for name, tx in (("stage1", texts), ("train", train_texts)):
    ib, sb = G["tokenize_all"](tb, tx)
    ie, se = G["tokenize_all"](te, tx)
    n_same = sum(a.shape == b.shape and bool((a == b).all()) for a, b in zip(ib, ie))
    hb, he = G["r10_tok_hash"](ib, sb), G["r10_tok_hash"](ie, se)
    lens = np.array([len(a) for a in ib])
    print(f"{name}: {len(tx):,}행 | 토큰 id가 같은 행 {n_same:,} | 풀링 시작 같음 {bool((sb == se).all())} | 해시 base {hb} / emb {he} | "
          f"echo 뒤 토큰 수 합 {int(lens.sum()):,}, 최대 {int(lens.max())}, 가장 큰 id {max(int(a.max()) for a in ib)}")
    assert n_same == len(tx) and hb == he and (sb == se).all()
    out[f"tok_hash_{name}"] = hb
    out[f"max_len_echo_{name}"] = int(lens.max())
    out[f"n_tokens_echo_{name}"] = int(lens.sum())
# 이 서버(aarch64)의 Stage 2 fold 0 배치 순서 해시(보고만: x86 원 로그 57470f0cb9dc와는 정렬 동점 순서가 달라 같을 수 없음, v15-R3 design 5.1)
fold = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"].astype(int)
ids0, _ = G["tokenize_all"](te, G["train"].text.values[np.where(fold != 0)[0]].tolist())
out["fold0_hash_this_server"] = G["batch_order_hash"](G["make_batches"](np.array([len(a) for a in ids0]), 1, True, seed=42))
out["machine"] = __import__("platform").machine()
json.dump(out, open(HERE / "r10_expect.json", "w"), ensure_ascii=False, indent=1)
print("저장:", HERE / "r10_expect.json", json.dumps(out, ensure_ascii=False))
print(f"### R10 PREP 끝 | {(time.time() - T0) / 60:.1f}분")
