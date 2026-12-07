# v18-H5 학습 커널: Qwen3-Embedding-8B(공식, 동결) native 임베딩 뽑기 — train 2,699행 + 예산 A 풀 표본 30,000행. design.md 3.2·4.2.
# Kaggle T4×2, 인터넷 없음. 머리 학습은 서버 CPU(heads.py). 출력은 /kaggle/working/h5/.
# 아직 push하지 않음(S1 결정 12-08: v17-H1 커널 뒤 주간 한도가 남으면 다시 봄). smoke는 NTL_H5_SMOKE=1(CPU, 작은 가짜 모델).
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
SMOKE = os.environ.get("NTL_H5_SMOKE") == "1"
INP = Path(os.environ.get("NTL_H5_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("NTL_H5_WORK", "/kaggle/working")) / "h5"
OUT.mkdir(parents=True, exist_ok=True)
STOP_H = float(os.environ.get("NTL_H5_STOP_H", "2.85"))     # design 3.2: 경과 2.85h에서 풀 임베딩 멈춤
POOL_N = int(os.environ.get("NTL_H5_POOL_N", "30000"))
CHUNK = int(os.environ.get("NTL_H5_CHUNK", "2000"))
LOG = open(OUT / "h5_emb.log", "a", encoding="utf-8")


def log(s):
    s = f"[{(time.time() - T0) / 60:6.1f}분] {s}"
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def fail(why):
    log(f"== H5 EMB 실패 == {why}")
    json.dump({"ok": False, "why": why}, open(OUT / "done.json", "w"))
    sys.exit(1)


import qemb_lib as Q  # noqa: E402  # INLINE: make_kernel.py가 이 줄을 qemb_lib.py 원문으로 바꿈(스크립트 커널은 파일 하나)


def find_one(pattern):
    hits = sorted(glob.glob(str(INP / "**" / pattern), recursive=True))
    return Path(hits[0]) if hits else None


def model_dir():
    for c in sorted(glob.glob(str(INP / "**" / "config.json"), recursive=True)):
        d = Path(c).parent
        if (d / "1_Pooling").exists() or (d / "config_sentence_transformers.json").exists():
            return d
    return None


import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

log(f"v18-H5 임베딩 커널 시작 | smoke {SMOKE} | torch {torch.__version__} | GPU {torch.cuda.device_count()}")
comp = find_one("train.csv")
pool_path = find_one("ntl_open_pool.parquet")
mdir = model_dir()
if comp is None or pool_path is None or mdir is None:
    fail(f"입력 없음 train {comp} pool {pool_path} model {mdir}")
train = pd.read_csv(comp)
train["text"] = train["text"].astype(str)
labels = Q.LABELS
assert set(train.model) == set(labels)
L2I = {m: i for i, m in enumerate(labels)}
ytr = train.model.map(L2I).values
cfg = json.load(open(mdir / "config.json"))
rec = dict(model_dir=str(mdir), n_layers=cfg.get("num_hidden_layers"), hidden=cfg.get("hidden_size"),
           tok_md5=hashlib.md5((mdir / "tokenizer.json").read_bytes()).hexdigest(), labels=labels, instruct=Q.INSTRUCT)
log(f"모델 {mdir} | 층 {rec['n_layers']} hidden {rec['hidden']} | tokenizer.json md5 {rec['tok_md5']} (HF 1d8ad4ca: 6e52ac11…)")
if not SMOKE and (rec["n_layers"], rec["hidden"]) != (36, 4096):
    fail(f"Qwen3-Embedding-8B 아님: {rec['n_layers']} 층, hidden {rec['hidden']}")

tok = AutoTokenizer.from_pretrained(str(mdir))
ids_tr, n_trunc = Q.tokenize(tok, train.text.tolist())
rec.update(train_tok_hash=Q.tok_hash(ids_tr), train_trunc=n_trunc, train_max_len=max(map(len, ids_tr)))
log(f"train 토큰: {len(ids_tr):,}행, 자름 {n_trunc}, 최대 {rec['train_max_len']}, 해시 {rec['train_tok_hash']}")

# ---------- 몸통 (동결, fp16, 두 장에 층 나눔) ----------
t = time.time()
if torch.cuda.is_available() and not SMOKE:
    ng = torch.cuda.device_count()
    model = AutoModel.from_pretrained(str(mdir), dtype=torch.float16, device_map="auto",
                                      max_memory={i: "13GiB" for i in range(ng)})
else:
    model = AutoModel.from_pretrained(str(mdir), dtype=torch.float32)
model.eval()
rec["load_s"] = round(time.time() - t, 1)
log(f"몸통 올림 {rec['load_s']}초 | device_map {getattr(model, 'hf_device_map', 'cpu') if not SMOKE else 'cpu'}")

# ---------- 점검 G1~G3 (design 4.2) ----------
order = np.argsort([len(a) for a in ids_tr])[::-1]
g_rows = order[:200 if not SMOKE else 24]
mx = Q.MaxAbs(model)
t = time.time()
eg, _ = Q.embed(model, ids_tr, rows=g_rows, log=log, every=10 ** 9)
g_s = (time.time() - t) / len(g_rows)
mx.remove()
mmax = max(mx.v.values())
rec.update(g1_maxabs={str(k): round(v, 1) for k, v in sorted(mx.v.items())}, g1_max=mmax, g2_s_per_row_longest=round(g_s, 4),
           g1_finite=bool(np.isfinite(eg).all()))
log(f"G1 층별 최대 |h| 가장 큰 값 {mmax:,.1f} (fp16 한계 65,504의 {mmax / 65504:.1%}), 유한 {rec['g1_finite']} | G2 가장 긴 {len(g_rows)}행 {g_s:.3f}초/행")
if not rec["g1_finite"] or not np.isfinite(mmax) or mmax >= 0.9 * 65504:
    fail(f"G1 넘침 위험: 최대 |h| {mmax}")
e1, _ = Q.embed(model, ids_tr, rows=g_rows[:8], max_tokens=1, log=log, every=10 ** 9)   # 배치 1
e8, _ = Q.embed(model, ids_tr, rows=g_rows[:8], max_tokens=10 ** 9, log=log, every=10 ** 9)  # 배치 8
cos = float((e1 * e8).sum(1).min())
rec["g3_cos_min"] = cos
log(f"G3 배치 1 vs 배치 8 코사인 최소 {cos:.6f} (문턱 0.999)")
if cos < 0.999:
    fail(f"G3 배치 불일치 {cos}")
if not SMOKE and g_s > 0.60:
    log(f"※ G2 가장 긴 행 {g_s:.3f}초/행 > 0.60: 풀 행은 시간 규칙이 줄임(기록)")

# ---------- train 임베딩 ----------
t = time.time()
Etr, done = Q.embed(model, ids_tr, log=log)
assert done.all()
rec["train_s_per_row"] = round((time.time() - t) / len(ids_tr), 4)
np.savez(OUT / "train_emb.npz", emb=Etr.astype(np.float16), ids=np.asarray(train.id.astype(str).tolist(), dtype="U32"), y=ytr)
log(f"train 임베딩 끝: {Etr.shape}, {rec['train_s_per_row']:.3f}초/행")

# ---------- 풀 예산 A 표본 → 층화 30,000행 ----------
import pyarrow.parquet as pq  # noqa: E402
cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group"] if c in pq.ParquetFile(pool_path).schema_arrow.names]
pool = pd.read_parquet(pool_path, columns=cols)
lp = Q.pool_budget_a(pool, train, labels)
del pool
rec["pool_a_rows"], rec["pool_a_md5"] = len(lp), Q.rows_md5(lp.text.tolist())
log(f"예산 A 표본 {len(lp):,}행 md5 {rec['pool_a_md5']} (기대 {Q.POOL_ROWS_MD5}: {rec['pool_a_md5'] == Q.POOL_ROWS_MD5})")
if not SMOKE and rec["pool_a_md5"] != Q.POOL_ROWS_MD5:
    fail("예산 A 표본이 v12-H6·R10과 다름")
yp_all = lp.model.map(L2I).values
sel = Q.strat_order(yp_all, POOL_N, k=len(labels))
np.save(OUT / "pool_sel.npy", sel)
ids_p, n_trunc_p = Q.tokenize(tok, lp.text.iloc[sel].tolist())
rec.update(pool_n=len(sel), pool_trunc=n_trunc_p, pool_tok_hash=Q.tok_hash(ids_p))
log(f"풀 층화 {len(sel):,}행, 라벨별 최소 {np.bincount(yp_all[sel], minlength=len(labels)).min()}, 자름 {n_trunc_p}")

deadline = T0 + STOP_H * 3600
t = time.time()
n_done = 0
for c0 in range(0, len(sel), CHUNK):
    f = OUT / f"pool_emb_{c0 // CHUNK:03d}.npz"
    rows = np.arange(c0, min(c0 + CHUNK, len(sel)))
    if f.exists():  # 이어 하기
        n_done += len(rows)
        continue
    if time.time() > deadline:
        log(f"시간 규칙(경과 {STOP_H}h): 풀 {n_done:,}행에서 멈춤")
        break
    E, dn = Q.embed(model, ids_p, rows=rows, deadline=deadline, log=log, every=10 ** 9)
    keep = rows[dn]
    np.savez(f, emb=E[dn].astype(np.float16), pos=keep, y=yp_all[sel][keep])
    n_done += int(dn.sum())
    log(f"풀 조각 {f.name}: {int(dn.sum())}행 | 누적 {n_done:,}/{len(sel):,} | {(time.time() - t) / max(n_done, 1):.3f}초/행")
    if not dn.all():
        log(f"시간 규칙(경과 {STOP_H}h): 조각 안에서 멈춤")
        break
rec.update(pool_done=n_done, pool_s_per_row=round((time.time() - t) / max(n_done, 1), 4), total_h=round((time.time() - T0) / 3600, 3), ok=True)
json.dump(rec, open(OUT / "done.json", "w"), ensure_ascii=False, indent=1)
log(f"== H5 EMB DONE == 풀 {n_done:,}행, 합 {rec['total_h']}h")
