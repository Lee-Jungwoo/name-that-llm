"""실험 14-H49 군 데이터 (설계 3.2·3.3절). p00_audit.py·h49_gpu.py·selftest_cpu.py가 import해서 씁니다. CPU만.

정규화 norm = 노트북과 같은 re.sub(r"\\W+", " ", s.lower()).strip().
우리 Stage 1 풀 (노트북 데이터 셀 + deb_stage1_pool 규칙): data/open-pool/ntl_open_pool.parquet -> 18라벨 -> train norm 같은 행 제거
  -> prompt_group 마지막 부분 = train prompt_id 인 행 제거(86행) -> 230,950행 (파일 순서 유지).
H49 군 (3.2절): nlm_pool_v5 -> 1. 18라벨 밖 제거 -> 2. train norm 같음 제거 -> 3. 86행과 norm 같음 제거 -> 4. norm 중복 제거(첫 행)
  -> 5. 우리 Stage 1 풀(norm)에 없는 행만 누수 점검: sim_train_prompt ≥ 0.1840 또는 max_cos_train ≥ 0.30 이면 제거.
  누수 공간 = analysis_v14/AUG_pairs/audit_v14_public.py 113~123·219~221행과 같은 계산 (내용어 TF-IDF를 train + 우리 풀
  (18라벨, train norm 제외, 231,036행)로 맞춤, train 프롬프트 중심 코사인 최대, train 지문 코사인 최대).
C 군 (3.3절): 우리 Stage 1 풀에서 np.random.default_rng(49).choice(230950, N, replace=False)를 정렬.
지문 원문은 출력하지 않습니다.
"""
import gc
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]  # name_that_llm_v11_H4.ipynb 설정 셀과 같은 순서
L2I = {n: i for i, n in enumerate(LABELS)}
K = len(LABELS)
V5_PATH = ROOT / "data/nlm-matched-clean/nlm_pool_v5.parquet"
V5_MD5 = "caa4624d3a12868225cb2ac41af84881"
POOL_PATH = ROOT / "data/open-pool/ntl_open_pool.parquet"
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"
TRAIN_PATH = ROOT / "data/name-that-llm/train.csv"
N_POOL_RAW, N_STAGE1 = 231_036, 230_950
TAU_PROMPT, TAU_MAXCOS = 0.1840, 0.30
C_SEED = 49
STOP_FRAC = 0.05  # 3.2절 5번: 우리 풀 밖 행의 5%를 넘게 빠지면 멈춤


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def text_digest(texts):
    """행 순서까지 포함한 지문 목록의 sha1 (결정성·같은 행 확인용, 원문은 내보내지 않음)."""
    h = hashlib.sha1()
    for t in texts:
        h.update(hashlib.sha1(t.encode("utf-8")).digest())
    return h.hexdigest()


def load_train():
    tr = pd.read_csv(TRAIN_PATH)
    tr["text"] = tr["text"].astype(str)
    assert set(tr.model) == set(LABELS)
    return tr


def load_pool_raw(columns=("id", "text", "model", "prompt_group")):
    """우리 풀 원본 (231,036행). 파일 행 번호를 orig 열로 붙입니다."""
    p = pd.read_parquet(POOL_PATH, columns=list(columns))
    p["orig"] = np.arange(len(p))
    return p


def stage1_pool(tr, raw=None, say=print):
    """노트북 데이터 셀 + deb_stage1_pool()과 같은 규칙. 반환 (stage1 DataFrame 230,950행, 18라벨·train 제외 231,036행 DataFrame, 뺀 86행 DataFrame)."""
    raw = load_pool_raw() if raw is None else raw
    p = raw[raw.model.isin(LABELS)].reset_index(drop=True)
    trn = set(tr.text.map(norm))
    p = p[~p.text.map(norm).isin(trn)].reset_index(drop=True)
    tail = p.prompt_group.fillna("").astype(str).str.split(":").str[-1]
    drop = tail.isin(set(tr.prompt_id.astype(str))).values
    s1 = p[~drop].reset_index(drop=True)
    say(f"우리 풀: 원본 {len(raw):,}행 -> 18라벨·train norm 제외 {len(p):,}행 -> 프롬프트 id 제외 {int(drop.sum())}행 -> Stage 1 {len(s1):,}행")
    assert len(raw) == N_POOL_RAW and len(s1) == N_STAGE1, (len(raw), len(s1))
    return s1, p, p[drop].reset_index(drop=True)


class LeakSpace:
    """audit_v14_public.py 113~123행(맞춤·프롬프트 중심)과 219~221행(sim_train_prompt, max_cos_train)과 같은 계산."""

    def __init__(self, tr, pool18_texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"[a-z]{3,}", sublinear_tf=True, min_df=2,
                                   dtype=np.float32)
        self.vec.fit(pd.concat([tr["text"], pd.Series(pool18_texts)]))
        self.Xt = self.vec.transform(tr["text"])
        pids = np.array(sorted(tr["prompt_id"].unique()))
        pidx = np.searchsorted(pids, tr["prompt_id"].values)
        sums = np.zeros((len(pids), self.Xt.shape[1]), dtype=np.float32)
        for i in range(0, self.Xt.shape[0], 300):
            np.add.at(sums, pidx[i:i + 300], self.Xt[i:i + 300].toarray())
        self.C = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-9)

    def score(self, texts, chunk=5000):
        texts = list(texts)
        sp_, mc = np.zeros(len(texts), np.float32), np.zeros(len(texts), np.float32)
        for i in range(0, len(texts), chunk):
            X = self.vec.transform(texts[i:i + chunk])
            sp_[i:i + chunk] = np.asarray(X @ self.C.T, dtype=np.float32).max(axis=1)
            mc[i:i + chunk] = (X @ self.Xt.T).toarray().max(axis=1)
        return sp_, mc


def build_arms(say=print, sample_ours=20000):
    """설계 3.2·3.3절 군 데이터. 반환 dict (arms.npz에 그대로 저장할 배열들 + 로그용 수). 멈춤 조건이면 res["stop"] = 이유."""
    assert md5(V5_PATH) == V5_MD5, "nlm_pool_v5 md5 다름"
    assert md5(POOL_PATH) == POOL_MD5, "우리 풀 md5 다름"
    tr = load_train()
    trn = set(tr.text.map(norm))
    s1, p18, drop86 = stage1_pool(tr, say=say)
    s1_norm = s1.text.map(norm)
    s1n = set(s1_norm)
    d86n = set(drop86.text.map(norm))

    v5 = pd.read_parquet(V5_PATH, columns=["text", "model", "prompt_key", "src"])
    v5["text"] = v5["text"].astype(str)
    v5["row"] = np.arange(len(v5))
    steps = [("0 원본", len(v5))]
    v5 = v5[v5.model.isin(LABELS)]
    steps.append(("1 18라벨 밖 제거", len(v5)))
    v5n = v5.text.map(norm)
    keep = ~v5n.isin(trn)
    v5, v5n = v5[keep], v5n[keep]
    steps.append(("2 train norm 같음 제거", len(v5)))
    keep = ~v5n.isin(d86n)
    v5, v5n = v5[keep], v5n[keep]
    steps.append(("3 프롬프트 id 86행과 norm 같음 제거", len(v5)))
    keep = ~v5n.duplicated(keep="first")
    v5, v5n = v5[keep], v5n[keep]
    steps.append(("4 norm 중복 제거", len(v5)))
    inpool = v5n.isin(s1n).values
    out_idx = np.where(~inpool)[0]
    say(f"5번 전: 우리 Stage 1 풀(norm)에 있는 행 {int(inpool.sum()):,}, 없는 행 {len(out_idx):,}")

    space = LeakSpace(tr, p18.text.tolist())
    say(f"누수 공간: TF-IDF 어휘 {len(space.vec.vocabulary_):,}개 (train {len(tr):,} + 우리 풀 {len(p18):,}행으로 맞춤), 프롬프트 중심 {space.C.shape[0]}개")
    sp_out, mc_out = space.score(v5.text.values[out_idx])
    leak = (sp_out >= TAU_PROMPT) | (mc_out >= TAU_MAXCOS)
    n_leak = int(leak.sum())
    frac = n_leak / max(1, len(out_idx))
    say(f"5번 누수 점검(우리 풀 밖 {len(out_idx):,}행): sim_train_prompt ≥ {TAU_PROMPT} {int((sp_out >= TAU_PROMPT).sum()):,}행, "
        f"max_cos_train ≥ {TAU_MAXCOS} {int((mc_out >= TAU_MAXCOS).sum()):,}행, 둘 중 하나 {n_leak:,}행 = {100 * frac:.2f}% (멈춤 기준 > {100 * STOP_FRAC:.0f}%)")
    # 우리 풀 표본 (보고만)
    rs = np.random.default_rng(0)
    samp = np.sort(rs.choice(len(s1), sample_ours, replace=False))
    sp_s, mc_s = space.score(s1.text.values[samp])
    say(f"우리 Stage 1 풀 표본 {sample_ours:,}행(default_rng(0)) 같은 문턱: sim_train_prompt ≥ {TAU_PROMPT} {int((sp_s >= TAU_PROMPT).sum()):,}행 "
        f"({100 * (sp_s >= TAU_PROMPT).mean():.2f}%), max_cos_train ≥ {TAU_MAXCOS} {int((mc_s >= TAU_MAXCOS).sum()):,}행 "
        f"({100 * (mc_s >= TAU_MAXCOS).mean():.2f}%), 둘 중 하나 {100 * ((sp_s >= TAU_PROMPT) | (mc_s >= TAU_MAXCOS)).mean():.2f}% (보고만)")
    keep = np.ones(len(v5), bool)
    keep[out_idx[leak]] = False
    v5k = v5[keep].reset_index(drop=True)
    steps.append(("5 누수 점검(우리 풀 밖만) 제거", len(v5k)))
    N = len(v5k)
    for nm, n in steps:
        say(f"  H49 단계 {nm}: {n:,}행")
    say(f"N = {N:,}")
    res = dict(N=N, steps=steps, n_out=len(out_idx), n_leak=n_leak, leak_frac=frac, space=space, tr=tr, s1=s1, p18=p18, v5k=v5k)
    if frac > STOP_FRAC:
        res["stop"] = f"3.2절 5번: 우리 풀 밖 행의 {100 * frac:.2f}% (> 5%)가 빠짐"
        return res
    if N > N_STAGE1:
        res["stop"] = f"N {N} > {N_STAGE1}"
        return res
    c_idx = np.sort(np.random.default_rng(C_SEED).choice(N_STAGE1, N, replace=False))
    h_inpool = v5k.text.map(norm).isin(s1n).values
    arrays = dict(
        N=np.int64(N),
        h49_row=v5k.row.values.astype(np.int64),            # nlm_pool_v5.parquet 파일 행 번호 (파일 순서)
        h49_y=v5k.model.map(L2I).values.astype(np.int16),
        h49_inpool=h_inpool,                                 # 우리 Stage 1 풀(norm)에 있는 행
        h49_src=v5k.src.astype(str).values.astype("U"),
        c_idx=c_idx.astype(np.int64),                        # 우리 Stage 1 풀(230,950행) 안의 위치
        c_orig=s1.orig.values[c_idx].astype(np.int64),       # ntl_open_pool.parquet 파일 행 번호
        c_y=s1.model.map(L2I).values[c_idx].astype(np.int16),
        h49_digest=np.array(text_digest(v5k.text.values)),
        c_digest=np.array(text_digest(s1.text.values[c_idx])),
        leak_out_row=v5.row.values[out_idx].astype(np.int64),  # 5번 대상(우리 풀 밖) 행 번호와 값
        leak_out_sim=sp_out, leak_out_maxcos=mc_out, leak_out_drop=leak,
        ours_sample_idx=samp.astype(np.int64), ours_sample_sim=sp_s, ours_sample_maxcos=mc_s,
        steps_name=np.array([s for s, _ in steps]), steps_n=np.array([n for _, n in steps], dtype=np.int64),
        v5_md5=np.array(V5_MD5), pool_md5=np.array(POOL_MD5),
    )
    res["arrays"] = arrays
    gc.collect()
    return res


def arm_frames(arms_path, tr=None, say=print):
    """arms.npz -> {"H49": DataFrame(text, model), "C": DataFrame(text, model)}. 텍스트는 원본 파일에서 다시 읽고 digest로 확인합니다."""
    z = np.load(arms_path)
    N = int(z["N"])
    tr = load_train() if tr is None else tr
    assert md5(V5_PATH) == str(z["v5_md5"]) and md5(POOL_PATH) == str(z["pool_md5"])
    v5 = pd.read_parquet(V5_PATH, columns=["text", "model"])
    h = v5.iloc[z["h49_row"]].reset_index(drop=True)
    h["text"] = h["text"].astype(str)
    assert (h.model.map(L2I).values == z["h49_y"]).all() and text_digest(h.text.values) == str(z["h49_digest"])
    s1, _, _ = stage1_pool(tr, say=say)
    c = s1.iloc[z["c_idx"]][["text", "model"]].reset_index(drop=True)
    assert (s1.orig.values[z["c_idx"]] == z["c_orig"]).all() and (c.model.map(L2I).values == z["c_y"]).all()
    assert text_digest(c.text.values) == str(z["c_digest"])
    assert len(h) == len(c) == N
    say(f"군 데이터 {arms_path}: N {N:,} | H49 digest {str(z['h49_digest'])[:12]}… | C digest {str(z['c_digest'])[:12]}… (원본 파일에서 다시 읽어 같음 확인)")
    return {"H49": h[["text", "model"]], "C": c}, N
