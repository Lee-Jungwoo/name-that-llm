"""v18-H5 공통 함수: Qwen3-Embedding-8B native 임베딩(동결) + 18라벨 머리.

학습 커널(kernel_emb), 서버 머리 학습(heads.py), 제출 커널 칸(h5_cell.py), CPU smoke가 같은 파일을 씁니다.
정의는 design.md 2장: 36층 전부 + 마지막 RMSNorm, 공식 지시문, 지문 383토큰에서 자름, 끝에 <|endoftext|>, 왼쪽 패딩, 마지막 토큰 풀링, L2.
"""
import hashlib
import math
import re
import time

import numpy as np

# 라벨 순서: 제출 커널 LABELS(ntl-v16-h7-s.py 194행) = analysis_v4/oof_v4.npz labels (정렬 순서 아님)
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
INSTRUCT = "Instruct: Identify which large language model wrote the following text.\nQuery:"
TEXT_LIM = 383          # 판독기 max_len 384 − 접두 1과 같은 지문 길이
EOS_ID = 151643         # Qwen3-Embedding tokenizer.json post_processor가 끝에 붙이는 <|endoftext|>
PAD_ID = 151643
POOL_N = 30000          # design 3.2
POOL_PER_LABEL, POOL_SEED = 2500, 42   # 예산 A 표본(v12-H6 K1, rows_md5 2641cee4…)
POOL_ROWS_MD5 = "2641cee4a21dfb5094a5f24c784e6b87"
CURVE_N = (0, 7500, 15000, 22500, 30000)  # design 5장 곡선 5점
HEAD_C = 1.0            # 결과 전 고정 (design 5장 뒤 덧붙임, result.md에 적음)
HEAD_MAX_ITER = 300


def rows_md5(texts):
    """v15-R10 r10_rows_md5와 같은 식: 지문 md5를 차례로 이은 문자열의 md5."""
    return hashlib.md5("".join(hashlib.md5(t.encode()).hexdigest() for t in texts).encode()).hexdigest()


# ---------- 데이터 ----------
def pool_budget_a(pool, train, labels):
    """name_that_llm_v12_H6 노트북 셀 10 + sample_pool + lora_stage1_pool(sample 모드)과 같은 순서로 예산 A 표본을 만듭니다.
    pool: text, model, match_weight, prompt_group 열을 가진 DataFrame(파일에서 읽은 그대로)."""
    pool = pool[pool.model.isin(labels)].reset_index(drop=True)
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    rng = np.random.default_rng(POOL_SEED)
    picks = []
    for _, g in pool.groupby("model"):
        w = g.match_weight.fillna(0).to_numpy(dtype=float)
        k = min(POOL_PER_LABEL, int((w > 0).sum()))
        picks.append(g.index.to_numpy()[rng.choice(len(g), k, replace=False, p=w / w.sum())])
    lp = pool.loc[np.concatenate(picks)].reset_index(drop=True)
    if "prompt_group" in lp.columns:
        tail = lp.prompt_group.fillna("").astype(str).str.split(":").str[-1]
        lp = lp[~tail.isin(set(train.prompt_id.astype(str))).values]
    return lp.reset_index(drop=True)


def strat_order(y, n, seed=POOL_SEED, k=None):
    """라벨 층화 무작위 순서로 n개 행 번호. 앞에서 몇 개를 잘라도 라벨 비율이 거의 같도록 라벨을 번갈아 섞습니다."""
    rng = np.random.default_rng(seed)
    k = k or int(y.max()) + 1
    per = [rng.permutation(np.flatnonzero(y == c)) for c in range(k)]
    keys, idx = [], []
    for c, p in enumerate(per):
        idx.append(p)
        keys.append((np.arange(len(p)) + rng.random(len(p))) / max(len(p), 1))  # 라벨 안 순위를 0~1로
    idx, keys = np.concatenate(idx), np.concatenate(keys)
    return idx[np.argsort(keys, kind="stable")][:n]


# ---------- 토큰화 ----------
def tokenize(tok, texts):
    """id 목록(int32 배열). 지시문 + 지문(383토큰에서 자름) + EOS. 지시문과 지문을 따로 토큰화해 이어 붙입니다(train·test 같은 식)."""
    pre = tok(INSTRUCT, add_special_tokens=False)["input_ids"]
    out, n_trunc = [], 0
    for i in range(0, len(texts), 2000):
        for ids in tok(list(texts[i:i + 2000]), add_special_tokens=False)["input_ids"]:
            n_trunc += len(ids) > TEXT_LIM
            out.append(np.asarray(pre + ids[:TEXT_LIM] + [EOS_ID], dtype=np.int32))
    return out, n_trunc


def tok_hash(ids_list):
    h = hashlib.md5()
    for a in ids_list:
        h.update(np.asarray(a, dtype=np.int32).tobytes() + b";")
    return h.hexdigest()


def batches(ids_list, max_tokens=8 * 420, max_rows=16):
    """길이순 배치(행 번호 목록). 배치 토큰 수(행 수 × 가장 긴 길이) ≤ max_tokens."""
    order = np.argsort([len(a) for a in ids_list], kind="stable")[::-1]
    out, cur, width = [], [], 0
    for i in order:
        w = max(width, len(ids_list[i]))
        if cur and (w * (len(cur) + 1) > max_tokens or len(cur) >= max_rows):
            out.append(cur)
            cur, w = [], len(ids_list[i])
        cur.append(int(i))
        width = w
    if cur:
        out.append(cur)
    return out


def collate_left(ids_list, idx):
    """왼쪽 패딩: 마지막 자리가 늘 EOS(마지막 토큰 풀링 자리)."""
    import torch
    seqs = [ids_list[i] for i in idx]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, width - len(s):] = torch.as_tensor(s, dtype=torch.long)
        mask[r, width - len(s):] = 1
    return ids, mask


# ---------- 임베딩 ----------
class MaxAbs:
    """층별 최대 |h| 기록(fp16 넘침 점검 G1)."""
    def __init__(self, model):
        self.v, self.hooks = {}, []
        for j, layer in enumerate(model.layers):
            self.hooks.append(layer.register_forward_hook(self._mk(j)))

    def _mk(self, j):
        def f(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            a = float(h.detach().float().abs().max())
            self.v[j] = max(self.v.get(j, 0.0), a if math.isfinite(a) else float("inf"))
        return f

    def remove(self):
        for h in self.hooks:
            h.remove()


def first_device(model):
    return next(model.parameters()).device


def embed(model, ids_list, rows=None, max_tokens=8 * 420, deadline=None, log=print, every=500):
    """rows(행 번호, 기본 전체)의 L2 정규화 임베딩 (len(rows), hidden) float32. deadline(time.time() 기준)을 넘으면
    그때까지 끝낸 배치만 돌려줍니다(done 마스크). 모델은 Qwen3Model(AutoModel) — last_hidden_state에 마지막 RMSNorm이 들어 있음."""
    import torch
    rows = np.arange(len(ids_list)) if rows is None else np.asarray(rows)
    sub = [ids_list[i] for i in rows]
    H = model.config.hidden_size
    out = np.zeros((len(rows), H), dtype=np.float32)
    done = np.zeros(len(rows), dtype=bool)
    dev = first_device(model)
    t0, n = time.time(), 0
    with torch.inference_mode():
        for b in batches(sub, max_tokens=max_tokens):
            if deadline is not None and time.time() > deadline:
                log(f"[H5] 시간 규칙: {n:,}/{len(rows):,}행에서 멈춤")
                break
            ids, mask = collate_left(sub, b)
            h = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).last_hidden_state[:, -1, :].float()
            h = torch.nn.functional.normalize(h, p=2, dim=-1)
            out[b] = h.cpu().numpy()
            done[b] = True
            n_old, n = n, n + len(b)
            if n // every != n_old // every:
                log(f"[H5] 임베딩 {n:,}/{len(rows):,}행 {(time.time() - t0) / max(n, 1):.3f}초/행")
    return out, done


# ---------- 머리 ----------
def fit_head(X, y, w=None, k=18, C=HEAD_C, max_iter=HEAD_MAX_ITER):
    """표준화 + 다항 로지스틱 회귀(라벨 균형 가중). 돌려줌: dict(mu, sd, W (k,d), b (k,))."""
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    cnt = np.bincount(y, minlength=k).astype(float)
    sw = (len(y) / (cnt > 0).sum() / np.maximum(cnt, 1))[y]
    if w is not None:
        sw = sw * w
    m = LogisticRegression(C=C, max_iter=max_iter, tol=1e-4)
    m.fit((X - mu) / sd, y, sample_weight=sw)
    W = np.zeros((k, X.shape[1]), dtype=np.float32)
    b = np.full(k, -30.0, dtype=np.float32)
    W[m.classes_], b[m.classes_] = m.coef_, m.intercept_
    return dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), W=W, b=b)


def head_logprob(hd, X):
    z = ((X - hd["mu"]) / hd["sd"]) @ hd["W"].T + hd["b"]
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def oof_heads(Xtr, ytr, fold, Xp=None, yp=None, k=18, C=HEAD_C, max_iter=HEAD_MAX_ITER, log=print):
    """fold마다 (fold 밖 train + 풀) 머리 → OOF 로그 확률 (n,18)과 fold 머리 목록."""
    oof = np.full((len(ytr), k), np.nan, dtype=np.float32)
    heads = []
    for f in sorted(set(fold.tolist())):
        tr, va = fold != f, fold == f
        X = Xtr[tr] if Xp is None or len(Xp) == 0 else np.vstack([Xtr[tr], Xp])
        y = ytr[tr] if Xp is None or len(Xp) == 0 else np.concatenate([ytr[tr], yp])
        t = time.time()
        hd = fit_head(X, y, k=k, C=C, max_iter=max_iter)
        oof[va] = head_logprob(hd, Xtr[va])
        heads.append(hd)
        log(f"[H5] fold {f}: 학습 {len(y):,}행, 검증 {int(va.sum())}행 BA {bal_acc(ytr[va], oof[va].argmax(1), k):.4f} ({time.time() - t:.0f}초)")
    return oof, heads


def bal_acc(y, p, k=18):
    r = [np.mean(p[y == c] == c) for c in range(k) if (y == c).any()]
    return float(np.mean(r))


def stack_heads(heads):
    return {key: np.stack([h[key] for h in heads]) for key in ("mu", "sd", "W", "b")}


def heads_logprob(H, X):
    """fold 머리 여럿의 로그 확률 평균(확률 평균 아님, 판독기 fold 평균과 같은 로그 공간) → 다시 정규화."""
    zs = [head_logprob({k: H[k][i] for k in ("mu", "sd", "W", "b")}, X) for i in range(len(H["W"]))]
    z = np.mean(zs, 0)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


# ---------- 제출 커널 시간 규칙 (design 3.3) ----------
def h5_should_run(elapsed_h, n_test, s_per_row=0.30, load_h=0.10, limit_h=8.5, margin_h=0.5, factor=1.5):
    need = factor * (load_h + n_test * s_per_row / 3600) + margin_h
    return elapsed_h + need <= limit_h, need
