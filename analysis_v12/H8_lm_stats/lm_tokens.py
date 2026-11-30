"""실험 12-H8 GPU 스크립트 (design.md 3.1·3.2, 재현 점검 R2): 동결한 Qwen3-4B-Base로 train 지문의 토큰별 값을 잽니다.

입력 = [<|endoftext|>] + tok(text, add_special_tokens=False)[:512]. 텍스트 토큰 x_1 … x_n마다(위치 t−1의 logits로 x_t를 예측)
logits를 float32로 바꾼 뒤 전체 어휘 log_softmax에서
  lp = log p(x_t), H = −Σ p log p, V = Σ p (log p)² − H² (= Σ p (log p + H)², 중심화한 식으로 계산), r = 1 + #{v: logit_v > logit_x}, m = max p,
  ws = x_t를 단독 decode한 문자열의 첫 글자가 공백류(str.isspace)인지.
배치: 길이로 정렬해 토큰 예산 안에서 묶고 오른쪽 패딩 + attention mask. 패딩 위치는 버립니다.
float32 변환은 지문 하나씩(어휘 151,936이라 배치 전체를 한꺼번에 바꾸면 큼) 합니다.
R2(시작할 때): train 앞 20개 지문을 본 계산과 같은 배치 함수(토큰 예산으로 묶은 패딩 섞인 배치)로 이 계산을 돌린 mean lp(모든 텍스트 토큰)와
  model(input_ids, labels=input_ids)의 −loss(지문 하나씩, 패딩 없음)를 비교. 기준 ≤ 2e-3 (fp16).
저장(npz): ids, offsets(지문별 시작, 길이 n+1), lp, H, V, r, m, ws, n_tok, trunc, model_sha, dtype (+ 시간·VRAM 등 기록용 값).
끝 표시 '### H8 LM 토큰 끝' / 실패 '### H8 LM 토큰 실패'.

사용: python lm_tokens.py --model <폴더 또는 HF id Qwen/Qwen3-4B-Base> --csv <train.csv> --out <lm_tokens_train.npz>
      [--dtype fp16|fp32] [--device cuda|cpu] [--limit N] [--batch-tokens 4096] [--r2-n 20]
      환경 변수 NTL_STOP_AT(유닉스 시각)을 넘으면 실패로 멈춥니다.
함수 token_values()·ws_table()는 unit_tokens.py(R3)가 import해서 naive 루프와 비교합니다.
"""
import argparse
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

DONE, FAIL = "### H8 LM 토큰 끝", "### H8 LM 토큰 실패"
MAX_TEXT_TOK = 512
SKIP = 8          # 통계에서 버리는 앞 텍스트 토큰 수 (h8lib.lm_feats와 같음; 여기서는 t ≥ 9 토큰 수 최솟값 기록용)
R2_TOL = 2e-3
T0 = time.time()


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 계산 함수 (R3가 naive 루프와 비교)
@torch.no_grad()
def token_values(logits_row, targets):
    """logits_row: (n, V) 한 지문의 위치 0..n−1 logits (위치 j가 targets[j]를 예측). targets: (n,) long.
    float32로 바꿔 전체 어휘 log_softmax. 반환 dict of numpy: lp, H, V (float32), r (int32), m (float32)."""
    lg = logits_row.float()
    ls = torch.log_softmax(lg, dim=-1)
    p = ls.exp()
    tgt = targets.view(-1, 1)
    lp = ls.gather(1, tgt).squeeze(1)
    H = -(p * ls).sum(1)
    # V = Σ p (log p)² − H² 와 같은 양을 중심화한 식으로 계산(float32에서 빼기로 자릿수를 잃지 않게): Σ p (log p + H)²
    V = (p * (ls + H.unsqueeze(1)) ** 2).sum(1)
    r = 1 + (lg > lg.gather(1, tgt)).sum(1)
    m = ls.max(1).values.exp()
    out = dict(lp=lp, H=H, V=V, r=r, m=m)
    return {k: (v.cpu().numpy().astype(np.int32) if k == "r" else v.cpu().numpy().astype(np.float32)) for k, v in out.items()}


@torch.no_grad()
def batch_values(model, seqs, pad_id, device):
    """seqs: 입력 토큰 목록(각 [eot] + 텍스트 토큰). 오른쪽 패딩 한 배치 순전파 뒤 지문마다 token_values.
    반환: 지문별 dict 목록(길이 n = len(seq) − 1)."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
    ids, att = ids.to(device), att.to(device)
    logits = model(input_ids=ids, attention_mask=att).logits      # (B, L, V), 모델 dtype
    res = []
    for i, s in enumerate(seqs):
        n = len(s) - 1
        res.append(token_values(logits[i, :n], ids[i, 1:n + 1]))
    del logits
    return res


def ws_table(tok, ids_used):
    """토큰 id → 단독 decode 문자열의 첫 글자가 공백류인지."""
    return {int(t): (lambda s: len(s) > 0 and s[0].isspace())(tok.decode([int(t)])) for t in ids_used}


def make_batches(lengths, budget):
    """길이 오름차순으로 정렬해 (배치 크기 × 최대 길이) ≤ budget 안에서 묶음. 반환: 행 번호 배열 목록."""
    order = np.argsort(lengths, kind="stable")
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > budget:
            batches.append(np.array(cur))
            cur = []
        cur.append(int(i))
    if cur:
        batches.append(np.array(cur))
    return batches


# ---------------------------------------------------------------- 실행
def resolve_model(spec):
    """폴더면 그대로, 아니면 HF에서 받음(snapshot_download). 반환: (폴더, 커밋 sha 또는 설명)."""
    p = Path(spec)
    if p.is_dir():
        sha = p.name if p.parent.name == "snapshots" else "local:" + str(p)
        return p, sha
    from huggingface_hub import snapshot_download
    t = time.time()
    d = Path(snapshot_download(spec, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "merges.txt", "vocab.json"]))
    log(f"  HF {spec} 받음: {d} ({time.time() - t:.0f}초)")
    return d, d.name


def file_digest(folder):
    """가중치 파일 이름·크기 목록의 md5 (기록용, 내용 해시는 시간이 걸려 생략)."""
    items = sorted((f.name, f.stat().st_size) for f in Path(folder).glob("*.safetensors"))
    return hashlib.md5(repr(items).encode()).hexdigest(), items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help="앞 N개 지문만 (점검용)")
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--r2-n", type=int, default=20)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max-text-tok", type=int, default=MAX_TEXT_TOK, help="텍스트 토큰 최대 수 (설계 512, CPU 점검만 줄임)")
    args = ap.parse_args()

    import pandas as pd
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    stop_at = float(os.environ.get("NTL_STOP_AT", "0") or 0)
    dev = torch.device(args.device)
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    log(f"== 0. 환경 {el()}")
    log(f"  torch {torch.__version__}, transformers {transformers.__version__}, numpy {np.__version__}, 장치 {dev}"
        + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "")
        + f" | dtype {args.dtype} | attn {args.attn} | 토큰 예산 {args.batch_tokens} | NTL_STOP_AT {int(stop_at) if stop_at else '-'}")

    mdir, sha = resolve_model(args.model)
    dig, files = file_digest(mdir)
    log(f"  모델 폴더 {mdir} | sha {sha} | safetensors {len(files)}개 {sum(s for _, s in files) / 1e9:.2f}GB (이름·크기 md5 {dig})")
    tok = AutoTokenizer.from_pretrained(mdir)
    t = time.time()
    tv = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    dkw = {"dtype": dtype} if tv >= (4, 56) else {"torch_dtype": dtype}   # 4.56 전에는 torch_dtype
    model = AutoModelForCausalLM.from_pretrained(mdir, attn_implementation=args.attn, **dkw).to(dev).eval()
    assert next(model.parameters()).dtype == dtype, next(model.parameters()).dtype
    cfg = model.config
    log(f"  모델 {cfg.model_type} {type(model).__name__}, 층 {cfg.num_hidden_layers}, hidden {cfg.hidden_size}, vocab {cfg.vocab_size}, "
        f"파라미터 {sum(p.numel() for p in model.parameters()) / 1e9:.3f}B, 올리기 {time.time() - t:.0f}초 {el()}")
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    assert isinstance(eot, int) and eot >= 0, eot
    log(f"  첫 토큰 <|endoftext|> id {eot} (패딩 id도 같음, attention mask로 가림)")

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.iloc[:args.limit]
    N = len(df)
    text_ids = [tok(s, add_special_tokens=False)["input_ids"] for s in df.text.tolist()]
    mt = args.max_text_tok
    trunc = np.array([len(x) > mt for x in text_ids])
    seqs = [[eot] + x[:mt] for x in text_ids]
    n_tok = np.array([len(s) - 1 for s in seqs], dtype=np.int32)
    log(f"  입력 {args.csv}: 지문 {N}개 | 텍스트 토큰 합 {int(n_tok.sum())}, 평균 {n_tok.mean():.1f}, 최소 {n_tok.min()}, 최대 {n_tok.max()} | "
        f"잘린 지문(텍스트 토큰 > {mt}) {int(trunc.sum())}개 | t ≥ {SKIP + 1} 토큰 수 최솟값 {int(n_tok.min()) - SKIP}")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------ R2
    log(f"\n== 1. 재현 점검 R2 (앞 {min(args.r2_n, N)}개 지문) {el()}")
    k = min(args.r2_n, N)
    r2_vals = [None] * k
    rb = make_batches(np.array([len(s) for s in seqs[:k]]), args.batch_tokens)
    for b in rb:
        for i, v in zip(b, batch_values(model, [seqs[i] for i in b], eot, dev)):
            r2_vals[i] = v
    log(f"  R2 배치 {len(rb)}개 (크기 {[len(b) for b in rb]}, 오른쪽 패딩 섞임)")
    r2 = []
    with torch.no_grad():
        for i in range(k):
            x = torch.tensor([seqs[i]], dtype=torch.long, device=dev)
            loss = float(model(input_ids=x, labels=x).loss)
            mine = float(np.mean(r2_vals[i]["lp"].astype(np.float64)))
            r2.append(abs(mine - (-loss)))
            if i < 3 or abs(mine + loss) > R2_TOL:
                log(f"  지문 {i} (토큰 {n_tok[i]}): mean lp {mine:.6f} vs −loss {-loss:.6f}, 차이 {abs(mine + loss):.2e}")
    r2max = float(max(r2))
    ok2 = r2max <= R2_TOL
    log(f"  R2 mean lp(한 배치, 패딩 섞임) vs model(labels=)의 −loss(지문 하나씩): {k}개 지문 최대 절대 차이 {r2max:.3e}, "
        f"평균 {np.mean(r2):.3e} (기준 ≤ {R2_TOL:g}) -> {'맞음' if ok2 else '틀림'}")
    if not ok2:
        log(f"{FAIL}: R2 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 본 계산
    log(f"\n== 2. 토큰 값 계산 {el()}")
    lengths = np.array([len(s) for s in seqs])
    batches = make_batches(lengths, args.batch_tokens)
    log(f"  배치 {len(batches)}개 (크기 최소 {min(map(len, batches))}, 최대 {max(map(len, batches))})")
    vals = [None] * N
    t_fwd = time.time()
    for bi, b in enumerate(batches):
        if stop_at and time.time() > stop_at:
            log(f"{FAIL}: NTL_STOP_AT을 넘음 (배치 {bi}/{len(batches)})")
            sys.exit(3)
        res = batch_values(model, [seqs[i] for i in b], eot, dev)
        for i, v in zip(b, res):
            vals[i] = v
        if bi % max(1, len(batches) // 10) == 0 or bi == len(batches) - 1:
            log(f"  배치 {bi + 1}/{len(batches)} (지문 {len(b)}개, 길이 {lengths[b].max()}) {el()}"
                + (f" | VRAM 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if dev.type == "cuda" else ""))
    t_fwd = time.time() - t_fwd
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
    # R2 지문의 본 계산 값이 R2 배치 값과 같은지 (배치 구성만 다름, 기록용)
    d_r2 = max(float(np.abs(vals[i]["lp"] - r2_vals[i]["lp"]).max()) for i in range(k))
    log(f"  순전파+계산 {t_fwd:.0f}초 | 최대 VRAM {peak:.2f}GiB | R2 지문 {k}개에서 본 계산 lp − R2 배치 lp 최대 절대 차이 {d_r2:.3e} (기록용)")

    # ------------------------------------------------------------ 모으기와 저장
    offsets = np.zeros(N + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(n_tok)
    cat = {k_: np.concatenate([v[k_] for v in vals]) for k_ in ("lp", "H", "V", "r", "m")}
    assert len(cat["lp"]) == offsets[-1]
    tgt = np.concatenate([np.array(s[1:], dtype=np.int64) for s in seqs])
    wst = ws_table(tok, np.unique(tgt))
    ws = np.array([wst[int(t_)] for t_ in tgt], dtype=bool)
    fin = {k_: bool(np.isfinite(v).all()) for k_, v in cat.items()}
    log(f"  토큰 {len(tgt)}개 | 단어 시작(ws) 비율 {ws.mean():.3f} | 유한값: {fin}")
    log(f"  토큰 평균: lp {cat['lp'].mean():.4f}, H {cat['H'].mean():.4f}, V {cat['V'].mean():.4f}, r=1 비율 {(cat['r'] == 1).mean():.4f}, "
        f"m {cat['m'].mean():.4f} | V 최솟값 {cat['V'].min():.3e} (음수면 float32 반올림)")
    if not all(fin.values()):
        log(f"{FAIL}: 유한하지 않은 값이 있음 (fp16 넘침 추정)")
        sys.exit(2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=df.id.values.astype(str), offsets=offsets, lp=cat["lp"], H=cat["H"], V=cat["V"], r=cat["r"],
                        m=cat["m"], ws=ws, tok=tgt.astype(np.int32), n_tok=n_tok, trunc=trunc, model_sha=np.array(sha),
                        dtype=np.array(args.dtype), r2_max=np.array(r2max), fwd_sec=np.array(t_fwd), peak_vram_gib=np.array(peak),
                        weights_digest=np.array(dig))
    log(f"  저장 {out} ({out.stat().st_size / 1e6:.1f}MB), 키 ids offsets lp H V r m ws tok n_tok trunc model_sha dtype r2_max fwd_sec "
        f"peak_vram_gib weights_digest")
    log(f"\n요약: 모델 sha {sha} | 지문 {N}개, 텍스트 토큰 {int(n_tok.sum())}개 | 잘린 지문 {int(trunc.sum())}개 | "
        f"t ≥ {SKIP + 1} 토큰 수 최솟값 {int(n_tok.min()) - SKIP} | R2 최대 차이 {r2max:.3e} | 순전파 {t_fwd:.0f}초 | 최대 VRAM {peak:.2f}GiB")
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
