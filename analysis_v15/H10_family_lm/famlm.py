"""실험 v15-H10 커널 본체 (design.md 2.4·3장). 동결한 가문 공식 모델로 지문 앞 256토큰의 토큰별 값을 잽니다.

make_h10_kernel.py가 이 파일 원문을 노트북 셀에 넣습니다. 서버 CPU smoke(smoke_cpu.py)도 같은 원문을 exec합니다.
토큰 값 식(token_values)과 배치(make_batches)는 analysis_v12/H8_lm_stats/lm_tokens.py 원문 그대로입니다.

입력 = 앞 토큰 + tok(text, add_special_tokens=False)[:256]. 텍스트 토큰마다 lp, H, V, r, m, ws.
행 순서: OOF(train.csv 2,699행) → 대리 B(H41 2,700 + R7 새 3,595). 모델마다 이 순서로 계산합니다.
시간 규칙: 모델 단계는 경과 + 예상 ≤ STOP_START_H일 때만 시작, 배치 사이 경과 > STOP_HARD_H면 남은 행을 비워 두고 저장.
끝 표시 '== H10 DONE ==' / 실패 '== H10 FAIL =='.
"""
import gc
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

H10 = dict(
    N_TEXT=256, BUDGET=4096, R2_N=20, R2_TOL={"fp16": 2e-3, "bf16": 2e-2, "mxfp4": 2e-2, "fp32": 2e-3},
    STOP_START_H=2.80, STOP_HARD_H=2.85,
    MODELS=[
        dict(name="qwen3_8b", family="qwen", src="kaggle", kaggle_glob="/kaggle/input/**/8b-base/**/config.json",
             hf="Qwen/Qwen3-8B-Base", rev="49e3418fbbbca6ecbdf9608b4d22e5a407081db4", dtype="fp16", attn="sdpa", params_b=8.19),
        dict(name="glm4_9b", family="glm", src="hf", hf="zai-org/GLM-4-9B-0414", rev="645b8482494e31b6b752272bf7f7f273ef0f3caf",
             dtype="fp16", fallback="bf16", attn="sdpa", params_b=9.40),
        dict(name="gptoss_20b", family="gpt", src="hf", hf="openai/gpt-oss-20b", rev="6cee5e81ee83917806bbde320786a8fb61efebee",
             dtype="mxfp4", attn="eager", params_b=8.0, need_mxfp4=True),   # params_b: 시간 예상용 (MoE 활성 3.6B지만 T4 bf16·eager라 8B로 어림)
    ],
    HF_PATTERNS=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"],
    HF_IGNORE=["original/*", "metal/*", "*.bin", "*.pth", "*.gguf"],
    MAX_MEMORY={0: "11GiB", 1: "13GiB"},
)
DONE, FAIL = "== H10 DONE ==", "== H10 FAIL =="
T0 = time.time()
REPORT = dict(models={}, notes=[], env={})


def el_h():
    return (time.time() - T0) / 3600


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}분]", *a, flush=True)


# ---------------------------------------------------------------- 토큰 값 (lm_tokens.py 원문)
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
    V = (p * (ls + H.unsqueeze(1)) ** 2).sum(1)
    r = 1 + (lg > lg.gather(1, tgt)).sum(1)
    m = ls.max(1).values.exp()
    out = dict(lp=lp, H=H, V=V, r=r, m=m)
    return {k: (v.cpu().numpy().astype(np.int32) if k == "r" else v.cpu().numpy().astype(np.float32)) for k, v in out.items()}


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


@torch.no_grad()
def batch_values(model, seqs, pad_id, dev_in):
    """오른쪽 패딩 한 배치 순전파 뒤 지문마다 token_values (lm_tokens.py batch_values, 입력 장치만 모델 첫 장치로)."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
    ids, att = ids.to(dev_in), att.to(dev_in)
    logits = model(input_ids=ids, attention_mask=att).logits
    tg = ids.to(logits.device)
    res = []
    for i, s in enumerate(seqs):
        n = len(s) - 1
        res.append(token_values(logits[i, :n], tg[i, 1:n + 1]))
    del logits
    return res


def ws_table(tok, ids_used):
    return {int(t): (lambda s: len(s) > 0 and s[0].isspace())(tok.decode([int(t)])) for t in ids_used}


def prefix_ids(tok):
    """design.md 2.4: add_special_tokens 앞 토큰 → bos → <|endoftext|> → eos."""
    p = tok("", add_special_tokens=True)["input_ids"]
    if p:
        return list(p), "add_special_tokens"
    if tok.bos_token_id is not None:
        return [int(tok.bos_token_id)], f"bos {tok.bos_token}"
    e = tok.convert_tokens_to_ids("<|endoftext|>")
    if isinstance(e, int) and e >= 0 and e != tok.unk_token_id:
        return [int(e)], "<|endoftext|>"
    return [int(tok.eos_token_id)], f"eos {tok.eos_token}"


# ---------------------------------------------------------------- 받기와 sha256
def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_sha(folder, manifest_files):
    """폴더의 safetensors마다 sha256 계산 → HF 목록과 비교. 반환 dict(파일 → (계산, 기대, 같음))."""
    out = {}
    for f in sorted(Path(folder).glob("*.safetensors")):
        got = sha256_file(f)
        exp = (manifest_files.get(f.name) or {}).get("sha256")
        out[f.name] = dict(got=got, exp=exp, same=bool(exp is not None and got == exp), size=f.stat().st_size)
    return out


class Fetch(threading.Thread):
    """HF snapshot_download(revision 고정) + sha256 대조를 백그라운드로."""

    def __init__(self, spec, root, manifest):
        super().__init__(daemon=True)
        self.spec, self.root, self.manifest = spec, root, manifest
        self.dir, self.err, self.sha, self.secs = None, None, None, None

    def run(self):
        t = time.time()
        try:
            from huggingface_hub import snapshot_download
            d = snapshot_download(self.spec["hf"], revision=self.spec["rev"], allow_patterns=H10["HF_PATTERNS"],
                                  ignore_patterns=H10["HF_IGNORE"], local_dir=str(Path(self.root) / self.spec["name"]))
            self.dir = d
            self.sha = verify_sha(d, (self.manifest.get(self.spec["hf"]) or {}).get("files", {}))
        except BaseException as e:  # noqa: BLE001
            self.err = f"{type(e).__name__}: {str(e)[:300]}"
        self.secs = time.time() - t


# ---------------------------------------------------------------- 모델 하나
def load_model(spec, mdir, dtype_name):
    import transformers
    from transformers import AutoModelForCausalLM
    kw = dict(attn_implementation=spec["attn"])
    if dtype_name == "mxfp4":
        kw["dtype"] = "auto"
    else:
        kw["dtype"] = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        kw.update(device_map="auto", max_memory={i: H10["MAX_MEMORY"].get(i, "13GiB") for i in range(n)})
    model = AutoModelForCausalLM.from_pretrained(mdir, **kw).eval()
    devs = sorted({str(p.device) for p in model.parameters()})
    qc = getattr(model.config, "quantization_config", None)
    qtypes = sorted({type(m).__name__ for m in model.modules() if "mxfp4" in type(m).__name__.lower() or "Mxfp4" in type(m).__name__})
    info = dict(cls=type(model).__name__, model_type=model.config.model_type, layers=getattr(model.config, "num_hidden_layers", None),
                vocab=getattr(model.config, "vocab_size", None), params_b=round(sum(p.numel() for p in model.parameters()) / 1e9, 3),
                devices=devs, quant=str(qc)[:200] if qc is not None else None, mxfp4_modules=qtypes,
                param_dtypes=sorted({str(p.dtype) for p in model.parameters()}), transformers=transformers.__version__,
                hf_device_map=sorted(set(map(str, getattr(model, "hf_device_map", {}).values()))))
    return model, info


def run_model(spec, mdir, texts, ids, out, manifest_note, smoke=False):
    """한 모델: 올리기 → R2 → 행 순서대로 계산(시간 규칙) → 저장. 반환 기록 dict."""
    from transformers import AutoTokenizer
    rec = dict(name=spec["name"], family=spec["family"], dir=str(mdir), start_h=el_h(), sha=manifest_note)
    tok = AutoTokenizer.from_pretrained(mdir)
    pre, pre_how = prefix_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else pre[0]
    text_ids = [tok(s, add_special_tokens=False)["input_ids"] for s in texts]
    N = len(texts)
    trunc = np.array([len(x) > H10["N_TEXT"] for x in text_ids])
    seqs = [pre + x[:H10["N_TEXT"]] for x in text_ids]
    n_tok = np.array([len(s) - len(pre) for s in seqs], dtype=np.int32)
    rec.update(prefix=pre, prefix_how=pre_how, prefix_str=tok.decode(pre), pad=int(pad), rows=N, tokens=int(n_tok.sum()),
               tok_mean=float(n_tok.mean()), tok_min=int(n_tok.min()), truncated=int(trunc.sum()))
    log(f"[{spec['name']}] 토크나이저 {type(tok).__name__} | 앞 토큰 {pre} ({pre_how}, {tok.decode(pre)!r}) | 패딩 {pad} | 행 {N} | "
        f"텍스트 토큰 합 {int(n_tok.sum())} 평균 {n_tok.mean():.1f} 최소 {n_tok.min()} | 잘림 {int(trunc.sum())}")
    dtype_try = [spec["dtype"]] + ([spec["fallback"]] if spec.get("fallback") else [])
    model = None
    for dn in dtype_try:
        t = time.time()
        model, info = load_model(spec, mdir, dn)
        rec.update(load_s=time.time() - t, dtype=dn, model=info)
        log(f"[{spec['name']}] 올림 {rec['load_s']:.0f}초 dtype {dn} | {info}")
        if spec.get("need_mxfp4") and not smoke:
            if not info["mxfp4_modules"] or any(not d.startswith("cuda") for d in info["devices"]):
                rec["skip"] = f"MXFP4로 GPU에 다 안 올라감 (mxfp4 모듈 {info['mxfp4_modules']}, 장치 {info['devices']})"
                log(f"[{spec['name']}] 건너뜀: {rec['skip']}")
                del model
                gc.collect()
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                return rec
        dev_in = model.get_input_embeddings().weight.device
        # R2
        k = min(H10["R2_N"], N)
        r2v = [None] * k
        for b in make_batches(np.array([len(s) for s in seqs[:k]]), H10["BUDGET"]):
            for i, v in zip(b, batch_values(model, [seqs[i] for i in b], pad, dev_in)):
                r2v[i] = v
        diffs = []
        with torch.no_grad():
            for i in range(k):
                x = torch.tensor([seqs[i]], dtype=torch.long, device=dev_in)
                lg = model(input_ids=x).logits[0, :-1].float()
                ls = torch.log_softmax(lg, -1).gather(1, x[0, 1:].to(lg.device).view(-1, 1)).squeeze(1)
                ref = float(ls[len(pre) - 1:].mean())   # 텍스트 토큰만 (앞 토큰이 여럿이면 그 사이 예측은 뺌)
                mine = float(np.mean(r2v[i]["lp"][len(pre) - 1:].astype(np.float64)))
                diffs.append(abs(mine - ref))
        fin = all(np.isfinite(v[k_]).all() for v in r2v for k_ in ("lp", "H", "V", "m"))
        tol = H10["R2_TOL"][dn]
        rec.update(r2_max=float(max(diffs)), r2_mean=float(np.mean(diffs)), r2_finite=bool(fin), r2_tol=tol)
        log(f"[{spec['name']}] R2 {k}개: 배치(패딩 섞임) mean lp vs 지문 하나씩 순전파, 최대 차이 {max(diffs):.3e} (기준 ≤ {tol:g}) | 유한값 {fin}")
        if fin and max(diffs) <= tol:
            break
        rec.setdefault("r2_fail", []).append(dict(dtype=dn, r2_max=float(max(diffs)), finite=bool(fin)))
        del model
        model = None
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if model is None:
        rec["skip"] = f"R2 실패 {rec.get('r2_fail')}"
        log(f"[{spec['name']}] 건너뜀: {rec['skip']}")
        return rec
    # 본 계산: OOF 행 덩어리 → 대리 행 덩어리 (덩어리 안에서 길이 순 배치)
    vals = [None] * N
    parts = [np.arange(0, min(N, rec_n_oof(N))), np.arange(min(N, rec_n_oof(N)), N)]
    t_fwd, stopped, nb_done = time.time(), False, 0
    for pi, rows in enumerate(parts):
        if not len(rows):
            continue
        bs = make_batches(np.array([len(seqs[i]) for i in rows]), H10["BUDGET"])
        for bi, b in enumerate(bs):
            if el_h() > H10["STOP_HARD_H"]:
                stopped = True
                break
            rr = rows[b]
            for i, v in zip(rr, batch_values(model, [seqs[i] for i in rr], pad, dev_in)):
                vals[i] = v
            nb_done += 1
            if bi % max(1, len(bs) // 5) == 0 or bi == len(bs) - 1:
                log(f"[{spec['name']}] 부분 {pi} 배치 {bi + 1}/{len(bs)} (지문 {len(rr)}, 길이 {max(len(seqs[i]) for i in rr)}) 경과 {el_h():.2f}시간"
                    + (f" | VRAM 최대 {[round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in range(torch.cuda.device_count())]}GiB"
                       if torch.cuda.is_available() else ""))
        if stopped:
            break
    t_fwd = time.time() - t_fwd
    done = np.array([v is not None for v in vals])
    rec.update(fwd_s=t_fwd, rows_done=int(done.sum()), stopped=stopped, s_per_row=t_fwd / max(int(done.sum()), 1),
               s_per_tok=t_fwd / max(int(n_tok[done].sum()), 1))
    log(f"[{spec['name']}] 계산 {t_fwd:.0f}초 | 끝낸 행 {int(done.sum())}/{N} | {rec['s_per_row']:.4f}초/행 | 시간 규칙으로 멈춤 {stopped}")
    # 저장
    nt = np.where(done, n_tok, 0).astype(np.int64)
    offsets = np.zeros(N + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(nt)
    cat = {k_: (np.concatenate([vals[i][k_] for i in range(N) if done[i]]) if done.any() else np.zeros(0)) for k_ in ("lp", "H", "V", "r", "m")}
    # 앞 토큰이 여럿이면 처음 len(pre)−1개 값은 앞 토큰 사이 예측이라 빼고 텍스트 토큰만 남김
    if len(pre) > 1:
        keep = np.concatenate([np.r_[np.zeros(len(pre) - 1, bool), np.ones(n_tok[i], bool)] for i in range(N) if done[i]]) if done.any() else np.zeros(0, bool)
        cat = {k_: v[keep] for k_, v in cat.items()}
    tgt = np.concatenate([np.array(seqs[i][len(pre):], dtype=np.int64) for i in range(N) if done[i]]) if done.any() else np.zeros(0, np.int64)
    assert len(tgt) == offsets[-1] == len(cat["lp"]), (len(tgt), offsets[-1], len(cat["lp"]))
    wst = ws_table(tok, np.unique(tgt))
    ws = np.array([wst[int(t_)] for t_ in tgt], dtype=bool)
    fin = {k_: bool(np.isfinite(v).all()) for k_, v in cat.items()}
    rec.update(finite=fin, lp_mean=float(cat["lp"].mean()) if len(tgt) else None, top1=float((cat["r"] == 1).mean()) if len(tgt) else None)
    np.savez_compressed(out, ids=np.asarray(ids).astype(str), offsets=offsets, done=done, lp=cat["lp"], H=cat["H"], V=cat["V"], r=cat["r"], m=cat["m"],
                        ws=ws, tok=tgt.astype(np.int32), n_tok=n_tok, trunc=trunc, prefix=np.array(pre), model=np.array(spec["hf"]),
                        rev=np.array(spec["rev"]), dtype=np.array(rec["dtype"]), r2_max=np.array(rec["r2_max"]), fwd_sec=np.array(t_fwd))
    log(f"[{spec['name']}] 저장 {out} ({Path(out).stat().st_size / 1e6:.1f}MB) | 유한값 {fin} | lp 평균 {rec['lp_mean']} | top-1 {rec['top1']}")
    if not all(fin.values()):
        rec["skip"] = "유한하지 않은 토큰 값"
    del model
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return rec


N_OOF = [2699]


def rec_n_oof(N):
    return N_OOF[0]


# ---------------------------------------------------------------- 입력
def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    return hits[0] if hits else None


def load_rows(inp):
    """train.csv(OOF) → H41 2,700 → R7 새 3,595 순서의 (ids, texts, n_oof)."""
    tr = find_one(f"{inp}/**/name-that-llm/train.csv") or find_one(f"{inp}/**/train.csv")
    h41 = find_one(f"{inp}/**/h41_proxy.parquet")
    r7 = find_one(f"{inp}/**/r7_proxy.parquet")
    log(f"입력: train {tr} | H41 {h41} | R7 {r7}")
    t = pd.read_csv(tr)
    t["text"] = t["text"].astype(str)
    a, b = pd.read_parquet(h41), pd.read_parquet(r7)
    ids = np.r_[t.id.astype(str).values, a.id.astype(str).values, b.id.astype(str).values]
    texts = t.text.tolist() + a.text.astype(str).tolist() + b.text.astype(str).tolist()
    assert len(set(ids)) == len(ids), "행 id가 겹칩니다."
    return ids, texts, len(t), dict(train=len(t), h41=len(a), r7=len(b))


def disk_free(p):
    try:
        return shutil.disk_usage(p).free / 1e9
    except Exception:  # noqa: BLE001
        return -1


def main(inp="/kaggle/input", work="/kaggle/working", smoke_models=None, limit=0, manifest=None):
    """smoke_models: {이름: 폴더}면 그 폴더를 씀(받기 없음, MXFP4 조건 끔). limit: 앞 N행만(점검용)."""
    smoke = smoke_models is not None
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    REPORT["env"] = dict(torch=torch.__version__, cuda=torch.cuda.is_available(),
                         gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
                         python=sys.version.split()[0])
    try:
        import transformers
        REPORT["env"]["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        pass
    log(f"환경 {REPORT['env']}")
    manifest = manifest or {}
    log(f"HF 목록 {len(manifest)}개 모델: {[(k, v['revision'][:8]) for k, v in manifest.items()]}")
    ids, texts, n_oof, cnt = load_rows(inp)
    if limit:
        ids, texts = ids[:limit], texts[:limit]
        n_oof = min(n_oof, limit // 2 or 1)
    N_OOF[0] = n_oof
    REPORT["rows"] = dict(cnt, total=len(ids), n_oof=n_oof)
    log(f"행 {len(ids)} (OOF {n_oof} 먼저) {cnt}")
    np.save(work / "h10_row_ids.npy", np.asarray(ids).astype(str))

    # 받기 시작 (HF 모델)
    fetch = {}
    if not smoke:
        root = max(["/kaggle/tmp", "/tmp"], key=lambda p: disk_free(p) if Path(p).exists() or p == "/tmp" else -1)
        Path(root).mkdir(parents=True, exist_ok=True)
        free = disk_free(root)
        need = {s["name"]: sum(v["size"] for k, v in (manifest.get(s["hf"]) or {}).get("files", {}).items()
                               if k.endswith(".safetensors") and not k.startswith("original/")) / 1e9 for s in H10["MODELS"] if s["src"] == "hf"}
        REPORT["disk"] = dict(root=root, free_gb=free, need_gb=need)
        log(f"받기 폴더 {root} 남은 {free:.1f}GB, 필요 {need}")
        hf_specs = [s for s in H10["MODELS"] if s["src"] == "hf"]
        if free >= sum(need.values()) + 5:
            for s in hf_specs:
                fetch[s["name"]] = Fetch(s, root, manifest)
                fetch[s["name"]].start()
        else:  # 하나씩: 첫째만 지금, 둘째는 첫째를 지운 뒤
            fetch[hf_specs[0]["name"]] = Fetch(hf_specs[0], root, manifest)
            fetch[hf_specs[0]["name"]].start()
            REPORT["notes"].append("디스크가 모자라 HF 모델을 하나씩 받음")
        # gpt-oss용 kernels 패키지 (없으면 설치 한 번)
        try:
            import kernels  # noqa: F401
            REPORT["env"]["kernels"] = "있음"
        except Exception:  # noqa: BLE001
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kernels"], capture_output=True, text=True)
            REPORT["env"]["kernels"] = f"설치 시도 코드 {r.returncode} {r.stderr[-200:]}"
        try:
            import triton
            REPORT["env"]["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            REPORT["env"]["triton"] = f"없음 {e}"
        log(f"kernels {REPORT['env'].get('kernels')} | triton {REPORT['env'].get('triton')}")

    prev = None   # (초/토큰, params_b, 텍스트 토큰 합)
    for spec in H10["MODELS"]:
        name = spec["name"]
        rec = dict(name=name)
        try:
            if smoke:
                mdir = smoke_models.get(name)
                if mdir is None:
                    REPORT["models"][name] = dict(name=name, skip="smoke에 없음")
                    continue
                sha_note = "smoke"
            elif spec["src"] == "kaggle":
                cfgp = find_one(spec["kaggle_glob"])
                assert cfgp, f"Kaggle 입력에 {spec['kaggle_glob']}가 없습니다."
                mdir = str(Path(cfgp).parent)
                t = time.time()
                sha_note = verify_sha(mdir, (manifest.get(spec["hf"]) or {}).get("files", {}))
                log(f"[{name}] Kaggle 사본 {mdir} sha256 {time.time() - t:.0f}초: " + ", ".join(f"{k} {'같음' if v['same'] else '다름'}" for k, v in sha_note.items()))
            else:
                f = fetch.get(name)
                if f is None:   # 하나씩 받기: 앞 HF 모델 폴더를 지우고 받음
                    for o in fetch.values():
                        if o.dir and Path(o.dir).exists():
                            shutil.rmtree(o.dir, ignore_errors=True)
                    f = fetch[name] = Fetch(spec, REPORT["disk"]["root"], manifest)
                    f.start()
                t = time.time()
                f.join()
                log(f"[{name}] 받기 기다림 {time.time() - t:.0f}초 (받기+sha256 {f.secs:.0f}초) | 오류 {f.err}")
                assert f.err is None, f"받기 실패 {f.err}"
                sha_note = f.sha
                bad = [k for k, v in f.sha.items() if not v["same"]]
                log(f"[{name}] sha256: {len(f.sha)}개 중 다름 {bad}")
                assert f.sha and not bad, f"sha256이 HF 목록과 다릅니다: {bad}"
                mdir = f.dir
            # 시간 규칙: 시작해도 되나
            est_h = None
            if prev is not None:
                est_h = prev[0] * prev[2] * (spec["params_b"] / prev[1]) / 3600   # 앞 모델 초/토큰 × 토큰 수 × 크기 비
            if est_h is not None and el_h() + est_h > H10["STOP_START_H"]:
                rec = dict(name=name, skip=f"시간 규칙: 경과 {el_h():.2f} + 예상 {est_h:.2f} > {H10['STOP_START_H']}시간")
                log(f"[{name}] {rec['skip']}")
            else:
                rec = run_model(spec, mdir, texts, ids, work / f"famlm_{name}.npz", sha_note, smoke=smoke)
                rec["est_h"] = est_h
                if rec.get("s_per_tok") and not rec.get("skip"):
                    prev = (rec["s_per_tok"], spec["params_b"], rec["tokens"])
            if spec["src"] == "hf" and not smoke and fetch.get(name) and fetch[name].dir:
                shutil.rmtree(fetch[name].dir, ignore_errors=True)   # 디스크 비움 (커널 안 임시 파일)
        except BaseException as e:  # noqa: BLE001
            rec = dict(rec, name=name, skip=f"오류 {type(e).__name__}: {str(e)[:300]}")
            log(f"[{name}] {rec['skip']}")
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        REPORT["models"][name] = rec
        json.dump(REPORT, open(work / "h10_report.json", "w"), ensure_ascii=False, indent=1, default=str)
    REPORT["end_h"] = el_h()
    ok_models = [n for n, r in REPORT["models"].items() if not r.get("skip") and r.get("rows_done")]
    REPORT["ok_models"] = ok_models
    json.dump(REPORT, open(work / "h10_report.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("요약: " + " | ".join(f"{n}: " + (f"건너뜀 ({r.get('skip')})" if r.get("skip") else
                                         f"{r.get('rows_done')}/{r.get('rows')}행 {r.get('s_per_row', 0):.4f}초/행 dtype {r.get('dtype')} R2 {r.get('r2_max', 0):.1e}")
                               for n, r in REPORT["models"].items()) + f" | 끝 {REPORT['end_h']:.2f}시간")
    print(DONE if ok_models else FAIL, flush=True)
    return REPORT
