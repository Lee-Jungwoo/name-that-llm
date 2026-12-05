# S2 v15-H6 실현성 점검 = P0-0 (v15-H6 design.md 2·3장 근거). 판정에 쓰지 않고, 길이·메모리·시간 추정과 설계 고정에만 씁니다.
# 틀: analysis_v15/H3_qwen8b_l24/s2_feas.py 복사 (H3 파일은 고치지 않음). 바뀐 것: 백본 Qwen3-14B-Base(revision 0b0bd373),
#     구조는 L18A 하나(H3m과 같음), 산출 out/v15/H6/s2_feas.json, RAM 최대치(VmRSS·MemAvailable 표본, 0.2초 간격)를 단계별로 기록.
#  A. 받은 가중치: safetensors sha256 = HF LFS 메타데이터, config 값, revision.
#  B. Qwen3 토크나이저 길이: train 2,699행, 예산 A 표본(44,984행, H46·H6과 같은 추출), 예산 B 풀 전체(v9 방식: 전체 + train 프롬프트 id 행 제외).
#  C. GPU: 구조 L18A 하나 (H3m과 같음; 아래 줄)
#          대안 L18A(앞 18층 nf4, LoRA q·k·v·o, 7탭 풀링, echo: 접두 + 지문 + 빈 줄 + 지문, 사본당 383토큰).
#     후보별 가장 긴 마이크로 배치 순전파·역전파 3번 최대 메모리, 실제 길이 배치 갱신 s/스텝, 추론 행/초.
# 실행: /home/linux/jw/venv-ntl/bin/python -W ignore analysis_v15/H6_qwen14b/s2_feas.py [--skip-hash]
import argparse, gc, hashlib, json, math, os, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
BASE = os.environ.get("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-14B-Base")
REPO, REV = "Qwen/Qwen3-14B-Base", "0b0bd3732e2c374d483664439ea334928b65f304"
OUT = ROOT / "out/v15/H6/s2_feas.json"
MAX_LEN = 384
PREFIX_ID = 151643  # <|endoftext|> (Qwen3 config bos_token_id). 지문 앞에 하나 붙이고 풀링에서 뺌
PAD_ID = 151643
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"
STRUCTS = {
    "L18A": dict(keep=18, depths=[2, 4, 6, 9, 12, 15, 18], targets=("q_proj", "k_proj", "v_proj", "o_proj"), echo=True),
}
ap = argparse.ArgumentParser()
ap.add_argument("--skip-hash", action="store_true")
ap.add_argument("--only", default=None)
args = ap.parse_args()
T0 = time.time()
R = {}
import threading
RAM = dict(phase="start", peaks={}, min_avail={})


def _rss_gib():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS:"):
            return int(l.split()[1]) / 2**20
    return 0.0


def _avail_gib():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"):
            return int(l.split()[1]) / 2**20
    return 0.0


def _ram_loop():
    while True:
        ph = RAM["phase"]
        RAM["peaks"][ph] = round(max(RAM["peaks"].get(ph, 0.0), _rss_gib()), 3)
        RAM["min_avail"][ph] = round(min(RAM["min_avail"].get(ph, 1e9), _avail_gib()), 3)
        time.sleep(0.2)


threading.Thread(target=_ram_loop, daemon=True).start()


def phase(name):
    RAM["phase"] = name
    say(f"RAM 단계 {name} 시작: 지금 RSS {_rss_gib():.2f}GiB, MemAvailable {_avail_gib():.2f}GiB")


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}분]", *a, flush=True)


# ---- A. 가중치 확인
cfg_raw = json.loads(Path(BASE, "config.json").read_text())
say("config", {k: cfg_raw.get(k) for k in ("architectures", "model_type", "hidden_size", "num_hidden_layers", "num_attention_heads",
                                           "num_key_value_heads", "intermediate_size", "vocab_size", "rope_theta", "max_position_embeddings",
                                           "bos_token_id", "eos_token_id", "torch_dtype", "dtype", "tie_word_embeddings", "use_sliding_window",
                                           "max_window_layers")})
R["config"] = cfg_raw
if not args.skip_hash:
    from huggingface_hub import HfApi
    info = HfApi().model_info(REPO, revision=REV, files_metadata=True)
    R["revision"] = info.sha
    hashes = {}
    for s in info.siblings:
        if s.rfilename.endswith(".safetensors"):
            p = Path(BASE, s.rfilename)
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(1 << 24), b""):
                    h.update(blk)
            ok = h.hexdigest() == s.lfs.sha256 and p.stat().st_size == s.lfs.size
            hashes[s.rfilename] = dict(size=p.stat().st_size, sha256=h.hexdigest(), hf_sha256=s.lfs.sha256, ok=ok)
            say(f"A {s.rfilename}: {p.stat().st_size:,}B sha256 {h.hexdigest()} = HF LFS {ok}")
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json", "generation_config.json"):
        if Path(BASE, fn).exists():
            hashes[fn] = dict(md5=hashlib.md5(Path(BASE, fn).read_bytes()).hexdigest())
            say(f"A {fn} md5 {hashes[fn]['md5']}")
    R["files"] = hashes
    say(f"A revision {info.sha} (기대 {REV}) -> {info.sha == REV}, safetensors 모두 일치 {all(v.get('ok', True) for v in hashes.values())}")

# ---- B. 길이
phase("B_tokenize")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(BASE)
say(f"tokenizer bos {tok.bos_token_id} eos {tok.eos_token_id} ({tok.eos_token}) pad {tok.pad_token_id} ({tok.pad_token}) vocab {len(tok)} | "
    f"접두 {PREFIX_ID} = {tok.convert_ids_to_tokens(PREFIX_ID)}")
R["tok"] = dict(bos=tok.bos_token_id, eos=tok.eos_token_id, pad=tok.pad_token_id, prefix=tok.convert_ids_to_tokens(PREFIX_ID),
                add_special_default=tok("abc")["input_ids"])
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
pool_path = ROOT / "data/open-pool/ntl_open_pool.parquet"
pmd5 = hashlib.md5(pool_path.read_bytes()).hexdigest()
assert pmd5 == POOL_MD5, pmd5
say(f"B Open Pool md5 {pmd5} = 고정판 True")
LABELS = sorted(train.model.unique())
pool = pd.read_parquet(pool_path, columns=["text", "model", "match_weight", "prompt_group"])
n_raw = len(pool)
pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
tail_all = pool.prompt_group.fillna("").astype(str).str.split(":").str[-1]
drop_all = tail_all.isin(set(train.prompt_id.astype(str))).values
full = pool[~drop_all].reset_index(drop=True)
cnt_full = full.model.value_counts()
say(f"B 풀 원본 {n_raw:,}행 -> 18라벨·train 지문 제외 {len(pool):,}행 -> train 프롬프트 id 행 {int(drop_all.sum())}개 제외 = 예산 B Stage 1 {len(full):,}행 | "
    f"라벨별 최소 {cnt_full.min():,} ({cnt_full.idxmin()}) 최대 {cnt_full.max():,} ({cnt_full.idxmax()})")
R["pool"] = dict(raw=n_raw, after_text=len(pool), drop_prompt=int(drop_all.sum()), full_rows=len(full),
                 per_label={k: int(v) for k, v in cnt_full.items()})
rng = np.random.default_rng(42)
picks = []
for _, g in pool.groupby("model"):
    w = g.match_weight.fillna(0).to_numpy(dtype=float)
    k = min(2500, int((w > 0).sum()))
    picks.append(g.index.to_numpy()[rng.choice(len(g), k, replace=False, p=w / w.sum())])
lp = pool.loc[np.concatenate(picks)].reset_index(drop=True)
tail = lp.prompt_group.fillna("").astype(str).str.split(":").str[-1]
lp = lp[~tail.isin(set(train.prompt_id.astype(str))).values].reset_index(drop=True)
md5s = np.array([hashlib.md5(t.encode()).hexdigest() for t in lp.text])
h6 = ROOT / "out/v14/H6/run/ntl_lora_v14h6_stage1_rows.npz"
same_h6 = bool(h6.exists() and np.array_equal(np.load(h6)["md5"], md5s))
say(f"B 예산 A 표본 {len(lp):,}행 (H6·H46 표본과 지문 md5 같음 {same_h6})")
R["stage1_rows"], R["stage1_same_as_h6"] = len(lp), same_h6


def lens(texts):
    out = []
    texts = list(texts)
    for i in range(0, len(texts), 20000):
        out += [len(x) for x in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]]
    return np.array(out)


t = time.time()
Lt, Ls, Lf = lens(train.text), lens(lp.text), lens(full.text)
say(f"B 토크나이즈 {time.time() - t:.0f}초")
for name, L in (("train", Lt), ("stage1_A", Ls), ("stage1_B_full", Lf)):
    d = dict(n=len(L), mean=float(L.mean()), median=float(np.median(L)), p99=float(np.quantile(L, 0.99)), max=int(L.max()),
             over_383=float((L > MAX_LEN - 1).mean()), n_over_383=int((L > MAX_LEN - 1).sum()), over_255=float((L > 255).mean()))
    R[f"len_{name}"] = d
    say(f"B {name} {len(L):,}행 토큰 수(접두 없이): 평균 {d['mean']:.1f} 중앙 {d['median']:.0f} 99% {d['p99']:.0f} 최대 {d['max']} | "
        f"접두 포함 384 넘어 잘림 {d['n_over_383']}개 ({d['over_383']:.4%}) | 256 넘어 {d['over_255']:.4f}")
R["len_ratio_full_over_A"] = float(Lf.mean() / Ls.mean())

# ---- C. GPU
phase("C_imports")
from transformers import AutoConfig, BitsAndBytesConfig, AutoModel
import bitsandbytes as bnb
import accelerate, transformers
R["versions"] = dict(torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bnb.__version__,
                     accelerate=accelerate.__version__)
say("versions", R["versions"])
dev = torch.device("cuda:0")
torch.cuda.set_per_process_memory_fraction(10.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
free0, total = torch.cuda.mem_get_info()
say(f"GPU {torch.cuda.get_device_name(0)} 빈 {free0 / 2**30:.2f} / 전체 {total / 2**30:.2f}GiB, 상한 10.5GiB")


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        dv = base.weight.device
        self.A = nn.Linear(base.in_features, r, bias=False, device=dv)
        self.B = nn.Linear(r, base.out_features, bias=False, device=dv)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.B(self.A(self.drop(x.to(self.A.weight.dtype))))
        return self.base(x) + (delta * self.scale).to(x.dtype)


class Clf(nn.Module):
    def __init__(self, trunk, depths):
        super().__init__()
        self.trunk, self.depths = trunk, depths
        h = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(h) for _ in depths).to(dev)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h * len(depths), 18).to(dev)

    def forward(self, ids, am, pm):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.trunk(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
        m = pm.unsqueeze(-1).float()
        feats = [n((out.hidden_states[d].float() * m).sum(1) / m.sum(1).clamp(min=1)) for d, n in zip(self.depths, self.norms)]
        return self.head(self.drop(torch.cat(feats, -1)))


def load(keep, targets):
    cfg = AutoConfig.from_pretrained(BASE)
    n_orig = cfg.num_hidden_layers
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:keep]
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.bfloat16)
    t = time.time()
    trunk, linfo = AutoModel.from_pretrained(BASE, config=cfg, quantization_config=qc, dtype=torch.bfloat16, device_map={"": 0},
                                             attn_implementation="sdpa", output_loading_info=True)
    miss, unexp = linfo["missing_keys"], linfo["unexpected_keys"]
    say(f"C 몸통 {type(trunk).__name__} 읽기 {time.time() - t:.0f}초 | 원래 층 {n_orig} 남긴 층 {len(trunk.layers)} | 누락 키 {len(miss)} {list(miss)[:5]} | "
        f"남는 키 {len(unexp)} 예 {sorted(unexp)[:3]}")
    trunk.norm = nn.Identity()
    for p in trunk.parameters():
        p.requires_grad_(False)
    torch.manual_seed(42)
    n = 0
    for mod in list(trunk.modules()):
        for name, ch in list(mod.named_children()):
            if name in targets and isinstance(ch, nn.Linear):
                setattr(mod, name, LoRALinear(ch))
                n += 1
    return trunk, dict(orig_layers=n_orig, layers=len(trunk.layers), missing=len(miss), unexpected=len(unexp), n_lora=n,
                       load_sec=round(time.time() - t, 1), model_class=type(trunk).__name__)


def ckpt(trunk, on):
    if on:
        trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        trunk.gradient_checkpointing_disable()


def batch(rows_len, echo, full_len=False):
    """rows_len: 지문 토큰 수(접두 없이). echo면 접두 + 지문 + 빈 줄(1토큰 근사) + 지문, 두 번째 사본만 풀링."""
    lim = MAX_LEN - 1
    rows_len = [lim if full_len else min(l, lim) for l in rows_len]
    seq = [(1 + 2 * l + 1) if echo else (1 + l) for l in rows_len]
    B, T = len(seq), max(seq)
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    am = torch.zeros((B, T), dtype=torch.long)
    pm = torch.zeros((B, T), dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    for i, (l, s) in enumerate(zip(rows_len, seq)):
        ids[i, 0] = PREFIX_ID
        ids[i, 1:s] = torch.randint(1000, 150000, (s - 1,), generator=g)
        am[i, :s] = 1
        pm[i, (l + 2 if echo else 1):s] = 1
    return ids.to(dev), am.to(dev), pm.to(dev)


CANDS = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]
R["probe"], R["load"], R["infer_rows_per_s"] = {}, {}, {}
rng0 = np.random.default_rng(0)
order = rng0.permutation(len(Lf))
for sname, S in STRUCTS.items():
    if args.only and sname != args.only:
        continue
    gc.collect(); torch.cuda.empty_cache()
    phase(f"C_load_{sname}")
    torch.cuda.reset_peak_memory_stats()
    trunk, linfo = load(S["keep"], S["targets"])
    linfo["load_gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    phase(f"C_train_{sname}")
    model = Clf(trunk, S["depths"])
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    alloc = torch.cuda.memory_allocated() / 2**30
    linfo.update(n_trainable=ntr, n_linear4bit=n4, weights_gib=round(alloc, 3), emb_dtype=str(trunk.embed_tokens.weight.dtype),
                 layer_types=getattr(trunk.config, "layer_types", None)[:3] if getattr(trunk.config, "layer_types", None) else None)
    say(f"C [{sname}] LoRA 층 {linfo['n_lora']}, Linear4bit {n4}, 학습 파라미터 {ntr:,}, GPU 할당 {alloc:.2f}GiB, 임베딩 {linfo['emb_dtype']}")
    R["load"][sname] = linfo
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    y_fake = torch.zeros(8, dtype=torch.long, device=dev)
    model.train()
    res = []
    for name, bs, acc, ck in CANDS:
        ckpt(trunk, ck)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        rec = dict(name=name, bs=bs, accum=acc, ckpt=ck)
        try:
            for _ in range(3):
                ids, am, pm = batch([MAX_LEN] * bs, S["echo"], full_len=True)
                loss = F.cross_entropy(model(ids, am, pm), y_fake[:bs]) / acc
                loss.backward()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            rec["peak_longest_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            rec["longest_tokens"] = int(ids.shape[1])
            # 실제 길이(예산 B 풀 길이 분포) 배치 갱신 12번 (앞 2번 버림), v9 make_batches처럼 200행 묶음 안 길이순
            chunks = [order[i:i + 200] for i in range(0, 200 * 40, 200)]
            mbs = []
            for c in chunks:
                c = c[np.argsort(Lf[c])]
                mbs += [c[i:i + bs] for i in range(0, len(c) - bs + 1, bs)]
            mbs = [mbs[i] for i in rng0.permutation(len(mbs))]
            ts, k = [], 0
            for step in range(12):
                torch.cuda.synchronize(); t = time.time()
                for _ in range(acc):
                    ids, am, pm = batch(list(Lf[mbs[k]]), S["echo"])
                    k += 1
                    loss = F.cross_entropy(model(ids, am, pm), y_fake[:bs]) / acc
                    loss.backward()
                opt.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); ts.append(time.time() - t)
            rec["s_per_step"] = round(float(np.mean(ts[2:])), 4)
            rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            rec["oom"] = False
        except torch.OutOfMemoryError:
            rec["oom"] = True
            opt.zero_grad(set_to_none=True)
        say(f"C [{sname}] 탐침 {rec}")
        res.append(rec)
        gc.collect(); torch.cuda.empty_cache()
    R["probe"][sname] = res
    # 추론 행/초 (train 길이, 배치 16, 길이순 긴 쪽부터 480행 + 무작위 480행)
    ckpt(trunk, False)
    model.eval()
    rs = {}
    for tag, idx in (("long", np.argsort(Lt)[::-1][:480]), ("rand", rng0.permutation(len(Lt))[:480])):
        idx = idx[np.argsort(Lt[idx])]
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            for i in range(0, 480, 16):
                ids, am, pm = batch(list(Lt[idx[i:i + 16]]), S["echo"])
                model(ids, am, pm)
        torch.cuda.synchronize()
        rs[tag] = round(480 / (time.time() - t), 2)
    R["infer_rows_per_s"][sname] = rs
    say(f"C [{sname}] 추론 행/초 (배치 16, train 길이): 가장 긴 480행 {rs['long']} / 무작위 480행 {rs['rand']}")
    del model, trunk, opt
    gc.collect(); torch.cuda.empty_cache()

phase("end")
time.sleep(0.5)
R["ram"] = dict(rss_peak_gib_by_phase=RAM["peaks"], mem_available_min_gib_by_phase=RAM["min_avail"])
import resource
R["ram"]["ru_maxrss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)
say(f"RAM 단계별 RSS 최대 {RAM['peaks']} | MemAvailable 최소 {RAM['min_avail']} | ru_maxrss {R['ram']['ru_maxrss_gib']}GiB")
OUT.parent.mkdir(parents=True, exist_ok=True)
prev = json.loads(OUT.read_text()) if OUT.exists() and args.only else {}
for k in ("probe", "load", "infer_rows_per_s"):
    if k in prev:
        prev[k].update(R[k]); R[k] = prev[k]
OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str))
say(f"== S2 FEAS DONE == {OUT}")
