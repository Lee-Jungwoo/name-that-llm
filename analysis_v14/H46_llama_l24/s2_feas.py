# S2 실현성 점검 (v14-H46 design.md 2·4장 근거). 판정에 쓰지 않고, 길이·메모리·시간 추정과 설계 고정에만 씁니다.
#  A. 받은 가중치: safetensors sha256 = HF LFS 메타데이터, config 값, revision.
#  B. Llama 토크나이저 길이: train 2,699행, Stage 1 표본(라벨당 2,500, seed 42, v9 sample_pool + train 프롬프트 id 행 제외 = H6과 같은 44,984행).
#  C. GPU: Llama-3.1-8B 앞 24층만 nf4로 올리고(임베딩 bf16), LoRA q·k·v·o r16 + 8탭 풀링 머리.
#     후보별 384토큰 꽉 찬 마이크로 배치 순전파·역전파 3번 최대 메모리, 실제 길이 배치 갱신 s/스텝, 추론 행/초.
# 실행: /home/linux/jw/venv-ntl/bin/python -W ignore analysis_v14/H46_llama_l24/s2_feas.py [--skip-hash]
import argparse, gc, hashlib, json, math, os, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
BASE = os.environ.get("NTL_BASE_MODEL", "/home/linux/jw/models/Llama-3.1-8B")
OUT = ROOT / "out/v14/H46/s2_feas.json"
KEEP, DEPTHS = 24, [2, 4, 6, 8, 12, 16, 20, 24]
MAX_LEN, BOS_ID, PAD_ID = 384, 128000, 128001
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"
ap = argparse.ArgumentParser()
ap.add_argument("--skip-hash", action="store_true")
args = ap.parse_args()
T0 = time.time()
R = {}


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}분]", *a, flush=True)


# ---- A. 가중치 확인
cfg_raw = json.loads(Path(BASE, "config.json").read_text())
say("config", {k: cfg_raw.get(k) for k in ("architectures", "model_type", "hidden_size", "num_hidden_layers", "num_attention_heads",
                                           "num_key_value_heads", "intermediate_size", "vocab_size", "rope_theta", "max_position_embeddings",
                                           "bos_token_id", "eos_token_id", "torch_dtype")})
R["config"] = cfg_raw
if not args.skip_hash:
    from huggingface_hub import HfApi
    info = HfApi().model_info("meta-llama/Llama-3.1-8B", files_metadata=True)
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
            say(f"A {s.rfilename}: {p.stat().st_size:,}B sha256 {h.hexdigest()[:16]}… = HF LFS {ok}")
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"):
        hashes[fn] = dict(md5=hashlib.md5(Path(BASE, fn).read_bytes()).hexdigest())
    R["files"] = hashes
    say(f"A revision {info.sha}, safetensors 모두 일치 {all(v.get('ok', True) for v in hashes.values())}")

# ---- B. 길이
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(BASE)
say(f"tokenizer bos {tok.bos_token_id} eos {tok.eos_token_id} pad {tok.pad_token_id} vocab {len(tok)}")
assert tok.bos_token_id == BOS_ID
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
pool_path = ROOT / "data/open-pool/ntl_open_pool.parquet"
assert hashlib.md5(pool_path.read_bytes()).hexdigest() == POOL_MD5
LABELS = sorted(train.model.unique())
pool = pd.read_parquet(pool_path, columns=["text", "model", "match_weight", "prompt_group"])
pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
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
say(f"B Stage 1 표본 {len(lp):,}행 (H6 표본과 같음 {same_h6})")
R["stage1_rows"], R["stage1_same_as_h6"] = len(lp), same_h6


def lens(texts):
    ids = tok(list(texts), add_special_tokens=False)["input_ids"]
    return np.array([len(x) for x in ids])


Lt, Ls = lens(train.text), lens(lp.text)
for name, L in (("train", Lt), ("stage1", Ls)):
    d = dict(mean=float(L.mean()), median=float(np.median(L)), p99=float(np.quantile(L, 0.99)), max=int(L.max()),
             over_383=float((L > MAX_LEN - 1).mean()), over_255=float((L > 255).mean()))
    R[f"len_{name}"] = d
    say(f"B {name} 토큰 수(BOS 없이): 평균 {d['mean']:.1f} 중앙 {d['median']:.0f} 99% {d['p99']:.0f} 최대 {d['max']} | "
        f"BOS 포함 384 넘어 잘림 {d['over_383']:.4f} | 256 넘어 잘림 {d['over_255']:.4f}")

# ---- C. GPU
from transformers import AutoConfig, BitsAndBytesConfig, LlamaModel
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
    def __init__(self, trunk):
        super().__init__()
        self.trunk = trunk
        h = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(h) for _ in DEPTHS).to(dev)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h * len(DEPTHS), 18).to(dev)

    def forward(self, ids, am, pm):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.trunk(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
        m = pm.unsqueeze(-1).float()
        feats = [n((out.hidden_states[d].float() * m).sum(1) / m.sum(1).clamp(min=1)) for d, n in zip(DEPTHS, self.norms)]
        return self.head(self.drop(torch.cat(feats, -1)))


cfg = AutoConfig.from_pretrained(BASE)
cfg.num_hidden_layers = KEEP
qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16)
t = time.time()
trunk, linfo = LlamaModel.from_pretrained(BASE, config=cfg, quantization_config=qc, dtype=torch.bfloat16, device_map={"": 0},
                                          attn_implementation="sdpa", output_loading_info=True)
miss = linfo["missing_keys"]
unexp = [k for k in linfo["unexpected_keys"]]
say(f"C 몸통 읽기 {time.time() - t:.0f}초 | 층 {len(trunk.layers)} | 누락 키 {len(miss)} {list(miss)[:5]} | 남는 키 {len(unexp)} "
    f"(층 24~31·lm_head 기대) 예 {sorted(unexp)[:3]}")
R["load"] = dict(missing=len(miss), unexpected=len(unexp), layers=len(trunk.layers))
trunk.norm = nn.Identity()
for p in trunk.parameters():
    p.requires_grad_(False)
torch.manual_seed(42)
n = 0
for mod in list(trunk.modules()):
    for name, ch in list(mod.named_children()):
        if name in ("q_proj", "k_proj", "v_proj", "o_proj") and isinstance(ch, nn.Linear):
            setattr(mod, name, LoRALinear(ch))
            n += 1
model = Clf(trunk)
ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
alloc = torch.cuda.memory_allocated() / 2**30
say(f"C LoRA 층 {n}, Linear4bit {n4}, 학습 파라미터 {ntr:,}, GPU 할당 {alloc:.2f}GiB, 임베딩 dtype {trunk.embed_tokens.weight.dtype}")
R.update(n_lora=n, n_linear4bit=n4, n_trainable=ntr, weights_gib=alloc)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)


def ckpt(on):
    if on:
        trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        trunk.gradient_checkpointing_disable()


def batch(rows_len, L=None):
    B = len(rows_len)
    T = max(rows_len) + 1 if L is None else L
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    am = torch.zeros((B, T), dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    for i, l in enumerate(rows_len):
        l = min(l, MAX_LEN - 1) if L is None else L - 1
        ids[i, 0] = BOS_ID
        ids[i, 1:l + 1] = torch.randint(1000, 120000, (l,), generator=g)
        am[i, :l + 1] = 1
    pm = am.clone()
    pm[:, 0] = 0
    return ids.to(dev), am.to(dev), pm.to(dev)


model.train()
y_fake = torch.zeros(8, dtype=torch.long, device=dev)
rng = np.random.default_rng(0)
# v9 make_batches처럼 200행 묶음 안에서 길이순: 실제 길이 표본에서 같은 크기 묶음을 만들어 씀
order = rng.permutation(len(Ls))
CANDS = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True), ("P5", 2, 4, False)]
probe = []
for name, bs, acc, ck in CANDS:
    ckpt(ck)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    rec = dict(name=name, bs=bs, accum=acc, ckpt=ck)
    try:
        for _ in range(3):
            ids, am, pm = batch([MAX_LEN - 1] * bs, L=MAX_LEN)
            loss = F.cross_entropy(model(ids, am, pm), y_fake[:bs]) / acc
            loss.backward()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        rec["peak_384_gib"] = torch.cuda.max_memory_allocated() / 2**30
        # 실제 길이 배치 갱신 12번 (앞 2번 버림)
        chunks = [order[i:i + 200] for i in range(0, 200 * 40, 200)]
        mbs = []
        for c in chunks:
            c = c[np.argsort(Ls[c])]
            mbs += [c[i:i + bs] for i in range(0, len(c) - bs + 1, bs)]
        mbs = [mbs[i] for i in rng.permutation(len(mbs))]
        ts = []
        k = 0
        for step in range(12):
            torch.cuda.synchronize(); t = time.time()
            for _ in range(acc):
                ids, am, pm = batch(list(Ls[mbs[k]] + 1))
                k += 1
                loss = F.cross_entropy(model(ids, am, pm), y_fake[:bs]) / acc
                loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); ts.append(time.time() - t)
        rec["s_per_step"] = float(np.mean(ts[2:]))
        rec["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        rec["oom"] = False
    except torch.OutOfMemoryError:
        rec["oom"] = True
        opt.zero_grad(set_to_none=True)
    say(f"C 탐침 {rec}")
    probe.append(rec)
    gc.collect(); torch.cuda.empty_cache()
R["probe"] = probe

# 추론 행/초 (실제 train 길이, 배치 16, 길이순)
ckpt(False)
model.eval()
idx = np.argsort(Lt)[::-1][:2699]
t = time.time()
with torch.no_grad():
    for i in range(0, 480, 16):
        ids, am, pm = batch(list(Lt[idx[i * 5 % 2699: i * 5 % 2699 + 16]] + 1))
        model(ids, am, pm)
torch.cuda.synchronize()
R["infer_rows_per_s"] = 480 / (time.time() - t)
say(f"C 추론 {R['infer_rows_per_s']:.1f}행/초 (배치 16, train 길이 표본)")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str))
say(f"== S2 FEAS DONE == {OUT}")
