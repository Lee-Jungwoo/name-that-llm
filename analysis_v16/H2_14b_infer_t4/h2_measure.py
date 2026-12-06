"""v16-H2 측정 (design.md): Qwen3-14B-Base 앞 27층(L27A, H11 구조) + seed 42 무작위 LoRA·머리로 T4 두 장 추론을 잽니다. 학습·제출 없음.
판: F fp16 두 장 나누기 / N nf4-fp16 한 장에 하나(두 장 동시) / B nf4-bf16 한 장(F·N 모두 넘칠 때만). F2는 2차에서 안 잼(design.md 10.2).
2차(design.md 10장): 긴 배치 토큰 예산 쪼갬, F를 함수 안에서 재고 내린 뒤 장별 alloc 확인, 토크나이저 200행 대조.
잴 값: (a) 장별 최대 메모리 (b) 초/행·fold 모델 (c) 은닉 상태 28개(임베딩 출력 + 27층)의 NaN·inf 수와 최대 |h| (d) N의 같은 값.
커널 셀은 F0_IDS·OTHER_IDS를 정의한 뒤 이 파일 내용을 그대로 실행합니다. CPU smoke는 H2_CPU=1(작은 모델, 장치 "cpu" 둘).
"""
import gc, glob, hashlib, json, math, os, subprocess, sys, threading, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

T_START = float(os.environ.get("H2_T_START") or time.time())
CPU = os.environ.get("H2_CPU") == "1"
IN = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("H2_OUT", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)
TIME_RULE_H = float(os.environ.get("H2_TIME_RULE_H", "2.5"))  # design.md 6장
SMOKE_INF = os.environ.get("H2_SMOKE_INF") == "1"  # CPU smoke: 층 5 출력에 inf를 넣어 (c)가 잡는지 봄
SMOKE_ROWS = int(os.environ.get("H2_SMOKE_ROWS", "0"))  # CPU smoke: 앞 이만큼 행만 추론(행 고르기는 1,540 그대로 점검)
LOG = open(OUT / "h2.log", "a")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def el_h():
    return (time.time() - T_START) / 3600


CFG = dict(keep_layers=27, depths=[2, 4, 6, 8, 12, 16, 20, 27], lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"), lora_r=16, lora_alpha=32,
           max_len=384, bos_id=151643, pad_id=151643, echo_sep="\n\n", predict_batch_size=16, K=18, seed=42,
           lora_a_std=0.0225, lora_b_std=0.0188,  # design.md 3장: 우리 H3m s42 fold 0 어댑터의 A·B 표준편차 중앙값 0.02246·0.01881
           split_last_gpu0=12,  # F: 층 0~12는 GPU 0, 13~26은 GPU 1
           max_s_per_row_fold=0.6, budget_14b_h=5.2, base_kernel_h={6000: 2.8, 4000: 2.1}, rows_hidden=(6000, 4000),
           b_rows=160, f2_rows=540,
           tok_budget=int(os.environ.get("H2_TOK_BUDGET", "10240")),  # design.md 10.1: 배치 폭 x 행 수 > 16 x 640이면 8행으로 쪼갬 (smoke만 env로 작게)
           probes=((8, 768), (16, 640), (16, 384)), probes_rule=((8, 768), (16, 640)), alloc_soft_gib=13.5, free_tol_gib=0.1, tok_rows=200)
EXPECT = dict(n_lora=108, trainable=14974994, n_linear4bit=27 * 7, hidden=5120, layers_orig=40)
SHA = {  # H11 colab/vm_get_base.py = analysis_v15/H6_qwen14b/design.md 2.1절 (HF Qwen/Qwen3-14B-Base revision 0b0bd373)
    "model-00001-of-00008.safetensors": "fd1c6d2cf56f0a67d4d1491e8fee36cc6e5bfd6a114ab4e61667a63763662b3a",
    "model-00002-of-00008.safetensors": "92dbde5d38ecb4fb25b405d1c4d46907481317be6646e8492a22463b48fd09a5",
    "model-00003-of-00008.safetensors": "60945918edc6fb2eca950ca2d6d350020f31b805d02b7cac53cd1fac96c1a804",
    "model-00004-of-00008.safetensors": "dc3757a85266e177e57719b334052137d881f4d5a586a4a239c5844c00f9fbb5",
    "model-00005-of-00008.safetensors": "10d1be9a383fd3371f00916d26484a263c08649bfc59ba94a7afe78ae86285ce",
    "model-00006-of-00008.safetensors": "c046e2c218ad550b8a535ce001b258913c5d956e243d01c2a67acc8c4bca8294",
    "model-00007-of-00008.safetensors": "27a80e8c324120762187ae76b8cb4983e332b6843645d79137cefe964b19ed2a",
    "model-00008-of-00008.safetensors": "73bcc7f129c1884540a8ea079cd5e8b3ec07f4cd66bf1b5a71d3d2c276af160f",
}
MD5 = {"config.json": "9a3272cf83c518f1cc588455979ec570", "model.safetensors.index.json": "00e27550cbdb95dee362d8c12e3d333a",
       "tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b",
       "vocab.json": "613b8e4a622c4a2c90e9e1245fc540d6", "merges.txt": "72dacf1de43bc354dc3c521e44ed0b24"}
WHEEL_MD5 = "7b70f79244bb1624ebb12936b760d54e"
TRAIN_MD5 = "61f581c1bdd4664d588a7c23c413ba0a"
RES = dict(design="analysis_v16/H2_14b_infer_t4/design.md", cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items() if k != "base_kernel_h"},
           phases={}, notes=[])
STATS = {}  # npz로 저장 (판별 층 통계·로짓)


def save():
    RES["elapsed_h"] = round(el_h(), 4)
    json.dump(RES, open(OUT / "h2_result.json", "w"), ensure_ascii=False, indent=1, default=str)
    if STATS:
        np.savez_compressed(OUT / "h2_stats.npz", **STATS)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(str(pattern), recursive=True))
    return hits[0] if hits else None


say(f"== H2 START == {time.strftime('%F %T')} | CPU 모드 {CPU} | 시간 규칙 {TIME_RULE_H}시간")

# ---- 1. 환경·입력 ----
import torch
from torch import nn

if not CPU:
    whl = one(IN / "**/bitsandbytes-0.50.2-*.whl")
    try:
        assert whl and md5(whl) == WHEEL_MD5, f"wheel 없음 또는 md5 다름: {whl}"
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", whl], capture_output=True, text=True)
        assert r.returncode == 0, (r.stdout + r.stderr)[-300:]
        import bitsandbytes  # noqa: F401
        RES["bitsandbytes"] = bitsandbytes.__version__
    except Exception as e:  # N·B만 못 잼
        RES["bitsandbytes"] = f"설치 실패: {type(e).__name__}: {str(e)[:200]}"
import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer

transformers.logging.set_verbosity_error()
NG = 0 if CPU else torch.cuda.device_count()
RES["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, python=sys.version.split()[0], n_gpu=NG,
                  gpus=[torch.cuda.get_device_name(i) for i in range(NG)],
                  gpu_total_gib=[round(torch.cuda.get_device_properties(i).total_memory / 2**30, 3) for i in range(NG)])
say(f"환경 {RES['env']} | bitsandbytes {RES.get('bitsandbytes')}")
if not CPU:
    assert NG >= 2, "T4 두 장이 아닙니다"
DEVS = ["cpu", "cpu"] if CPU else [torch.device("cuda:0"), torch.device("cuda:1")]

BASE = os.environ.get("H2_BASE") or (os.path.dirname(one(IN / "**/14b-base/**/model-00001-of-00008.safetensors") or "") or None)
assert BASE and os.path.exists(f"{BASE}/config.json"), f"14B 몸통 폴더를 못 찾음: {BASE}"
COMP = os.environ.get("H2_COMP") or os.path.dirname(one(IN / "**/name-that-llm/**/train.csv") or one(IN / "**/train.csv"))
say(f"몸통 {BASE} | 대회 데이터 {COMP}")

# ---- 2. sha256·md5 대조 (기록만, design.md 2장) ----
t = time.time()
sha = {}
procs = {n: subprocess.Popen(["sha256sum", f"{BASE}/{n}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
         for n in SHA if os.path.exists(f"{BASE}/{n}")}
for n, want in SHA.items():
    got = procs[n].communicate()[0].split()[0] if n in procs else None
    sha[n] = dict(got=got, same=got == want)
for n, want in MD5.items():
    got = md5(f"{BASE}/{n}") if os.path.exists(f"{BASE}/{n}") else None
    sha[n] = dict(got=got, same=got == want)
RES["sha"] = dict(files=sha, all_same=all(v["same"] for v in sha.values()), seconds=round(time.time() - t, 1),
                  ref="HF Qwen/Qwen3-14B-Base revision 0b0bd3732e2c374d483664439ea334928b65f304 (H11 vm_get_base.py)")
say(f"sha256 8개 + md5 6개 대조: 모두 같음 {RES['sha']['all_same']} | 다른 파일 {[n for n, v in sha.items() if not v['same']]} | {RES['sha']['seconds']}초")
save()

# ---- 3. 행 (design.md 4장) ----
train = pd.read_csv(f"{COMP}/train.csv")
RES["train_md5_same"] = md5(f"{COMP}/train.csv") == TRAIN_MD5
pos = {s: i for i, s in enumerate(train.id.astype(str))}
ROWS = [pos[s] for s in F0_IDS] + [pos[s] for s in OTHER_IDS]  # noqa: F821 (커널 셀이 정의)
assert len(ROWS) == 1540 and len(set(ROWS)) == 1540 and len(F0_IDS) == 540  # noqa: F821
if SMOKE_ROWS:
    ROWS = ROWS[:SMOKE_ROWS]
TEXTS = train.text.astype(str).values[ROWS].tolist()
NF0 = min(540, len(ROWS))
RES["rows"] = dict(n=len(ROWS), fold0=540, other=1000, train_md5_same=RES["train_md5_same"], smoke_rows=SMOKE_ROWS)
say(f"행 {len(ROWS)}개 (fold 0 540 + fold 1~4 seed 0 1,000) | train.csv md5 같음 {RES['train_md5_same']}")


# ---- 4. 모델 (H11 train_h11_run.py 구조, 학습 함수 없음) ----
class LoRALinear(nn.Module):  # H11 그대로
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        dv = base.weight.device
        self.A = nn.Linear(base.in_features, r, bias=False, device=dv, dtype=torch.float32)
        self.B = nn.Linear(r, base.out_features, bias=False, device=dv, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.B(self.A(self.drop(x.to(self.A.weight.dtype))))
        return self.base(x) + (delta * self.scale).to(x.dtype)


def add_lora(trunk):
    for p in trunk.parameters():
        p.requires_grad_(False)
    n = 0
    for module in list(trunk.modules()):
        for name, child in list(module.named_children()):
            if name in CFG["lora_targets"] and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, CFG["lora_r"], CFG["lora_alpha"], 0.05))
                n += 1
    return n


class StyleClassifier(nn.Module):
    """H11 StyleClassifier와 같은 계산. 다른 점: 은닉 상태·풀링 마스크가 장치 여러 개에 있을 수 있어 깊이마다 장치를 맞추고, 은닉 상태를 돌려줄 수 있음."""

    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)

    def forward(self, input_ids, attention_mask, pool_mask, want_hs=False):
        ctx = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()
        with ctx:
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        dev = self.head.weight.device
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            h = hs[depth]
            m = pool_mask.to(h.device).unsqueeze(-1).float()
            pooled = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
            feats.append(norm(pooled.to(dev)))
        logits = self.head(self.drop(torch.cat(feats, dim=-1)))
        return (logits, hs) if want_hs else logits


def random_state(model):
    """design.md 3장: LoRA A ~ N(0, 0.0225), B ~ N(0, 0.0188), 이름순·seed 42(CPU 생성기). LayerNorm·머리는 seed 42 nn 기본 초기값.
    두 판(F·N)에 같은 값이 얹히도록 CPU에서 만들고 이름으로 복사."""
    g = torch.Generator().manual_seed(CFG["seed"])
    st = {}
    for n, p in sorted(model.named_parameters()):
        if n.endswith(".A.weight"):
            st[n] = torch.randn(p.shape, generator=g) * CFG["lora_a_std"]
        elif n.endswith(".B.weight"):
            st[n] = torch.randn(p.shape, generator=g) * CFG["lora_b_std"]
    torch.manual_seed(CFG["seed"])
    hidden = model.trunk.config.hidden_size
    norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in model.depths)
    head = nn.Linear(hidden * len(model.depths), CFG["K"])
    st.update({f"norms.{k}": v for k, v in norms.state_dict().items()})
    st.update({f"head.{k}": v for k, v in head.state_dict().items()})
    return st


RAND = {}


def apply_random(model):
    if not RAND:
        RAND.update(random_state(model))
        a = [v.std().item() for k, v in RAND.items() if k.endswith(".A.weight")]
        b = [v.std().item() for k, v in RAND.items() if k.endswith(".B.weight")]
        RES["random_init"] = dict(n_A=len(a), n_B=len(b), A_std_median=float(np.median(a)), B_std_median=float(np.median(b)),
                                  head_w_md5=hashlib.md5(RAND["head.weight"].numpy().tobytes()).hexdigest())
        say(f"무작위 LoRA·머리 (seed 42): {RES['random_init']}")
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in RAND.items():
            params[k].data.copy_(v.to(params[k].device, params[k].dtype))
    assert set(RAND) == {n for n, p in model.named_parameters() if p.requires_grad} | {n for n in RAND if n.startswith(("norms.", "head."))}


def trunk_config():
    cfg = AutoConfig.from_pretrained(BASE)
    n_orig = cfg.num_hidden_layers
    cfg.num_hidden_layers = CFG["keep_layers"]
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:CFG["keep_layers"]]
    return cfg, n_orig


def split_device_map(cfg):
    """F: 층 0~12 → GPU 0, 13~26 → GPU 1, 그 밖 최상위 모듈(임베딩·rotary)은 GPU 0, norm은 GPU 1. 이름은 meta 모델에서 읽음."""
    with torch.device("meta"):
        m = AutoModel.from_config(cfg)
    names = [n for n, _ in m.named_children()]
    d0, d1 = (DEVS[0], DEVS[1]) if CPU else (0, 1)
    dm = {}
    for n in names:
        if n == "layers":
            dm.update({f"layers.{i}": (d0 if i <= CFG["split_last_gpu0"] else d1) for i in range(len(m.layers))})
        else:
            dm[n] = d1 if n == "norm" else d0
    del m
    return dm


def build(mode, gpu=None):
    """mode: F(fp16 두 장 나누기, CPU smoke는 fp32) / N(nf4-fp16, GPU gpu 한 장) / B(nf4-bf16, GPU gpu 한 장)."""
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="right")
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"]
    cfg, n_orig = trunk_config()
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    if mode == "F":
        amp = None if CPU else torch.float16
        dm = split_device_map(cfg)
        kw.update(dtype=torch.float32 if CPU else torch.float16)
        if not CPU:  # CPU smoke는 accelerate가 없어 나누기 표(dm)만 만들고 기록함
            kw.update(device_map=dm)
        head_dev = DEVS[1]
    else:
        from transformers import BitsAndBytesConfig
        amp = torch.float16 if mode == "N" else torch.bfloat16
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=amp), dtype=amp, device_map={"": gpu})
        dm = {"": gpu}
        head_dev = DEVS[gpu]
    trunk, linfo = AutoModel.from_pretrained(BASE, **kw)
    t1 = time.time()
    trunk.norm = nn.Identity()
    n_lora = add_lora(trunk)
    depths = [d for d in CFG["depths"] if d <= len(trunk.layers)]
    model = StyleClassifier(trunk, depths, CFG["K"], amp)
    model.norms.to(head_dev)
    model.head.to(head_dev)
    model.eval()
    apply_random(model)
    n4 = 0
    if mode != "F":
        import bitsandbytes as bnb
        n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    layer_dev = sorted({(i, str(next(l.parameters()).device)) for i, l in enumerate(trunk.layers)})
    left = [k for k in linfo["unexpected_keys"] if not (k.startswith("lm_head") or ("layers." in k and int(k.split("layers.")[1].split(".")[0]) >= CFG["keep_layers"]))]
    info = dict(mode=mode, gpu=gpu, n_orig=n_orig, keep=len(trunk.layers), hidden=cfg.hidden_size, n_lora=n_lora, n_linear4bit=n4, trainable=trainable,
                depths=depths, missing=len(linfo["missing_keys"]), unexpected=len(linfo["unexpected_keys"]), unexpected_kept=len(left),
                emb_dtype=str(trunk.embed_tokens.weight.dtype), emb_device=str(trunk.embed_tokens.weight.device), amp=str(amp),
                head_device=str(model.head.weight.device),
                layers_gpu0=[i for i, d in layer_dev if d in ("cuda:0",) or (CPU and i <= CFG["split_last_gpu0"])],
                layers_dev=sorted({d for _, d in layer_dev}),
                split_rule=None if mode != "F" else dict(gpu0=[i for i in range(CFG["keep_layers"]) if dm[f"layers.{i}"] in (0, DEVS[0]) and i <= CFG["split_last_gpu0"]],
                                                         gpu1=[i for i in range(CFG["keep_layers"]) if i > CFG["split_last_gpu0"]],
                                                         others={k: str(v) for k, v in dm.items() if not k.startswith("layers.")}),
                device_map_sample={k: str(v) for k, v in list(dm.items())[:3] + list(dm.items())[-3:]},
                load_s=round(t1 - t0, 1), total_s=round(time.time() - t0, 1),
                alloc_gib=None if CPU else [round(torch.cuda.memory_allocated(i) / 2**30, 3) for i in range(NG)])
    say(f"[{mode}{'' if gpu is None else gpu}] 올림: {info}")
    assert info["missing"] == 0 and not left, f"누락 키 {info['missing']}, 남긴 층의 남는 키 {left[:3]}"
    assert n_lora == EXPECT["n_lora"] and info["keep"] == CFG["keep_layers"], info
    if not CPU:
        assert trainable == EXPECT["trainable"] and cfg.hidden_size == EXPECT["hidden"] and n_orig == EXPECT["layers_orig"], info
        if mode != "F":
            assert n4 == EXPECT["n_linear4bit"], info
    return model, tok, info


# ---- 5. 토큰화·배치 (H11 tokenize_all echo 분기, make_batches 길이순, collate) ----
def tokenize(tok, texts):
    sep = tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    lim = CFG["max_len"] - 1
    out, starts, n_trunc = [], [], 0
    for ids in tok(texts, add_special_tokens=False)["input_ids"]:
        n_trunc += len(ids) > lim
        ids = ids[:lim] or [CFG["pad_id"]]
        out.append(np.asarray([CFG["bos_id"]] + ids + sep + ids, dtype=np.int32))
        starts.append(1 + len(ids) + len(sep))
    return out, np.array(starts), n_trunc, sep


def batches_sorted(ids_list, bs, subset=None):
    idx = np.arange(len(ids_list)) if subset is None else np.asarray(subset)
    lengths = np.array([len(ids_list[i]) for i in idx])
    order = idx[np.argsort(lengths, kind="stable")]
    return [order[i:i + bs] for i in range(0, len(order), bs)]


def batches_budget(ids_list, bs, subset=None, budget=None):
    """design.md 10.1: 길이순 bs행 배치에서 폭(가장 긴 행) x 행 수 > budget이면 반으로 계속 쪼갬. 행 집합·순서는 그대로."""
    budget = budget or CFG["tok_budget"]
    out = []
    for b in batches_sorted(ids_list, bs, subset):
        stack = [b]
        while stack:
            x = stack.pop(0)
            width = max(len(ids_list[i]) for i in x)
            if len(x) > 1 and width * len(x) > budget:
                h = (len(x) + 1) // 2
                stack[:0] = [x[:h], x[h:]]
            else:
                out.append(x)
    return out


def batch_plan(ids_list, bs, subset=None):
    bl = batches_budget(ids_list, bs, subset)
    sizes = [len(b) for b in bl]
    widths = [max(len(ids_list[i]) for i in b) for b in bl]
    return dict(budget=CFG["tok_budget"], n_batches=len(bl), by_size={str(k): sizes.count(k) for k in sorted(set(sizes))},
                max_width_full16=max([w for w, n in zip(widths, sizes) if n == bs] or [0]), max_width=max(widths),
                max_tokens_per_batch=max(w * n for w, n in zip(widths, sizes)))


def collate(ids_list, starts, idx, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), CFG["pad_id"], dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    pool = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, (i, s) in enumerate(zip(idx, seqs)):
        ids[row, :len(s)] = torch.from_numpy(s.astype(np.int64))
        mask[row, :len(s)] = 1
        pool[row, starts[i]:len(s)] = 1
    return ids.to(device), mask.to(device), pool.to(device)


def sync():
    if not CPU:
        for i in range(NG):
            torch.cuda.synchronize(i)


def reset_peaks():
    if not CPU:
        for i in range(NG):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(i)


def peaks():
    if CPU:
        return None
    return dict(alloc_gib=[round(torch.cuda.max_memory_allocated(i) / 2**30, 3) for i in range(NG)],
                reserved_gib=[round(torch.cuda.max_memory_reserved(i) / 2**30, 3) for i in range(NG)],
                free_now_gib=[round(torch.cuda.mem_get_info(i)[0] / 2**30, 3) for i in range(NG)])


class LayerStats:
    """은닉 상태마다(0 = 임베딩 출력, i = i층 출력) 패딩 아닌 토큰의 NaN 수, inf 수, 유한값 최대 |h|."""

    def __init__(self, n):
        self.nan = np.zeros(n, np.int64)
        self.inf = np.zeros(n, np.int64)
        self.maxabs = np.zeros(n, np.float64)
        self.seconds = 0.0

    def update(self, hs, attn):
        t = time.time()
        for i, h in enumerate(hs):
            v = h[attn.to(h.device).bool()]
            fin = torch.isfinite(v)
            self.nan[i] += int(torch.isnan(v).sum())
            self.inf[i] += int(torch.isinf(v).sum())
            self.maxabs[i] = max(self.maxabs[i], float(torch.where(fin, v.abs(), torch.zeros((), dtype=v.dtype, device=v.device)).max().float()))
        self.seconds += time.time() - t

    def summary(self):
        return dict(nan_total=int(self.nan.sum()), inf_total=int(self.inf.sum()), max_abs=float(self.maxabs.max()),
                    argmax_layer=int(self.maxabs.argmax()), fp16_headroom=round(65504.0 / max(self.maxabs.max(), 1e-9), 2),
                    max_abs_by_layer=[round(float(x), 2) for x in self.maxabs], nan_by_layer=self.nan.tolist(), inf_by_layer=self.inf.tolist(),
                    stats_s=round(self.seconds, 1))


INF_HOOK = []


def smoke_inf_hook(model):
    """CPU smoke 전용: 첫 배치에서 5층 출력(은닉 상태 6) 한 값에 inf를 넣음."""
    fired = []

    def hook(mod, args, out):
        if not fired:
            fired.append(1)
            h = out[0] if isinstance(out, tuple) else out
            h[0, 1, 0] = float("inf")
        return out
    INF_HOOK.append(model.trunk.layers[5].register_forward_hook(hook))


@torch.no_grad()
def run_rows(model, ids_list, starts, subset, in_dev, bs, stats=None, tag=""):
    """subset 행을 길이순 배치로 추론. 돌려줌: 로짓(len(subset) x K, subset 순서), 걸린 초(동기화 뒤), 비정상 로짓 행 수."""
    sub = np.arange(len(ids_list)) if subset is None else np.asarray(subset)
    where = {r: j for j, r in enumerate(sub)}
    out = np.zeros((len(sub), CFG["K"]), np.float32)
    sync()
    t = time.time()
    for b in batches_budget(ids_list, bs, sub):
        ids, mask, pool = collate(ids_list, starts, b, in_dev)
        if stats is None:
            logits = model(ids, mask, pool)
            out[[where[r] for r in b]] = logits.float().cpu().numpy()
        else:
            logits, hs = model(ids, mask, pool, want_hs=True)
            out[[where[r] for r in b]] = logits.float().cpu().numpy()
            stats.update(hs, mask)
            del hs
    sync()
    sec = time.time() - t
    bad = int((~np.isfinite(out).all(1)).sum())
    return out, sec, bad


@torch.no_grad()
def longest_probe(model, tok, in_dev, bs, tokens=768):
    """H3k h3k_longest_probe와 같은 가짜 배치(접두 1 + L + 구분 + L, 폭 = tokens) 3회 순전파: 장별 최대 메모리·OOM."""
    sep = tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    lim = min(CFG["max_len"] - 1, (tokens - 1 - len(sep)) // 2)
    width, start = 1 + lim + len(sep) + lim, 1 + lim + len(sep)
    fill = tok(" the", add_special_tokens=False)["input_ids"][0]
    r = dict(bs=bs, tokens=width, oom=False, error=None)
    reset_peaks()
    try:
        ids = torch.full((bs, width), fill, dtype=torch.long, device=in_dev)
        ids[:, 0] = CFG["bos_id"]
        mask, pool = torch.ones_like(ids), torch.zeros_like(ids)
        pool[:, start:] = 1
        ts = []
        for _ in range(3):
            sync()
            t = time.time()
            logits = model(ids, mask, pool)
            sync()
            ts.append(time.time() - t)
        r.update(s_per_batch=round(float(np.mean(ts[1:])), 3), finite=bool(torch.isfinite(logits).all()))
        del ids, mask, pool, logits
    except torch.OutOfMemoryError as e:
        r.update(oom=True, error=str(e).splitlines()[0][:200])
    gc.collect()
    r["peaks"] = peaks()
    reset_peaks()
    return r


def probe_set(model, tok, in_dev, tag):
    """design.md 10.1: 합성 배치 8x768·16x640·16x384. (a)에 드는 것은 probes_rule 둘."""
    out = []
    for bs, tokens in CFG["probes"]:
        r = longest_probe(model, tok, in_dev, bs, tokens)
        r["in_rule"] = (bs, tokens) in CFG["probes_rule"]
        pk = r.get("peaks") or {}
        r["alloc_le_soft"] = None if not pk else bool(max(pk["alloc_gib"]) <= CFG["alloc_soft_gib"])
        say(f"[{tag}] 합성 배치 {bs}x{r['tokens']}: OOM {r['oom']} | 초/배치 {r.get('s_per_batch')} | 최대 메모리 {pk or None} | alloc ≤ {CFG['alloc_soft_gib']} {r['alloc_le_soft']}"
            + (f" | {r['error']}" if r["oom"] else ""))
        out.append(r)
    return out


def alloc_now():
    return None if CPU else [round(torch.cuda.memory_allocated(i) / 2**30, 3) for i in range(NG)]


def free_model(*ms):
    for m in ms:
        del m
    gc.collect()
    if not CPU:
        torch.cuda.empty_cache()


def time_ok(name, est_h):
    if el_h() + est_h > TIME_RULE_H:
        msg = f"시간 규칙: 경과 {el_h():.2f}h + {name} 추정 {est_h:.2f}h > {TIME_RULE_H}h → {name} 안 잼"
        say(msg)
        RES["notes"].append(msg)
        RES["phases"][name] = dict(measured=False, reason="time_rule")
        save()
        return False
    return True


def measure_single(name, model, tok, info, in_dev, ids_list, starts, n_models_parallel=1):
    """F·B: 모델 하나. 합성 배치 셋 → 실제 행(배치 16 + 토큰 예산 쪼갬, OOM이면 8로 한 번 더) → (a)(b)(c)."""
    ph = dict(measured=True, load=info, oom=False)
    ph["probes"] = probe_set(model, tok, in_dev, name)
    ph["oom"] |= any(p["oom"] for p in ph["probes"] if p["in_rule"])
    ph["batching"] = batch_plan(ids_list, CFG["predict_batch_size"])
    say(f"[{name}] 배치 나눔(토큰 예산 {CFG['tok_budget']}): {ph['batching']}")
    st = LayerStats(CFG["keep_layers"] + 1)
    if SMOKE_INF:
        smoke_inf_hook(model)
    reset_peaks()
    try:
        lg, sec, bad = run_rows(model, ids_list, starts, None, in_dev, CFG["predict_batch_size"], st, name)
        bs_used = CFG["predict_batch_size"]
    except torch.OutOfMemoryError as e:
        ph["oom"] = True
        ph["oom_rows"] = str(e).splitlines()[0][:200]
        say(f"[{name}] 실제 행 배치 16(+쪼갬) OOM → 배치 8로 한 번 더 (기록만, (a)는 실패)")
        free_model()
        st = LayerStats(CFG["keep_layers"] + 1)
        reset_peaks()
        lg, sec, bad = run_rows(model, ids_list, starts, None, in_dev, 8, st, name)
        bs_used = 8
    for h in INF_HOOK:
        h.remove()
    INF_HOOK.clear()
    n = len(ids_list)
    ph.update(rows=n, bs=bs_used, seconds=round(sec, 2), s_per_row=round(sec / n, 4), s_per_row_pure=round((sec - st.seconds) / n, 4),
              s_per_row_fold=round(sec / n / n_models_parallel, 4), s_per_row_fold_pure=round((sec - st.seconds) / n / n_models_parallel, 4),
              bad_logit_rows=bad, peaks_rows=peaks(), stats=st.summary())
    ph["overflow"] = bool(st.nan.sum() + st.inf.sum() + bad > 0)
    STATS[f"{name}_logits"] = lg
    STATS[f"{name}_maxabs"], STATS[f"{name}_nan"], STATS[f"{name}_inf"] = st.maxabs, st.nan, st.inf
    say(f"[{name}] 실제 행 {n}개 배치 {bs_used}: {sec:.1f}초 = {ph['s_per_row']}초/행 (통계 뺀 값 {ph['s_per_row_pure']}) | 초/행·fold {ph['s_per_row_fold_pure']} | "
        f"비정상 로짓 {bad}행 | 최대 메모리 {ph['peaks_rows']} | NaN {st.nan.sum()} inf {st.inf.sum()} 최대 |h| {st.maxabs.max():.1f} (층 {st.maxabs.argmax()}) | 넘침 {ph['overflow']}")
    say(f"[{name}] 층별 최대 |h| {[round(float(x), 1) for x in st.maxabs]}")
    return ph


def verdict(ph):
    """design.md 5장 기준: 각 판의 (a) OOM, (b) > 0.6초/행·fold, (c) 넘침. 안 잰 판은 None."""
    if not ph or not ph.get("measured"):
        return None
    s = ph.get("s_per_row_fold_pure")
    return dict(a_oom=bool(ph.get("oom")), b_slow=(s is None or s > CFG["max_s_per_row_fold"]), c_overflow=bool(ph.get("overflow")), s=s,
                ok=(not ph.get("oom")) and s is not None and s <= CFG["max_s_per_row_fold"] and not ph.get("overflow"))


def decide(phases):
    """design.md 5장 결론 규칙. 돌려줌: dict(case, pick, folds, s, kernel_h{6000,4000}, line)."""
    vF, vN, vB = verdict(phases.get("F")), verdict(phases.get("N")), verdict(phases.get("B"))

    def folds(s):
        return int(min(5, math.floor(CFG["budget_14b_h"] * 3600 / (6000 * s)))) if s else 0

    def load_h(name):
        ph = phases.get(name) or {}
        ld = ph.get("load") or {}
        return (ld.get("total_s") or 0) / 3600 * (2 if name == "N" else 1)  # N은 두 장에 하나씩 → 두 번 읽음

    def pack(case, pick, s, note=""):
        k = folds(s) if s else 0
        if k < 1:
            return dict(case=case, pick=None, folds=0, s=s, kernel_h=None,
                        line=f"14B 제출 경로 없음({case}: {pick} 초/행·fold {s} → fold {k}개), S1 결정 요청" + note)
        kh = {n: round(CFG["base_kernel_h"][n] + n * k * s / 3600 + load_h(pick), 2) for n in CFG["rows_hidden"]}
        return dict(case=case, pick=pick, folds=k, s=s, kernel_h=kh,
                    line=f"14B = {dict(F='fp16 두 장 나누기', N='nf4-fp16 한 장에 하나(두 장 동시)', B='nf4-bf16')[pick]}, fold {k}개 "
                         f"(초/행·fold {s}) → 4B + 8B + 14B 커널 전체 약 {kh[6000]}시간(6,000행) / {kh[4000]}시간(4,000행)" + note)

    if vF and vF["ok"]:
        return pack("1 F 통과", "F", vF["s"])
    if vF and not vF["c_overflow"] and vN and vN["ok"]:
        return pack("2 F (a)/(b) 실패, N 통과", "N", vN["s"], " | H11 끝에 nf4 1순위 일치 ≥ 0.98 점검 필요")
    if vF and vF["c_overflow"] and vN and vN["ok"]:
        return pack("3 F (c) 넘침, N 통과", "N", vN["s"], " | H11 끝에 nf4 1순위 일치 ≥ 0.98 점검 필요")
    if vF is None and vN and vN["ok"]:
        return pack("F 안 잼, N 통과", "N", vN["s"], " | F 안 잼(시간 규칙)")
    # 4. 둘 다 통과 못 함
    cands = [(n, v) for n, v in (("F", vF), ("N", vN)) if v and not v["a_oom"] and not v["c_overflow"] and v["s"] is not None]
    if cands:  # (b)만 실패 → 빠른 쪽으로 fold 수를 줄임(전체 어댑터 하나 = fold 1)
        n, v = min(cands, key=lambda x: x[1]["s"])
        return pack("4 (b)만 실패 → fold 줄임", n, v["s"])
    if vB and not vB["a_oom"] and not vB["c_overflow"] and vB["s"] is not None:
        return pack("4 F·N 넘침 → B", "B", vB["s"], " | B는 한 장 실측을 두 장 동시로 나눈 값(추정)")
    return dict(case="4 경로 없음", pick=None, folds=0, s=None, kernel_h=None, line="14B 제출 경로 없음(F·N·B 모두 실패 또는 안 잼), S1 결정 요청")


# ---- 6. 측정 ----
if os.environ.get("H2_DECIDE_ONLY") != "1":
    t = time.time()
    tok0 = AutoTokenizer.from_pretrained(BASE, padding_side="right")
    IDS, STARTS, NTRUNC, SEP = tokenize(tok0, TEXTS)
    RES["tokenize"] = dict(seconds=round(time.time() - t, 2), truncated=int(NTRUNC), sep=list(SEP), max_tokens=int(max(map(len, IDS))),
                           mean_tokens=round(float(np.mean([len(s) for s in IDS])), 1))
    say(f"토큰화 {RES['tokenize']}")
    in0 = DEVS[0]

    # 토크나이저 대조 (design.md 10.3, 기록만)
    def row_md5(a, st):
        return hashlib.md5(np.asarray(a, np.int32).tobytes() + str(int(st)).encode()).hexdigest()

    def tok_check():
        import shutil, tempfile
        n = min(CFG["tok_rows"], len(TEXTS), NF0)
        r = dict(rows=n)
        ids_k, st_k, _, _ = tokenize(tok0, TEXTS[:n])
        md5_k = [row_md5(a, b) for a, b in zip(ids_k, st_k)]
        h11cfg, h11md5 = globals().get("H11_TOKCFG"), globals().get("H11_TOK_MD5")
        kcfg = json.load(open(f"{BASE}/tokenizer_config.json"))
        if h11cfg is not None:
            hcfg = json.loads(h11cfg)
            r["config_diff_keys"] = sorted(k for k in set(kcfg) | set(hcfg) if kcfg.get(k) != hcfg.get(k))
            r["h11_cfg_md5"] = hashlib.md5(h11cfg.encode()).hexdigest()
            tmp = Path(tempfile.mkdtemp(prefix="tok_h11_"))
            for f in os.listdir(BASE):
                if f.endswith((".json", ".txt")) and not f.startswith("model"):
                    shutil.copy2(f"{BASE}/{f}", tmp / f)
            (tmp / "tokenizer_config.json").write_text(h11cfg)
            tok_h = AutoTokenizer.from_pretrained(tmp, padding_side="right")
            ids_h, st_h, _, sep_h = tokenize(tok_h, TEXTS[:n])
            diff_a = [i for i in range(n) if not (np.array_equal(ids_k[i], ids_h[i]) and st_k[i] == st_h[i])]
            r["A_same_rows"], r["A_diff_rows"] = n - len(diff_a), diff_a[:20]
            r["A_bos_pad"] = dict(kaggle=[tok0.bos_token_id, tok0.pad_token_id, tok0.eos_token_id], h11=[tok_h.bos_token_id, tok_h.pad_token_id, tok_h.eos_token_id])
            shutil.rmtree(tmp, ignore_errors=True)
        if h11md5 is not None:
            m = min(n, len(h11md5))
            diff_b = [i for i in range(m) if md5_k[i] != h11md5[i]]
            r["B_rows"], r["B_same_rows"], r["B_diff_rows"] = m, m - len(diff_b), diff_b[:20]
            r["B_ref"] = globals().get("H11_TOK_REF")
        r["all_same"] = (r.get("A_same_rows") == n) and (r.get("B_same_rows") == r.get("B_rows"))
        return r

    try:
        RES["tok_check"] = tok_check()
    except Exception as e:
        RES["tok_check"] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
    say(f"토크나이저 대조(200행, 기록만): {RES['tok_check']}")
    save()

    # F: 함수 안에서 올리고 재고 내림 (design.md 10.2). F2는 2차에서 안 잼.
    RES["phases"]["F2"] = dict(measured=False, reason="2차에서 안 잼 (design.md 10.2)")

    def phase_F():
        mF = None
        try:
            mF, tokF, infoF = build("F")
            RES["phases"]["F"] = measure_single("F", mF, tokF, infoF, in0, IDS, STARTS)
        except Exception as e:
            RES["phases"]["F"] = dict(measured=True, oom=isinstance(e, torch.OutOfMemoryError), overflow=False, s_per_row_fold_pure=None,
                                      error=f"{type(e).__name__}: {str(e)[:400]}")
            say(f"[F] 실패: {RES['phases']['F']}")
        del mF
        save()

    if time_ok("F", 0.5):
        phase_F()
        gc.collect()
        free_model()
        RES["free_after_F"] = dict(alloc_gib=alloc_now(), ok=None if CPU else all(x <= CFG["free_tol_gib"] for x in alloc_now()))
        say(f"F 내린 뒤 장별 alloc {RES['free_after_F']}" + ("" if RES["free_after_F"]["ok"] in (True, None) else " → F 덜 내림 (N 결과에 붙임)"))
        save()

    # N: nf4-fp16 GPU마다 하나, 두 스레드가 같은 행을 동시에
    if CPU:
        RES["phases"]["N"] = dict(measured=False, reason="CPU smoke (nf4는 GPU만)")
    elif not str(RES.get("bitsandbytes", "")).startswith("0."):
        RES["phases"]["N"] = dict(measured=False, reason=f"bitsandbytes 없음 {RES.get('bitsandbytes')}")
    elif time_ok("N", 0.6):
        models = {}
        try:
            for g in (0, 1):
                with torch.cuda.device(g):  # bitsandbytes 커널은 현재 장치를 씀 (H3s와 같이 장치마다 맞춤)
                    models[g] = build("N", g)
            ph = dict(measured=True, load={"total_s": round(sum(m[2]["total_s"] for m in models.values()) / 2, 1), "per_gpu": [models[g][2] for g in (0, 1)]},
                      oom=False)
            ph["free_after_F"] = RES.get("free_after_F")
            ph["alloc_after_load_gib"] = alloc_now()
            say(f"[N] 두 장에 하나씩 올림: 읽기 {ph['load']['total_s']}초(장 평균), 장별 alloc {ph['alloc_after_load_gib']}")
            ph["probes"] = []
            for g in (0, 1):
                with torch.cuda.device(g):
                    ph["probes"].append(probe_set(models[g][0], models[g][1], DEVS[g], f"N{g}"))
            ph["oom"] = any(p["oom"] for pg in ph["probes"] for p in pg if p["in_rule"])
            ph["batching"] = batch_plan(IDS, CFG["predict_batch_size"])
            res = {}

            def n_worker(g, bs):
                try:
                    torch.cuda.set_device(DEVS[g])
                    st = LayerStats(CFG["keep_layers"] + 1)
                    lg, sec, bad = run_rows(models[g][0], IDS, STARTS, None, DEVS[g], bs, st, f"N{g}")
                    res[g] = dict(lg=lg, sec=sec, bad=bad, st=st)
                except torch.OutOfMemoryError as e:
                    res[g] = dict(oom=str(e).splitlines()[0][:200])
                except Exception as e:
                    res[g] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")

            def run_both(bs):
                res.clear()
                reset_peaks()
                t = time.time()
                th = [threading.Thread(target=n_worker, args=(g, bs)) for g in (0, 1)]
                [x.start() for x in th]
                [x.join() for x in th]
                return time.time() - t

            wall = run_both(CFG["predict_batch_size"])
            bs_used = CFG["predict_batch_size"]
            if any("oom" in r for r in res.values()):
                ph["oom"] = True
                ph["oom_rows"] = {g: r.get("oom") for g, r in res.items()}
                say(f"[N] 실제 행 배치 16(+쪼갬) OOM {ph['oom_rows']} → 배치 8로 한 번 더 (기록만)")
                free_model()
                wall = run_both(8)
                bs_used = 8
            errs = {g: r["error"] for g, r in res.items() if "error" in r}
            assert not errs and len(res) == 2 and all("lg" in r for r in res.values()), f"N 스레드 실패 {errs or res.keys()}"
            n = len(IDS)
            st0, st1 = res[0]["st"], res[1]["st"]
            stats_s = max(st0.seconds, st1.seconds)
            ph.update(rows=n, bs=bs_used, wall_s=round(wall, 2), per_gpu_s=[round(res[g]["sec"], 2) for g in (0, 1)],
                      per_gpu_s_per_row=[round(res[g]["sec"] / n, 4) for g in (0, 1)],
                      s_per_row_fold=round(wall / n / 2, 4), s_per_row_fold_pure=round((wall - stats_s) / n / 2, 4),
                      bad_logit_rows=[res[g]["bad"] for g in (0, 1)], peaks_rows=peaks(), stats=[st0.summary(), st1.summary()])
            ph["overflow"] = bool(sum(r["st"].nan.sum() + r["st"].inf.sum() + r["bad"] for r in res.values()) > 0)
            for g in (0, 1):
                STATS[f"N{g}_logits"] = res[g]["lg"]
                STATS[f"N{g}_maxabs"], STATS[f"N{g}_nan"], STATS[f"N{g}_inf"] = res[g]["st"].maxabs, res[g]["st"].nan, res[g]["st"].inf
            agree = {}
            if "F_logits" in STATS:
                agree["F_vs_N0"] = float((STATS["F_logits"].argmax(1) == res[0]["lg"].argmax(1)).mean())
            agree["N0_vs_N1"] = float((res[0]["lg"].argmax(1) == res[1]["lg"].argmax(1)).mean())
            ph["argmax_agree"] = agree
            say(f"[N] 실제 행 {n}개 x 2장 동시, 배치 {bs_used}: 벽시계 {wall:.1f}초, 장별 {ph['per_gpu_s']}초 → 초/행·fold {ph['s_per_row_fold_pure']} "
                f"(통계 포함 {ph['s_per_row_fold']}) | 비정상 로짓 {ph['bad_logit_rows']} | 최대 메모리 {ph['peaks_rows']} | "
                f"NaN {[int(r['st'].nan.sum()) for r in res.values()]} inf {[int(r['st'].inf.sum()) for r in res.values()]} "
                f"최대 |h| {[round(float(r['st'].maxabs.max()), 1) for r in res.values()]} | 넘침 {ph['overflow']} | 1순위 일치 {agree}")
            say(f"[N] 층별 최대 |h| GPU 0 {[round(float(x), 1) for x in st0.maxabs]}")
            RES["phases"]["N"] = ph
        except Exception as e:
            RES["phases"]["N"] = dict(measured=True, oom=isinstance(e, torch.OutOfMemoryError), overflow=False, s_per_row_fold_pure=None,
                                      error=f"{type(e).__name__}: {str(e)[:400]}")
            say(f"[N] 실패: {RES['phases']['N']}")
        for g in list(models):
            models[g] = None
        models.clear()
        free_model()
        save()

    # B: F와 N이 모두 넘칠 때만 (nf4-bf16 한 장, fold 0 앞 160행)
    vF, vN = verdict(RES["phases"].get("F")), verdict(RES["phases"].get("N"))
    if not CPU and vF and vN and vF["c_overflow"] and vN["c_overflow"] and time_ok("B", 0.3):
        try:
            torch.cuda.set_device(DEVS[0])
            mB, tokB, infoB = build("B", 0)
            sub_ids = IDS[:CFG["b_rows"]]
            RES["phases"]["B"] = measure_single("B", mB, tokB, infoB, DEVS[0], sub_ids, STARTS[:CFG["b_rows"]], n_models_parallel=2)
            RES["phases"]["B"]["note"] = "한 장 실측 / 2 = 두 장 동시 가정(추정)"
            free_model(mB)
        except Exception as e:
            RES["phases"]["B"] = dict(measured=True, oom=isinstance(e, torch.OutOfMemoryError), overflow=False, s_per_row_fold_pure=None,
                                      error=f"{type(e).__name__}: {str(e)[:400]}")
        save()
    elif "B" not in RES["phases"]:
        RES["phases"]["B"] = dict(measured=False, reason="F·N 모두 넘침이 아님(조건부 판)")

# ---- 7. 결론 ----
if os.environ.get("H2_FAKE_PHASES"):  # CPU smoke 전용: 결론 규칙 표(design.md 5장) 경우를 가짜 값으로 점검
    RES["phases"] = json.loads(os.environ["H2_FAKE_PHASES"])
D = decide(RES["phases"])
RES["verdicts"] = {k: verdict(RES["phases"].get(k)) for k in ("F", "N", "B")}
RES["decision"] = D
save()
vF, vN = RES["verdicts"]["F"], RES["verdicts"]["N"]


def _v(v):
    return "안 잼" if v is None else f"OOM {v['a_oom']}, 초/행·fold {v['s']}, 넘침 {v['c_overflow']}"


say(f"판정 입력: v16-H2 결론 = {D['line']} | F({_v(vF)}) | N({_v(vN)}) | sha 같음 {RES['sha']['all_same']} | 경우 {D['case']}"
    f" | 2차: 토큰 예산 {CFG['tok_budget']} | 토크나이저 200행 같음 {(RES.get('tok_check') or {}).get('all_same')} | F 내린 뒤 alloc {(RES.get('free_after_F') or {}).get('alloc_gib')}")
say(f"== H2 DONE == {el_h():.3f}시간")
