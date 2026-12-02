# S2 실현성 점검 (v14-H6 design.md 3.3절 근거, GPU 약 10분, P0 4시간 예산에 셈):
# gemma-4-E4B 언어 모델 앞 18층만 GPU에 올리고(임베딩 두 표는 CPU), v9 LoRA 틀(echo, 깊이 탭, LoRA q·k·v·o)로
# 마이크로 배치 후보별 최대 메모리와 s/스텝을 잽니다. 결과는 판정에 쓰지 않고 시간 추정에만 씁니다.
# 실행: /home/linux/jw/venv-ntl/bin/python analysis_v14/H6_gemma_lora/s2_feas.py
import json, math, time, gc, sys
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

import os
BASE = os.environ.get("NTL_BASE_MODEL", "/home/linux/jw/models/gemma-4-E4B")  # 저장소 밖에 둠 (rsync에 섞이지 않게)
KEEP, DEPTHS = 18, [2, 4, 6, 9, 12, 15, 18]
dev = torch.device("cuda:0")
torch.manual_seed(0)

full = AutoConfig.from_pretrained(BASE)
tc = full.text_config
ple = tc.hidden_size_per_layer_input
d = tc.to_dict()
d.update(num_hidden_layers=KEEP, layer_types=tc.layer_types[:KEEP], num_kv_shared_layers=0, use_cache=False)
d.pop("per_layer_config", None)
cfg = type(tc)(**d)
cfg._attn_implementation = "sdpa"
print("kv_sharing_modes", cfg.kv_sharing_modes[:KEEP])
with torch.device("meta"):
    trunk = Gemma4TextModel(cfg)
sd = {}
pre = "model.language_model."
with safe_open(f"{BASE}/model.safetensors", "pt") as f:
    for k in f.keys():
        if not k.startswith(pre):
            continue
        name = k[len(pre):]
        if name.startswith("layers."):
            if int(name.split(".")[1]) >= KEEP:
                continue
        if name == "embed_tokens_per_layer.weight":
            sd[name] = f.get_slice(k)[:, : KEEP * ple]
        elif name == "per_layer_model_projection.weight":
            sd[name] = f.get_slice(k)[: KEEP * ple, :]
        else:
            sd[name] = f.get_tensor(k)
res = trunk.load_state_dict(sd, strict=False, assign=True)
print("missing", res.missing_keys[:10], "unexpected", res.unexpected_keys[:10])
# 메타 텐서로 남은 버퍼(rotary inv_freq 등) 다시 만들기
trunk.rotary_emb = type(trunk.rotary_emb)(cfg)
for e in (trunk.embed_tokens, trunk.embed_tokens_per_layer):
    e.embed_scale = torch.tensor(e.scalar_embed_scale)
for n, b in trunk.named_buffers():
    assert not b.is_meta, n
for n, p in trunk.named_parameters():
    assert not p.is_meta, n
trunk = trunk.to(torch.bfloat16)
emb, emb_ple = trunk.embed_tokens, trunk.embed_tokens_per_layer  # CPU에 둠
trunk.embed_tokens, trunk.embed_tokens_per_layer = None, None
trunk.norm = nn.Identity()


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5)); nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.B(self.A(self.drop(x.to(self.A.weight.dtype)))) * self.scale).to(x.dtype)


for p in trunk.parameters():
    p.requires_grad_(False)
n = 0
for m in list(trunk.modules()):
    for name, ch in list(m.named_children()):
        if name in ("q_proj", "k_proj", "v_proj", "o_proj") and isinstance(ch, nn.Linear):
            setattr(m, name, LoRALinear(ch)); n += 1
print("LoRA 층", n)
trunk.to(dev)


class Clf(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = trunk
        self.norms = nn.ModuleList(nn.LayerNorm(tc.hidden_size) for _ in DEPTHS)
        self.head = nn.Linear(tc.hidden_size * len(DEPTHS), 18)
        self.drop = nn.Dropout(0.1)

    def forward(self, ids, mask, pool):
        ids_cpu = ids.cpu()
        with torch.no_grad():
            ie = emb(ids_cpu).to(dev, non_blocking=True)
            pl = emb_ple(ids_cpu).reshape(*ids.shape, KEEP, ple).to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.trunk(inputs_embeds=ie, per_layer_inputs=pl, attention_mask=mask, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        mk = pool.unsqueeze(-1).float()
        feats = [nm((hs[dd].float() * mk).sum(1) / mk.sum(1).clamp(min=1)) for dd, nm in zip(DEPTHS, self.norms)]
        return self.head(self.drop(torch.cat(feats, -1)))


model = Clf().to(dev)
print("hidden_states 개수 확인용 1회:", end=" ")
tok = AutoTokenizer.from_pretrained(BASE)
with torch.no_grad():
    x = torch.tensor([[2, 9259, 1902]], device=dev)
    o = model.trunk(inputs_embeds=emb(x.cpu()).to(dev), per_layer_inputs=emb_ple(x.cpu()).reshape(1, 3, KEEP, ple).to(dev),
                    attention_mask=torch.ones_like(x), output_hidden_states=True, use_cache=False)
    print(len(o.hidden_states))
print(f"GPU 가중치 뒤 메모리 {torch.cuda.memory_allocated() / 2**30:.2f}GiB")

# 실제 Stage 1 길이 분포 흉내: train 지문으로 echo 입력
train = pd.read_csv("data/name-that-llm/train.csv")
enc = tok(train.text.astype(str).tolist(), add_special_tokens=False, truncation=True, max_length=384)["input_ids"]
seqs = [[2] + e + [108] + e for e in enc]
starts = [1 + len(e) + 1 for e in enc]
lengths = np.array([len(s) for s in seqs])
print("echo 길이 평균", lengths.mean(), "최대", lengths.max())


def collate(idx):
    w = max(len(seqs[i]) for i in idx)
    ids = torch.zeros((len(idx), w), dtype=torch.long); mask = torch.zeros_like(ids); pool = torch.zeros_like(ids)
    for r, i in enumerate(idx):
        s = seqs[i]; ids[r, :len(s)] = torch.tensor(s); mask[r, :len(s)] = 1; pool[r, starts[i]:len(s)] = 1
    return ids.to(dev), mask.to(dev), pool.to(dev)


params = [p for p in model.parameters() if p.requires_grad]
print("학습 파라미터", sum(p.numel() for p in params))
rng = np.random.default_rng(0)
results = []
for name, bs, acc, ck in [("Q1", 4, 2, False), ("Q2", 2, 4, False), ("Q3", 8, 1, True), ("Q4", 4, 2, True)]:
    if ck:
        trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        trunk.gradient_checkpointing_disable()
    opt = torch.optim.AdamW(params, lr=1e-5)
    r = dict(name=name, bs=bs, acc=acc, ckpt=ck)
    try:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        longest = np.argsort(-lengths)[:bs]
        for _ in range(2):
            loss = F.cross_entropy(model(*collate(longest)), torch.zeros(bs, dtype=torch.long, device=dev))
            (loss / acc).backward()
        torch.cuda.synchronize(); r["peak_longest_gib"] = torch.cuda.max_memory_allocated() / 2**30
        opt.zero_grad(set_to_none=True)
        # 무작위 배치 (Stage 1처럼 50배치 묶음 안 길이 정렬)
        order = rng.permutation(len(seqs))
        chunks = []
        for i in range(0, len(order), bs * 50):
            c = order[i:i + bs * 50]; c = c[np.argsort(lengths[c])]
            chunks += [c[j:j + bs] for j in range(0, len(c), bs)]
        rng.shuffle(chunks)
        times, bi = [], 0
        for _ in range(15):
            torch.cuda.synchronize(); t = time.time()
            for _ in range(acc):
                b = chunks[bi]; bi += 1
                loss = F.cross_entropy(model(*collate(b)), torch.zeros(len(b), dtype=torch.long, device=dev))
                assert torch.isfinite(loss)
                (loss / acc).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); times.append(time.time() - t)
        r["s_per_step"] = float(np.mean(times[3:])); r["peak_all_gib"] = torch.cuda.max_memory_allocated() / 2**30
    except torch.cuda.OutOfMemoryError as e:
        r["oom"] = True
    del opt; gc.collect(); torch.cuda.empty_cache(); model.zero_grad(set_to_none=True)
    print(json.dumps(r), flush=True)
    results.append(r)
# 추론 속도 (배치 16, no_grad)
model.eval(); trunk.gradient_checkpointing_disable()
order = np.argsort(lengths)
torch.cuda.synchronize(); t = time.time(); nrow = 0
with torch.no_grad():
    for i in range(0, 800, 16):
        b = order[::3][i:i + 16]
        model(*collate(b)); nrow += len(b)
torch.cuda.synchronize()
print(f"추론 {nrow / (time.time() - t):.1f}행/초 (bf16, 배치 16)")
json.dump(results, open("out/v14/H6/s2_feas.json", "w"), indent=1)
print("S2 FEAS DONE")
