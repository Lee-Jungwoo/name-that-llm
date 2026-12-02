# S2 실현성 점검 (design.md 4.3절): Qwen3-4B-Base 앞 18층 + v9 LoRA(r16, q·k·v·o) + 3칸 머리, bf16, echo, 이 PC RTX 3060.
# v12-H6 노트북 셀 18의 LoRALinear·StyleClassifier를 그대로 옮겨 마이크로 배치 후보별 최대 메모리·s/스텝(실효 배치 9)을 잽니다.
# 후보는 FEAS_CANDS(쉼표)로 하나씩 새 프로세스에서 잽니다(OOM 뒤 메모리 조각 영향 없앰).
# 입력 길이는 3자 짝 파일 지문 표본(echo 뒤 길이 분포)과 가장 긴 지문(echo 768토큰). 학습 결과는 저장하지 않습니다.
import math, os, sys, time, json
import numpy as np, pandas as pd, torch
from torch import nn

BASE = os.environ.get("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-4B-Base")
torch.cuda.set_per_process_memory_fraction(10.5 / (torch.cuda.get_device_properties(0).total_memory / 2**30))


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.B(self.A(self.drop(x.to(self.A.weight.dtype))))
        return self.base(x) + (delta * self.scale).to(x.dtype)


class StyleClassifier(nn.Module):
    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)

    def forward(self, input_ids, attention_mask, pool_mask):
        with torch.autocast("cuda", dtype=self.amp_dtype):
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        mask = pool_mask.unsqueeze(-1).float()
        feats = [norm((out.hidden_states[d].float() * mask).sum(1) / mask.sum(1).clamp(min=1)) for d, norm in zip(self.depths, self.norms)]
        return self.head(self.drop(torch.cat(feats, -1)))


from transformers import AutoConfig, AutoModel, AutoTokenizer
import transformers
transformers.logging.set_verbosity_error()
tok = AutoTokenizer.from_pretrained(BASE, padding_side="right")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
mc = AutoConfig.from_pretrained(BASE)
print(f"config model_type {mc.model_type} hidden {mc.hidden_size} 층 {mc.num_hidden_layers} vocab {mc.vocab_size} pad {tok.pad_token!r} {tok.pad_token_id} bos {tok.bos_token_id}")
mc.num_hidden_layers, mc.use_cache = 18, False
if getattr(mc, "layer_types", None) is not None:
    mc.layer_types = mc.layer_types[:18]
t0 = time.time()
trunk = AutoModel.from_pretrained(BASE, config=mc, dtype=torch.bfloat16, attn_implementation="sdpa")
trunk.norm = nn.Identity()
for p in trunk.parameters():
    p.requires_grad_(False)
n = 0
for m in list(trunk.modules()):
    for name, ch in list(m.named_children()):
        if name in ("q_proj", "k_proj", "v_proj", "o_proj") and isinstance(ch, nn.Linear):
            setattr(m, name, LoRALinear(ch, 16, 32, 0.05)); n += 1
model = StyleClassifier(trunk, [2, 4, 6, 9, 12, 15, 18], 3, torch.bfloat16).cuda()
print(f"읽기 {time.time() - t0:.0f}초, LoRA 층 {n}, 학습 파라미터 {sum(p.numel() for p in model.parameters() if p.requires_grad):,}, "
      f"GPU 가중치 {torch.cuda.memory_allocated() / 2**30:.2f}GiB")

tri = pd.read_parquet("data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet")
texts = tri["text"].sample(2000, random_state=0).tolist()
sep = tok("\n\n", add_special_tokens=False)["input_ids"]
enc = tok(texts, truncation=True, max_length=384, add_special_tokens=False)["input_ids"]
L = np.array([2 * len(e) + len(sep) for e in enc])
print(f"3자 짝 표본 2,000행 echo 길이 평균 {L.mean():.1f} 중앙 {np.median(L):.0f} 99% {np.percentile(L, 99):.0f} 최대 {L.max()} | 384 잘림 {np.mean([len(e) >= 384 for e in enc]):.4f}")
longest = enc[int(np.argmax(L))]


def batch(ids_rows):
    seqs = [np.array(e + sep + e) for e in ids_rows]
    w = max(map(len, seqs))
    ids = torch.full((len(seqs), w), tok.pad_token_id); am = torch.zeros((len(seqs), w), dtype=torch.long); pm = am.clone()
    for i, (e, s) in enumerate(zip(ids_rows, seqs)):
        ids[i, :len(s)] = torch.from_numpy(s); am[i, :len(s)] = 1; pm[i, len(e) + len(sep):len(s)] = 1
    return ids.cuda(), am.cuda(), pm.cuda()


params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-5)
res = {}
rng = np.random.default_rng(0)
CANDS = {"P1": (3, 3, False), "P2": (9, 1, True), "P3": (1, 9, False), "P4": (3, 3, True)}
for name in os.environ.get("FEAS_CANDS", "P1,P2,P3,P4").split(","):
    bs, acc, gc = CANDS[name]
    if gc:
        model.trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif getattr(model.trunk, "is_gradient_checkpointing", False):
        model.trunk.gradient_checkpointing_disable()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(2):  # 가장 긴 지문 배치
            ids, am, pm = batch([longest] * bs)
            loss = nn.functional.cross_entropy(model(ids, am, pm).float(), torch.zeros(bs, dtype=torch.long, device="cuda"))
            loss.backward(); opt.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_allocated() / 2**30
        ts = []
        for step in range(13):
            torch.cuda.synchronize(); t = time.time()
            for _ in range(acc):
                rows = [enc[i] for i in rng.choice(len(enc), bs)]
                ids, am, pm = batch(rows)
                loss = nn.functional.cross_entropy(model(ids, am, pm).float(), torch.zeros(bs, dtype=torch.long, device="cuda")) / acc
                loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); ts.append(time.time() - t)
        res[name] = dict(bs=bs, accum=acc, gc=gc, peak_gib=round(peak, 2), s_per_step=round(float(np.mean(ts[3:])), 3))
    except torch.OutOfMemoryError as e:
        res[name] = dict(bs=bs, accum=acc, gc=gc, oom=True)
        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    print(name, res[name], flush=True)

model.eval()
with torch.no_grad():
    torch.cuda.synchronize(); t = time.time(); m = 0
    for i in range(0, 480, 16):
        ids, am, pm = batch(enc[i:i + 16]); model(ids, am, pm); m += len(ids)
    torch.cuda.synchronize()
print(f"추론 (배치 16, 무작위 순서) {m / (time.time() - t):.1f}행/초")
print(json.dumps(res, ensure_ascii=False))
