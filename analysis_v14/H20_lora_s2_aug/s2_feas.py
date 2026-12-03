# S2 실현성 점검 (design.md 4.3절): v9 LoRA(Qwen3-4B-Base 앞 18층, r16, q·k·v·o, 18칸 머리)를 이 PC RTX 3060에서 Stage 2로 돌릴 수 있는지.
# 1) 백본 일치: v9 Stage 1 가중치(out/v9/ntl_lora_v9_stage1.pt)를 이 PC 백본에 얹어 fold 0 540행 Stage-1만 BA (v9 로그 0.5611, H12 T2).
# 2) 마이크로 배치 후보별 최대 메모리·s/스텝 (실효 배치 8 = v9 4 × 2, fp16 + GradScaler, train 지문 가장 긴 배치 + fold 0 학습 행 무작위 배치).
# 학습 결과는 저장하지 않습니다. 사용: FEAS_PREC=fp16|bf16 FEAS_CANDS=A,B,C,D python analysis_v14/H20_lora_s2_aug/s2_feas.py
import json, math, os, time
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score

BASE = os.environ.get("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-4B-Base")
PREC = os.environ.get("FEAS_PREC", "fp16")
DT = torch.float16 if PREC == "fp16" else torch.bfloat16
torch.cuda.set_per_process_memory_fraction(10.5 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
DEPTHS = [2, 4, 6, 9, 12, 15, 18]


class LoRALinear(nn.Module):  # v9 셀 그대로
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


class StyleClassifier(nn.Module):  # v9 셀 그대로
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
print(f"[{PREC}] config model_type {mc.model_type} hidden {mc.hidden_size} 층 {mc.num_hidden_layers} vocab {mc.vocab_size} "
      f"pad {tok.pad_token!r} {tok.pad_token_id} bos {tok.bos_token_id}", flush=True)
mc.num_hidden_layers, mc.use_cache = 18, False
if getattr(mc, "layer_types", None) is not None:
    mc.layer_types = mc.layer_types[:18]
t0 = time.time()
trunk = AutoModel.from_pretrained(BASE, config=mc, dtype=DT, attn_implementation="sdpa")
trunk.norm = nn.Identity()
for p in trunk.parameters():
    p.requires_grad_(False)
n = 0
for m in list(trunk.modules()):
    for name, ch in list(m.named_children()):
        if name in ("q_proj", "k_proj", "v_proj", "o_proj") and isinstance(ch, nn.Linear):
            setattr(m, name, LoRALinear(ch, 16, 32, 0.05)); n += 1
model = StyleClassifier(trunk, DEPTHS, 18, DT).cuda()
ck = torch.load("out/v9/ntl_lora_v9_stage1.pt", map_location="cpu", weights_only=False)
miss = model.load_state_dict(ck["state"], strict=False)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"읽기 {time.time() - t0:.0f}초, LoRA 층 {n}, 학습 파라미터 {n_train:,}, v9 Stage 1 키 {len(ck['state'])}개 얹음 "
      f"(남는 키 {len(miss.unexpected_keys)}), GPU 가중치 {torch.cuda.memory_allocated() / 2**30:.2f}GiB", flush=True)
LABELS = list(ck["labels"])

train = pd.read_csv("data/name-that-llm/train.csv")
fold = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)["fold"]
y = np.array([LABELS.index(m) for m in train.model])
sep = tok("\n\n", add_special_tokens=False)["input_ids"]
enc = tok(train.text.tolist(), truncation=True, max_length=384, add_special_tokens=False)["input_ids"]
L = np.array([2 * len(e) + len(sep) for e in enc])
print(f"train 2,699행 echo 길이 평균 {L.mean():.1f} 중앙 {np.median(L):.0f} 99% {np.percentile(L, 99):.0f} 최대 {L.max()} | "
      f"384 잘림 {np.mean([len(e) >= 384 for e in enc]):.4f}", flush=True)


def batch(ids_rows):
    seqs = [np.array(e + sep + e) for e in ids_rows]
    w = max(map(len, seqs))
    ids = torch.full((len(seqs), w), tok.pad_token_id); am = torch.zeros((len(seqs), w), dtype=torch.long); pm = am.clone()
    for i, (e, s) in enumerate(zip(ids_rows, seqs)):
        ids[i, :len(s)] = torch.from_numpy(s); am[i, :len(s)] = 1; pm[i, len(e) + len(sep):len(s)] = 1
    return ids.cuda(), am.cuda(), pm.cuda()


# 1) Stage-1만 fold 0 BA (백본 일치 점검)
model.eval()
f0 = np.where(fold == 0)[0]
order = f0[np.argsort(L[f0])]
out = np.zeros((len(train), 18), dtype=np.float32)
torch.cuda.synchronize(); t = time.time()
with torch.no_grad():
    for i in range(0, len(order), 16):
        b = order[i:i + 16]
        out[b] = model(*batch([enc[j] for j in b])).float().cpu().numpy()
torch.cuda.synchronize()
ba = balanced_accuracy_score(y[f0], out[f0].argmax(1))
print(f"Stage-1만 fold 0 BA {ba:.4f} (v9 로그 0.5611, 허용 ±0.003) -> {abs(ba - 0.5611) <= 0.003} | 추론 {len(f0) / (time.time() - t):.1f}행/초 "
      f"(배치 16, 길이순)", flush=True)

# 2) 메모리·속도 탐침: 후보 (마이크로 배치, 누적, gradient checkpointing), 실효 8
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-12)  # 측정만 (가중치가 거의 안 움직임)
scaler = torch.amp.GradScaler("cuda", enabled=DT == torch.float16)
CANDS = {"A": (4, 2, False), "B": (2, 4, False), "C": (1, 8, False), "D": (4, 2, True)}
longest = [enc[i] for i in np.argsort(-L)[:8]]
tr0 = np.where(fold != 0)[0]
rng = np.random.default_rng(0)
res = {}
model.train()
for name in os.environ.get("FEAS_CANDS", "A,B,C,D").split(","):
    bs, acc, gc_on = CANDS[name]
    if gc_on:
        model.trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif getattr(model.trunk, "is_gradient_checkpointing", False):
        model.trunk.gradient_checkpointing_disable()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(2):  # 가장 긴 지문 8행을 마이크로 배치로
            for j in range(0, 8, bs):
                loss = F.cross_entropy(model(*batch(longest[j:j + bs])), torch.zeros(bs, dtype=torch.long, device="cuda")) / acc
                scaler.scale(loss).backward()
            opt.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_allocated() / 2**30
        ts = []
        for step in range(15):  # v9처럼 길이 비슷한 행끼리 묶인 마이크로 배치 (무작위 시작점 + 길이 정렬 이웃)
            torch.cuda.synchronize(); t = time.time()
            srt = tr0[np.argsort(L[tr0])]
            s0 = rng.integers(0, len(srt) - 8)
            rows = srt[s0:s0 + 8]
            for j in range(0, 8, bs):
                b = rows[j:j + bs]
                loss = F.cross_entropy(model(*batch([enc[i] for i in b])), torch.as_tensor(y[b], device="cuda"), label_smoothing=0.05) / acc
                scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); ts.append(time.time() - t)
        res[name] = dict(bs=bs, accum=acc, gc=gc_on, peak_gib=round(peak, 2), s_per_step=round(float(np.mean(ts[3:])), 3))
    except torch.OutOfMemoryError:
        res[name] = dict(bs=bs, accum=acc, gc=gc_on, oom=True)
        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    print(name, res[name], flush=True)
print(json.dumps(dict(prec=PREC, stage1_fold0_ba=round(float(ba), 4), probe=res), ensure_ascii=False))
