"""실험 14-H20 GPU 학습 (design.md 2장·3.3·4장·6.1·7장): LoRA v9 Stage 2 (+ 외부 행 E, 가중 0.5, 사전 보정 b(k)).

틀: analysis_v14/H13_fg3_expert/train_h13.py (v9 셀을 이 PC로 옮긴 것)에서 LoRALinear·add_lora·StyleClassifier·collate·
trainable_state를 가져오고, 다음을 바꿨습니다.
  - 머리 18칸 (라벨 순서 = v9 Stage 1 ck["labels"] = analysis_v4/oof_v4.npz labels).
  - 몸통 fp16 + fp16 autocast + GradScaler (3060에서도 강제, v9 Colab T4와 같음). sdpa.
  - v9 Stage 1 가중치(out/v9/ntl_lora_v9_stage1.pt)를 strict=False로 얹음 (남는 키 0, 학습 파라미터 160개 모두 덮음).
  - 학습 루프 train_stage는 name_that_llm_v9.ipynb 셀 18의 train_stage를 그대로 복사 (selftest_cpu.py가 exec한 v9 함수와
    마지막 가중치 차이 0을 확인). 바뀐 줄은 "H20:" 표시: 배치 seed를 인자로 받음(v9은 CFG["seed"]), 체크포인트 없음,
    기록(스텝·warmup·lr·배치 순서 해시·첫 갱신 LoRA B grad norm·fp16 overflow로 건너뛴 갱신·시간)만 덧붙임, 끝까지 돌았는지 돌려줌.
  - make_batches·tokenize_all은 v9 셀 18 그대로 (H13의 unit 묶음·실효 9행 스텝·E1/E2는 쓰지 않음).
  - predict_logits: 배치 16 길이순 (설계 2장; v9은 batch_size × 2).
  - gradient checkpointing 켬 (use_reentrant=False), 마이크로 배치 4 × 누적 2 (v9 Stage 2 CFG 그대로).

모드:
  p0   (설계 6.1): Stage-1만 fold 0 점검 한 번 -> 시드 42 -> 1042 -> 2042, 시드마다 C0 -> H20 fold 0 Stage 2, fold 0 540행 로짓.
       산출 out/v14/H20/h20_fold0_logits.npz, h20_gpu.json. 가중치 저장 없음.
  main (설계 7장, P0 참 + 승인 뒤에만): 시드 42·1042 × fold 1~4 × {C0, H20}. 군마다 out/v14/H20/main/*.npy로 저장하고 있으면 건너뜀(이어 하기).
       H20_42 fold 가중치는 out/v14/H20/w/. 모두 끝나면 fold 0 = P0 로짓으로 out/v14/H20/ntl_lora_v14h20_{C0,H20,H20raw}_{42,1042}_oof.npz.
시간 한도: 시작 + --max-hours(기본 3.5)시간이 넘으면 새 군을 시작하지 않고 끝난 군까지 저장한 뒤 멈춤 (군 학습 예산도 남은 시간으로 줄임).
끝 표시: "== H20 P0 GPU DONE ==" / "== H20 MAIN GPU DONE ==", 실패: Traceback 또는 "== H20 FAIL ==".
사용 (저장소 루트): python -u analysis_v14/H20_lora_s2_aug/h20_gpu.py p0|main  (run_h20_gpu.sh가 nohup·로그를 맡음)
대회 지문 원문은 출력하지 않습니다.
"""
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "out/v14/H20"
FAIL_MARK = "== H20 FAIL =="
DONE_MARK = {"p0": "== H20 P0 GPU DONE ==", "main": "== H20 MAIN GPU DONE =="}

CFG = dict(
    seed=42,
    n_folds=5,
    keep_layers=18,
    depths=[2, 4, 6, 9, 12, 15, 18],
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    head_lr_mult=5,
    max_len=384,
    batch_size=4, grad_accum=2,       # v9 Stage 2 (ck["cfg"] batch_size 4, grad_accum 2)
    echo_input=True,
    stage1_ckpt_min=0,                # H20: 체크포인트 없음
    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,
    predict_batch_size=16,            # 설계 2장
    grad_ckpt=True,                   # 설계 2장 (use_reentrant=False)
    gpu_mem_cap_gib=10.5,
    ext_weight=0.5,                   # 설계 3.3 (E 행 손실 가중)
    max_hours=3.5,
)
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)
E_LABELS = ["claude-fable-5", "glm-5.3", "glm-5.3-flash", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"]

STAGE1_PATH = ROOT / "out/v9/ntl_lora_v9_stage1.pt"
STAGE1_MD5 = "8dc7e64718c355674cf5af37126e1fa7"
EXT_PATH = ROOT / "out/v14/H20/data/ext_rows.parquet"
EXT_MD5 = "1aab056f554d725c6e62b85536cd39fc"
BASE_DIR = os.environ.get("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-4B-Base")
EXPECT = dict(model_type="qwen3", hidden_size=2560, num_hidden_layers=36, keep=18, n_lora=72, n_trainable=6256658, n_stage1_keys=160)
S1_F0_BA, S1_TOL = 0.5611, 0.003           # T2
B_EXPECT = {  # T8 / selftest (d): 설계 3.3절 값 (소수 넷째 자리)
    0: dict(fable=0.4887, other=0.4855), 1: dict(fable=0.4887, other=0.4855), 2: dict(fable=0.4887, other=0.4855),
    3: dict(fable=0.4855, other=0.4855), 4: dict(fable=0.4887, other=0.4855), "full": dict(fable=0.4077, other=0.4055)}
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}분]", *a, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ======================================================================= v9 셀 18 / H13 (모델)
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


def add_lora(trunk, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    for p in trunk.parameters():
        p.requires_grad_(False)
    n = 0
    for module in list(trunk.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, CFG["lora_r"], CFG["lora_alpha"], CFG["lora_dropout"]))
                n += 1
    assert n > 0, "LoRA를 붙일 층을 찾지 못했습니다."
    return n


class StyleClassifier(nn.Module):
    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)

    def forward(self, input_ids, attention_mask, pool_mask):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask,
                             output_hidden_states=True, use_cache=False)
        mask = pool_mask.unsqueeze(-1).float()  # echo면 두 번째 사본만, 아니면 attention_mask와 같음
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            pooled = (out.hidden_states[depth].float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(norm(pooled))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def wrap_trunk(trunk, keep, amp, device):
    """잘라 읽은 몸통에 LoRA·깊이 풀링·18칸 머리를 붙임 (v9 build_classifier 뒷부분). selftest_cpu.py도 작은 몸통으로 씀."""
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    n_lora = add_lora(trunk)
    depths = [d for d in CFG["depths"] if d <= keep]
    model = StyleClassifier(trunk, depths, K, amp).to(device)
    return model, n_lora, depths


def set_grad_ckpt(model, on):
    if on:
        model.trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif getattr(model.trunk, "is_gradient_checkpointing", False):
        model.trunk.gradient_checkpointing_disable()


def build_classifier(base_dir, device):
    """v9 build_classifier + H20: 몸통 dtype을 fp16으로 강제 (3060 포함), sdpa, 누락 키 확인."""
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mc = AutoConfig.from_pretrained(base_dir)
    n_layers_orig = mc.num_hidden_layers
    keep = min(CFG["keep_layers"], mc.num_hidden_layers)
    mc.num_hidden_layers, mc.use_cache = keep, False
    if getattr(mc, "layer_types", None) is not None:
        mc.layer_types = mc.layer_types[:keep]
    weights = amp = torch.float16  # H20: v9 Colab T4와 같은 정밀도 (설계 2장)
    trunk, load_info = AutoModel.from_pretrained(base_dir, config=mc, dtype=weights, attn_implementation="sdpa",
                                                 output_loading_info=True)
    model, n_lora, depths = wrap_trunk(trunk, keep, amp, device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    got = dict(model_type=mc.model_type, hidden_size=mc.hidden_size, num_hidden_layers=n_layers_orig, keep=keep, n_lora=n_lora, n_trainable=n_tr)
    miss = load_info.get("missing_keys", [])
    return model, tok, dict(cfg=got, missing=len(miss), attn=trunk.config._attn_implementation, depths=depths,
                            trunk_dtype=str(next(model.trunk.parameters()).dtype), amp=str(amp))


def load_stage1(model):
    """T2: v9 Stage 1 가중치 md5·라벨·키 수, strict=False로 얹고 남는 키 0, 학습 파라미터를 모두 덮는지."""
    m = md5(STAGE1_PATH)
    ck = torch.load(STAGE1_PATH, map_location="cpu", weights_only=False)
    res = model.load_state_dict(ck["state"], strict=False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    info = dict(md5=m, n_keys=len(ck["state"]), unexpected=len(res.unexpected_keys), labels_ok=list(ck["labels"]) == LABELS,
                covers_trainable=set(ck["state"]) == trainable, cfg_bs=(ck["cfg"].get("batch_size"), ck["cfg"].get("grad_accum")))
    return info


# ======================================================================= v9 셀 18 (데이터·학습·예측)
def make_batches(lengths, batch_size, shuffle, seed=0):
    order = np.arange(len(lengths))
    if not shuffle:
        order = order[np.argsort(lengths)]
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    # 길이가 비슷한 지문끼리 묶어 패딩 낭비를 줄입니다.
    batches = []
    for i in range(0, len(order), batch_size * 50):
        chunk = order[i:i + batch_size * 50]
        chunk = chunk[np.argsort(lengths[chunk])]
        batches += [chunk[j:j + batch_size] for j in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


ECHO_SEP = "\n\n"


def tokenize_all(tok, texts, chunk=10000):
    """토큰 id 배열(int32) 목록과, 풀링을 시작할 위치(echo면 두 번째 사본의 시작, 아니면 0)를 돌려줍니다. (v9 셀 18 그대로)"""
    texts = list(texts)
    sep = tok(ECHO_SEP, add_special_tokens=False)["input_ids"] if CFG["echo_input"] else []
    out, starts = [], []
    for i in range(0, len(texts), chunk):
        enc = tok(texts[i:i + chunk], truncation=True, max_length=CFG["max_len"], add_special_tokens=False)["input_ids"]
        for ids in enc:
            ids = ids if ids else [tok.pad_token_id]
            if CFG["echo_input"]:
                out.append(np.asarray(ids + sep + ids, dtype=np.int32))
                starts.append(len(ids) + len(sep))
            else:
                out.append(np.asarray(ids, dtype=np.int32))
                starts.append(0)
    return out, np.array(starts, dtype=int)


def collate(ids_list, starts, idx, pad_id, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    pool = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, (i, s) in enumerate(zip(idx, seqs)):
        ids[row, :len(s)] = torch.from_numpy(s)
        mask[row, :len(s)] = 1
        pool[row, starts[i]:len(s)] = 1
    return ids.to(device), mask.to(device), pool.to(device)


def n_steps_of(n_rows, epochs=None):
    """v9 train_stage의 갱신 횟수 식: epochs × ⌈⌈N / batch_size⌉ / grad_accum⌉."""
    epochs = CFG["stage2_epochs"] if epochs is None else epochs
    return epochs * math.ceil(math.ceil(n_rows / CFG["batch_size"]) / CFG["grad_accum"])


def batch_order_hash(batches):
    h = hashlib.md5()
    for b in batches:
        h.update(np.asarray(b, dtype=np.int64).tobytes() + b"|")
    return h.hexdigest()[:12]


def lora_b_grad_norm(model):
    sq = [m.B.weight.grad.float().norm() ** 2 for m in model.modules() if isinstance(m, LoRALinear) and m.B.weight.grad is not None]
    return float(torch.stack(sq).sum().sqrt()) if sq else 0.0


def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, seed, weights=None, info=None):
    """v9 train_stage (name_that_llm_v9.ipynb 셀 18) 그대로. weights: 행마다 손실 가중치(None이면 모두 1).
    H20: 배치 seed는 인자 seed (v9은 CFG["seed"]), 체크포인트 없음, info(dict)에 기록만 덧붙임. 끝까지 돌면 True."""
    info = {} if info is None else info
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": lr},
                               {"params": head_params, "lr": lr * CFG["head_lr_mult"]}], weight_decay=0.01)
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    accum = CFG["grad_accum"]
    n_steps = epochs * math.ceil(math.ceil(len(texts) / CFG["batch_size"]) / accum)  # 가중치 갱신 횟수
    warmup = max(1, n_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    use_scaler = device.type == "cuda" and model.amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    labels = torch.tensor(np.array(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    start, step, skipped, running = time.time(), 0, 0, 0.0
    # H20: 기록 (학습 상태를 바꾸지 않음. make_batches는 자기 rng만 씀)
    seeds = [seed + e for e in range(epochs)]
    info.update(rows=len(texts), n_steps=n_steps, warmup=warmup, lr_body=optim.param_groups[0]["initial_lr"], lr_head=optim.param_groups[1]["initial_lr"],
                batch_seeds=seeds, order_hash=[batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=s)) for s in seeds],
                n_micro=[len(make_batches(lengths, CFG["batch_size"], True, seed=s)) for s in seeds], scaler=use_scaler,
                grad_ckpt=bool(getattr(model.trunk, "is_gradient_checkpointing", False)),
                weights_sum=None if weights is None else float(weights.sum()), weighted=weights is not None)
    overflow, first_gn = 0, None
    wtxt = "없음 (v9 mean)" if weights is None else f"합 {info['weights_sum']:,.1f}"
    say(f"[{name}] 행 {len(texts):,}개 | 스텝 {n_steps} | warmup {warmup} | 최대 lr 본체 {info['lr_body']:g} / 헤드 {info['lr_head']:g} | "
        f"배치 seed {seeds} | 마이크로 배치 {CFG['batch_size']} x 누적 {accum} (epoch별 마이크로 {info['n_micro']}) | 순서 해시 {info['order_hash']} | "
        f"가중 {wtxt} | GradScaler {use_scaler} | checkpointing {info['grad_ckpt']}")
    log_every = max(1, n_steps // 10)
    model.train()
    optim.zero_grad(set_to_none=True)
    for epoch in range(epochs):
        batches = make_batches(lengths, CFG["batch_size"], True, seed=seed + epoch)  # H20: v9은 CFG["seed"] + epoch
        for bi, batch in enumerate(batches):
            if time.time() - start > budget_h * 3600:
                say(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                info.update(done=False, step=step, skipped=skipped, overflow=overflow, first_grad=first_gn, train_secs=time.time() - start)
                model.eval()
                return False
            ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
            if weights is None:
                loss = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05)
            else:  # v9: 가중치 평균이 1이므로 배치 크기로만 나눕니다(가중치 합으로 다시 나누지 않음).
                per_row = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05, reduction="none")
                loss = (per_row * weights[batch].to(device)).mean()
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
            else:
                skipped += 1  # 이 마이크로 배치만 빼고 누적을 이어갑니다.
            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)
            if first_gn is None:  # H20 T6: 첫 갱신 LoRA B grad norm (읽기만)
                first_gn = lora_b_grad_norm(model)
                say(f"[{name}] T6 첫 갱신 LoRA B grad norm {first_gn:.3e} (> 0) -> {first_gn > 0} | 몸통 {next(model.trunk.parameters()).dtype} | "
                    f"autocast {model.amp_dtype} | GradScaler {use_scaler} | checkpointing {info['grad_ckpt']}")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            sc0 = scaler.get_scale() if use_scaler else None  # H20 T7: 스케일이 줄면 그 갱신은 overflow로 건너뛴 것
            scaler.step(optim)
            scaler.update()
            if use_scaler and scaler.get_scale() < sc0:
                overflow += 1
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                say(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분")
    say(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, {(time.time() - start) / 60:.1f}분")
    info.update(done=True, step=step, skipped=skipped, overflow=overflow, first_grad=first_gn, train_secs=time.time() - start,
                final_scale=scaler.get_scale() if use_scaler else None)
    model.eval()
    return True


@torch.no_grad()
def predict_logits(model, tok, device, texts):
    model.eval()
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    for batch in make_batches(lengths, CFG["predict_batch_size"], False):  # H20: 배치 16 길이순 (v9은 batch_size * 2)
        ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
        out[batch] = model(ids, mask, pool).float().cpu().numpy()
    bad = ~np.isfinite(out).all(1)
    if bad.any():  # H20: v9은 0으로 바꿈. 여기서는 바꾸지 않고 R3에서 멈춤
        say(f"경고: 비정상 로짓 {int(bad.sum())}행 (R3)")
    return out


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in keep}


# ======================================================================= H20 데이터 (설계 3.3·4.1)
def set_seed(s):
    """설계 4.1: 학습 직전 시드."""
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s)
    random.seed(s)


def load_data(root=ROOT):
    """train.csv, fold(oof_v4), E. T1·T3 결과를 돌려줌."""
    train = pd.read_csv(root / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    y = train.model.map(L2I).values
    v4 = np.load(root / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(root / "analysis_v10/oof_v10.npz", allow_pickle=True)
    fold = v4["fold"].astype(int)
    t1 = dict(ids_v10=bool((v10["ids"].astype(str) == train.id.astype(str).values).all()), y_v10=bool((v10["y"] == y).all()),
              y_v4=bool((v4["y"] == y).all()), labels_v4=list(v4["labels"]) == LABELS,
              fold_sizes=np.bincount(fold).tolist() == [540, 540, 540, 539, 540],
              group_ok=all(len(set(train.prompt_id[fold == k]) & set(train.prompt_id[fold != k])) == 0 for k in range(5)))
    em = md5(EXT_PATH)
    E = pd.read_parquet(EXT_PATH)
    E["text"] = E["text"].astype(str)
    yE = E.model.map(L2I).values
    tri = E[E.unit >= 0]
    cnt = E.model.value_counts().to_dict()
    t3 = dict(md5=em == EXT_MD5, rows=len(E) == 1050, per_label=all(cnt.get(l, 0) == 150 for l in E_LABELS) and set(cnt) == set(E_LABELS),
              tri_units=int(tri.unit.nunique()) == 75,
              tri_each=bool(tri.groupby("unit").model.apply(lambda s: sorted(s) == sorted(["claude-fable-5", "glm-5.3", "glm-5.3-flash"])).all()),
              no_nan_label=bool(np.isfinite(yE.astype(float)).all()),
              exact_dup_train=int(E.text.isin(set(train.text)).sum()) == 0)
    return train, y, fold, E, yE, t1, t3, em


def rows_for(k, group, train, y, fold, E, yE):
    """fold k(0~4 또는 "full") 모델의 Stage 2 학습 행 (설계 3.3): texts = train(fold ≠ k, 원래 순서) [+ E(파일 순서)].
    weights: C0는 None (v9 그대로 mean), H20은 train 1.0 / E ext_weight."""
    a = np.arange(len(y)) if k == "full" else np.where(fold != k)[0]
    texts = train.text.values[a].tolist()
    labels = y[a]
    weights = None
    if group == "H20":
        texts = texts + E.text.tolist()
        labels = np.concatenate([labels, yE])
        weights = np.concatenate([np.ones(len(a), np.float32), np.full(len(E), CFG["ext_weight"], np.float32)])
    return a, texts, labels, weights


def prior_b(k, y, fold, yE):
    """설계 3.3: b_l(k) = log((n_l(k) + ext_weight · m_l) / n_l(k)), n_l(k) = fold ≠ k train 라벨 l 지문 수, m_l = E 라벨 l 행 수. E 밖 라벨 0."""
    a = np.arange(len(y)) if k == "full" else np.where(fold != k)[0]
    n = np.bincount(y[a], minlength=K).astype(np.float64)
    m = np.bincount(yE, minlength=K).astype(np.float64)
    b = np.zeros(K)
    nz = m > 0
    b[nz] = np.log((n[nz] + CFG["ext_weight"] * m[nz]) / n[nz])
    return b


def b_matches(k, b):
    ex = B_EXPECT[k]
    fable = L2I["claude-fable-5"]
    others = [L2I[l] for l in E_LABELS if l != "claude-fable-5"]
    outside = [i for i in range(K) if LABELS[i] not in E_LABELS]
    return bool(abs(b[fable] - ex["fable"]) <= 1e-4 and all(abs(b[i] - ex["other"]) <= 1e-4 for i in others) and all(b[i] == 0 for i in outside))


def ba(yt, yp):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(yt, yp))


# ======================================================================= 실행
def save_npz(path, arrays):
    tmp = Path(str(path) + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def save_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))
    os.replace(tmp, path)


def main(mode, max_hours):
    assert mode in ("p0", "main"), mode
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"== H20 GPU 시작: 모드 {mode} | 시간 한도 {max_hours}시간 | 백본 {BASE_DIR} | CFG {json.dumps(CFG, ensure_ascii=False)}")
    assert torch.cuda.is_available(), "GPU가 없습니다."
    device = torch.device("cuda:0")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(CFG["gpu_mem_cap_gib"] * 2**30 / total, 0)
    import transformers
    say(f"GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 상한 {CFG['gpu_mem_cap_gib']}GiB | torch {torch.__version__} | "
        f"transformers {transformers.__version__}")

    # ---- T1, T3
    train, y, fold, E, yE, t1, t3, em = load_data()
    say(f"T1 fold = analysis_v4/oof_v4.npz fold, ids·y = analysis_v10/oof_v10.npz | {t1} -> {all(t1.values())}")
    assert all(t1.values()), f"T1 실패: {t1}"
    tri = E[E.unit >= 0]
    say(f"T3 E {EXT_PATH.relative_to(ROOT)} md5 {em} (기대 {EXT_MD5}) | {len(E):,}행 | 라벨별 {E.model.value_counts().reindex(E_LABELS).tolist()} "
        f"({', '.join(E_LABELS)}) | 3자 짝 unit {tri.unit.nunique()}개 × {sorted(tri.model.unique())} | 점검 {t3} -> {all(t3.values())}")
    assert all(t3.values()), f"T3 실패: {t3}"

    # ---- 모델, T2 앞부분
    t = time.time()
    model, tok, binfo = build_classifier(BASE_DIR, device)
    s1 = load_stage1(model)
    t2a = dict(cfg=binfo["cfg"] == {k: v for k, v in EXPECT.items() if k != "n_stage1_keys"}, missing=binfo["missing"] == 0, attn=binfo["attn"] == "sdpa",
               md5=s1["md5"] == STAGE1_MD5, n_keys=s1["n_keys"] == EXPECT["n_stage1_keys"], unexpected=s1["unexpected"] == 0,
               labels=s1["labels_ok"], covers=s1["covers_trainable"], fp16=binfo["trunk_dtype"] == "torch.float16")
    say(f"T2 백본 {binfo['cfg']} | 누락 키 {binfo['missing']} | 어텐션 {binfo['attn']} | 몸통 {binfo['trunk_dtype']}, autocast {binfo['amp']} | "
        f"깊이 {binfo['depths']} | v9 Stage 1 md5 {s1['md5']} (기대 {STAGE1_MD5}), 키 {s1['n_keys']}개, 남는 키 {s1['unexpected']}, "
        f"라벨 = oof_v4 {s1['labels_ok']}, 학습 파라미터 전부 덮음 {s1['covers_trainable']}, v9 cfg (batch, accum) {s1['cfg_bs']} | "
        f"GPU 할당 {torch.cuda.memory_allocated() / 2**30:.2f}GiB | 읽기 {time.time() - t:.0f}초 -> {all(t2a.values())}")
    assert all(t2a.values()), f"T2 실패: {t2a}"
    set_grad_ckpt(model, CFG["grad_ckpt"])
    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}

    # ---- T2 뒷부분: Stage-1만 fold 0 BA
    f0 = np.where(fold == 0)[0]
    t = time.time()
    S1 = predict_logits(model, tok, device, train.text.values[f0])
    s1_ba = ba(y[f0], S1.argmax(1))
    t2b = abs(s1_ba - S1_F0_BA) <= S1_TOL and np.isfinite(S1).all()
    say(f"T2 Stage-1만 fold 0 ({len(f0)}행) BA {s1_ba:.4f} (기대 {S1_F0_BA} ± {S1_TOL}) | 예측 {time.time() - t:.0f}초 -> {t2b}")
    assert t2b, f"T2 실패: Stage-1만 fold 0 BA {s1_ba:.4f}"

    info = dict(mode=mode, start=time.strftime("%F %T"), torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(0), cfg=CFG, T1=t1, T3=t3, T2=dict(**t2a, stage1_f0_ba=s1_ba), backbone=binfo, stage1=s1,
                ext_md5=em, groups={}, stopped=None)
    gjson = OUT / ("h20_gpu.json" if mode == "p0" else "h20_gpu_main.json")

    def over_time():
        return time.time() - T0 > max_hours * 3600

    def run_group(group, s, k):
        """fold k, 시드 s, 군 group (C0 | H20) Stage 2 + fold k 검증 로짓. 끝까지 못 돌면 None."""
        name = f"stage2-{group}-s{s}-fold{k}"
        a, texts, labels, weights = rows_for(k, group, train, y, fold, E, yE)
        b = np.where(fold == k)[0]
        leak = int((fold[a] == k).sum())
        exp_rows = len(a) + (len(E) if group == "H20" else 0)
        exp_steps = n_steps_of(exp_rows)
        bk = prior_b(k, y, fold, yE)
        t4 = dict(leak0=leak == 0, rows=len(texts) == exp_rows, steps_formula=exp_steps == 2 * math.ceil(math.ceil(exp_rows / 4) / 2))
        if k == 0:  # 설계 4.2 숫자
            t4.update(rows_f0=len(texts) == (2159 if group == "C0" else 3209), steps_f0=exp_steps == (540 if group == "C0" else 804))
        t5 = True
        if group == "H20":
            t5 = bool(weights[:len(a)].min() == 1.0 and weights[:len(a)].max() == 1.0 and (weights[len(a):] == 0.5).all()
                      and float(weights.sum()) == len(a) + 525)
        t8 = b_matches(k, bk)
        say(f"== {name}: 학습 행 train {len(a):,} (fold {k} 지문 {leak}개) + E {len(texts) - len(a):,} = {len(texts):,} | 기대 스텝 {exp_steps} | "
            f"T4 {t4} | T5 가중 train 1.0 / E {CFG['ext_weight'] if group == 'H20' else '-'} 합 {'-' if weights is None else f'{weights.sum():,.1f}'} -> {t5} | "
            f"T8 b({k}) fable {bk[L2I['claude-fable-5']]:.4f} / glm-5.3 {bk[L2I['glm-5.3']]:.4f} / 그 밖 E 라벨 {sorted(set(np.round(bk[[L2I[l] for l in E_LABELS[1:]]], 4)))} "
            f"/ E 밖 11라벨 최대 |b| {np.abs(np.delete(bk, [L2I[l] for l in E_LABELS])).max():.1f} -> {t8}")
        assert all(t4.values()) and t5 and t8, f"T4/T5/T8 실패: {t4} {t5} {t8}"
        model.load_state_dict(stage1_state, strict=False)
        set_seed(s)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rec = dict(group=group, seed=s, fold=k, leak=leak, b=bk.tolist())
        remain_h = max_hours - (time.time() - T0) / 3600
        budget = min(CFG["stage2_budget_h"], remain_h)
        ok = train_stage(model, tok, device, texts, labels, CFG["stage2_epochs"], CFG["stage2_lr"], budget, name, s, weights=weights, info=rec)
        rec["gpu_peak_train_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        if not ok:
            say(f"{name}: 시간 예산({budget:.2f}시간)에 닿아 끝나지 못함 -> 이 군은 저장하지 않음")
            info["groups"][name] = rec
            return None
        t6 = dict(fp16=str(next(model.trunk.parameters()).dtype) == "torch.float16" and model.amp_dtype == torch.float16, scaler=rec["scaler"],
                  ckpt=rec["grad_ckpt"], grad=rec["first_grad"] is not None and rec["first_grad"] > 0)
        t4b = dict(steps=rec["step"] == rec["n_steps"] == exp_steps, warmup=rec["warmup"] == exp_steps // 20,
                   lr=abs(rec["lr_body"] - 5e-5) < 1e-15 and abs(rec["lr_head"] - 2.5e-4) < 1e-15, seeds=rec["batch_seeds"] == [s, s + 1])
        if k == 0:
            t4b["warmup_f0"] = rec["warmup"] == (27 if group == "C0" else 40)
        t7 = rec["overflow"] <= 3
        say(f"T4 {name} 스텝 {rec['step']}/{rec['n_steps']} warmup {rec['warmup']} lr {rec['lr_body']:g}/{rec['lr_head']:g} 배치 seed {rec['batch_seeds']} "
            f"-> {t4b} | T6 {t6} | T7 overflow로 건너뛴 갱신 {rec['overflow']} (≤ 3) -> {t7} | 비정상 손실 건너뜀 {rec['skipped']} | "
            f"GPU 최대 {rec['gpu_peak_train_gib']:.2f}GiB")
        assert all(t4b.values()) and all(t6.values()), f"T4/T6 실패: {t4b} {t6}"
        if not t7:
            say(f"T7 주의: fp16 overflow로 건너뛴 갱신 {rec['overflow']}회 > 3 (기록, S2에 알림)")
        tp = time.time()
        z = predict_logits(model, tok, device, train.text.values[b])
        rec["predict_secs"] = time.time() - tp
        rec["nonfinite"] = int((~np.isfinite(z)).sum())
        rec["ba_raw"] = ba(y[b], z.argmax(1))
        rec["T"] = dict(T4=t4, T4b=t4b, T5=t5, T6=t6, T7=t7, T8=t8)
        msg = f"{name}: fold {k} {len(b)}행 단독 BA {rec['ba_raw']:.4f}"
        if group == "H20":
            zc = (z - bk[None, :]).astype(np.float32)
            rec["ba_corrected"] = ba(y[b], zc.argmax(1))
            msg += f" (보정 전 H20raw) / 보정 뒤 H20 {rec['ba_corrected']:.4f}"
        say(msg + f" | 비정상 로짓 {rec['nonfinite']} | 예측 {rec['predict_secs']:.0f}초 | 군 전체 {(rec['train_secs'] + rec['predict_secs']) / 60:.1f}분")
        assert rec["nonfinite"] == 0, "R3 실패: 비정상 로짓"
        info["groups"][name] = rec
        return z, bk

    if mode == "p0":
        npz = OUT / "h20_fold0_logits.npz"
        arrays = dict(ids=train.id.astype(str).values[f0].astype("U"), y=y[f0], rows=f0, labels=np.array(LABELS, dtype="U"),
                      b0=prior_b(0, y, fold, yE).astype(np.float32), S1=S1)
        save_npz(npz, arrays)
        for s in (42, 1042, 2042):
            for group in ("C0", "H20"):
                if over_time():
                    info["stopped"] = f"시작 + {max_hours}시간 넘음: 시드 {s} {group}부터 하지 않음"
                    say(info["stopped"])
                    break
                ts = time.time()
                r = run_group(group, s, 0)
                if r is None:
                    info["stopped"] = f"시드 {s} {group} 학습이 시간 예산 안에 끝나지 않음"
                    break
                z, bk = r
                if group == "C0":
                    arrays[f"C0_{s}"] = z
                else:
                    arrays[f"H20raw_{s}"] = z
                    arrays[f"H20_{s}"] = (z - bk[None, :]).astype(np.float32)
                info["groups"][f"stage2-{group}-s{s}-fold0"]["group_secs"] = time.time() - ts
                save_npz(npz, arrays)
                info["total_minutes"] = (time.time() - T0) / 60
                save_json(OUT / "h20_gpu.json", info)
                say(f"저장 {npz.relative_to(ROOT)} 키 {sorted(arrays)}")
            if info["stopped"]:
                break
        info["total_minutes"] = (time.time() - T0) / 60
        info["gpu_peak_all_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        save_json(gjson, info)
        judge_ok = all(f"{g}_{s}" in arrays for g in ("C0", "H20") for s in (42, 1042))
        say(f"npz {npz.relative_to(ROOT)} {npz.stat().st_size:,}B md5 {md5(npz)} | 키 {sorted(arrays)} | 전체 {info['total_minutes']:.1f}분")
        if not judge_ok:
            print(f"{FAIL_MARK} 판정 시드 42·1042의 C0·H20이 다 있지 않음 ({info['stopped']})", flush=True)
            sys.exit(1)
        print(f"{DONE_MARK['p0']}" + (f" (멈춤: {info['stopped']})" if info["stopped"] else ""), flush=True)
        return

    # ---- main (설계 7장)
    mdir, wdir = OUT / "main", OUT / "w"
    mdir.mkdir(exist_ok=True)
    wdir.mkdir(exist_ok=True)
    p0 = np.load(OUT / "h20_fold0_logits.npz")
    assert (p0["rows"] == f0).all()
    for s in (42, 1042):
        for k in (1, 2, 3, 4):
            for group in ("C0", "H20"):
                f = mdir / f"{'C0' if group == 'C0' else 'H20raw'}_{s}_fold{k}.npy"
                if f.exists():
                    say(f"{f.relative_to(ROOT)} 있음 -> 건너뜀 (이어 하기)")
                    continue
                if over_time():
                    info["stopped"] = f"시작 + {max_hours}시간 넘음: 시드 {s} fold {k} {group}부터 하지 않음 (같은 명령으로 이어 함)"
                    break
                ts = time.time()
                r = run_group(group, s, k)
                if r is None:
                    info["stopped"] = f"시드 {s} fold {k} {group}이 시간 예산 안에 끝나지 않음"
                    break
                np.save(f, r[0])
                if group == "H20" and s == 42:
                    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS, "b": r[1]}, wdir / f"ntl_lora_v14h20_42_fold{k}.pt")
                info["groups"][f"stage2-{group}-s{s}-fold{k}"]["group_secs"] = time.time() - ts
                info["total_minutes"] = (time.time() - T0) / 60
                save_json(gjson, info)
            if info["stopped"]:
                break
        if info["stopped"]:
            break
    info["total_minutes"] = (time.time() - T0) / 60
    save_json(gjson, info)
    if info["stopped"]:
        say(f"멈춤: {info['stopped']}")
        print(f"{FAIL_MARK} 본 단계 미완료 (이어 하기 필요): {info['stopped']}", flush=True)
        sys.exit(1)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    for s in (42, 1042):
        for g in ("C0", "H20", "H20raw"):
            oof = np.full((len(y), K), np.nan, np.float32)
            oof[f0] = p0[f"{g}_{s}"]
            for k in (1, 2, 3, 4):
                bk = np.where(fold == k)[0]
                z = np.load(mdir / f"{'C0' if g == 'C0' else 'H20raw'}_{s}_fold{k}.npy")
                oof[bk] = (z - prior_b(k, y, fold, yE)[None, :]).astype(np.float32) if g == "H20" else z
            assert np.isfinite(oof).all()
            p = OUT / f"ntl_lora_v14h20_{g}_{s}_oof.npz"
            save_npz(p, dict(oof=oof, ids=v10["ids"].astype(str).astype("U12"), y=y, fold=fold))
            say(f"저장 {p.relative_to(ROOT)} md5 {md5(p)} | OOF 단독 BA {ba(y, oof.argmax(1)):.4f}")
    print(DONE_MARK["main"], flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["p0", "main"])
    ap.add_argument("--max-hours", type=float, default=CFG["max_hours"])
    args = ap.parse_args()
    try:
        main(args.mode, args.max_hours)
    except SystemExit:
        raise
    except BaseException as e:
        traceback.print_exc()
        print(f"{FAIL_MARK} {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
