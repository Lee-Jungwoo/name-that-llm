# 실험 14-H16 커널 학습·점수 모듈 (design.md 3장, 5.2절). 노트북 name_that_llm_v14_H16.ipynb가 이 파일을 %%writefile로 그대로 씁니다.
#
# 라벨마다 Qwen3-1.7B-Base에 LoRA(r 16, α 32, dropout 0.05, q·k·v·o·gate·up·down)를 붙여 언어 모델(다음 토큰 예측)로 학습합니다.
#   E1   : 그 라벨의 풀 행(묶음 G 7,148 / F 11,022), 1 epoch, lr 2e-4, 실효 배치 16, warmup 3% + cosine, clip 1.0
#   E2 k : E1 어댑터에서 시작, train 중 정답이 c이고 fold ≠ k인 지문, 2 epoch, lr 5e-5, 실효 배치 8, warmup 10% + cosine
#   full : E2와 같은 설정으로 정답이 c인 train 지문 전부 (seed 0만, 어댑터만 저장)
#   점수 : s_c(x) = 글 토큰 평균 ln p_c (nats/토큰, fp32). E1 점수는 2,699행 전부, E2 점수는 fold k 지문을 fold k LM으로.
# 입력 = [<|endoftext|>] + 글 토큰(최대 511, 뒤 자름), 오른쪽 패딩, 동적 패딩, sdpa. GPU: fp16 가중치 + fp16 autocast + LoRA fp32 + GradScaler.
# 손실 = 글 토큰 평균 CE(실효 배치 안 토큰 평균). log_softmax는 토큰 청크마다 fp32로(로짓 전체를 저장하지 않음).
#
# 하위 명령 (노트북 제어 셀이 차례로 부름):
#   plan  --stage S             : 입력 찾기, R8 config·LoRA 파라미터 수, 탐침(3.6절) -> probe.json, 시간 추정 -> plan.json (넘으면 멈춤)
#   work  --stage S --worker i  : plan.json의 i번 일꾼 몫(라벨 작업)을 차례로. 끝난 단계는 건너뜀(이어 하기)
#   merge --stage S             : 라벨별 조각 -> h16_scores_<묶음>_s<seed>.npz, times.json, 점검
# 환경 변수: NTL_H16_INPUT(기본 /kaggle/input), NTL_H16_WORK(기본 /kaggle/working), NTL_H16_MODEL(모델 폴더 직접 지정),
#   NTL_H16_SMOKE(JSON, CPU smoke 덮어쓰기), NTL_H16_STOP_AFTER("e1:<라벨>" 이면 그 라벨 E1 저장 뒤 멈춤, smoke 이어 하기 점검용),
#   NTL_H16_T0(커널 시작 유닉스 시각, 11.3시간 넘으면 단계 경계에서 멈춤).
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
BUNDLES = {"G": ["gemini-3.7-flash", "gemini-3.8-flash"], "F": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]}
BUNDLE_OF = {l: b for b, ls in BUNDLES.items() for l in ls}
# 단계: 작업 = (묶음, seed, 라벨, 할 일). 할 일: e1(학습 또는 읽기) + "sc"(E1 점수, E2 fold 5개 + 점수) + "full"(E2 전체)
STAGES = {
    "p0": dict(jobs=[("G", 0, l, ("e1", "sc")) for l in BUNDLES["G"]], merge=[("G", 0)], limit_h=3.5),
    "m1": dict(jobs=[("F", 0, l, ("e1", "sc", "full")) for l in BUNDLES["F"]] + [("G", 0, l, ("e1_load", "full")) for l in BUNDLES["G"]],
               merge=[("F", 0)], limit_h=8.0),
    "m2": dict(jobs=[(b, 1, l, ("e1", "sc")) for b in ("G", "F") for l in BUNDLES[b]], merge=[("G", 1), ("F", 1)], limit_h=8.0),
}
CFG = dict(max_text_tokens=511, eot_id=151643, lora_r=16, lora_alpha=32, lora_dropout=0.05,
           targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
           e1_lr=2e-4, e1_bs=16, e1_warmup=0.03, e1_epochs=1,
           e2_lr=5e-5, e2_bs=8, e2_warmup=0.10, e2_epochs=2,
           clip=1.0, score_bs=16, ce_chunk=1024,
           probe_cands=[(16, 1), (8, 2), (4, 4), (2, 8)], probe_steps=25, probe_skip=5, probe_mem_gib=13.5,
           kernel_hard_h=11.3, overhead_min=4.0,
           expect=dict(model_type="qwen3", num_hidden_layers=28, hidden_size=2048, intermediate_size=6144, num_attention_heads=16,
                       num_key_value_heads=8, head_dim=128, vocab_size=151936),
           expect_lora_params=17432576,
           cap_e1_rows=None, cap_e2_rows=None, probe="run", device="auto", limit_scale=1.0)
SMOKE = json.loads(os.environ.get("NTL_H16_SMOKE", "{}"))
CFG.update(SMOKE)
INPUT = os.environ.get("NTL_H16_INPUT", "/kaggle/input")
WORK = os.environ.get("NTL_H16_WORK", "/kaggle/working")
T_START = float(os.environ.get("NTL_H16_T0", time.time()))


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T_START) / 60:.1f}분]"


def find_one(name, required=True):
    """WORK 먼저, 없으면 INPUT 아래에서 이름으로 찾음."""
    for root in (WORK, INPUT):
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(f"입력에 {name}이 없습니다 ({WORK}, {INPUT})")
    return None


def find_model():
    if os.environ.get("NTL_H16_MODEL"):
        return os.environ["NTL_H16_MODEL"]
    found = []
    for p in glob.glob(os.path.join(INPUT, "**", "config.json"), recursive=True):
        try:
            if json.load(open(p)).get("model_type") == "qwen3":
                found.append(os.path.dirname(p))
        except (OSError, ValueError):
            continue
    pref = [p for p in found if "1.7b" in p.lower()]
    if not pref:
        raise FileNotFoundError(f"Qwen3-1.7B-Base 모델 폴더를 찾지 못했습니다: {found}")
    return sorted(pref)[0]


# ---------------------------------------------------------------- 데이터
def load_train():
    tt = pd.read_parquet(find_one("train_folds.parquet"))
    tr = pd.read_csv(find_one("train.csv"))
    tr = tr.set_index("id").loc[tt["id"].values]
    assert (tr["model"].values == tt["model"].values).all(), "train.csv 라벨이 train_folds와 다릅니다"
    tt = tt.assign(text=tr["text"].astype(str).values)
    assert len(tt) == 2699 or SMOKE, len(tt)
    return tt


def load_e1(bundle, seed, label):
    df = pd.read_parquet(find_one(f"e1_{bundle}_s{seed}.parquet"))
    t = df[df["label"] == label]["text"].astype(str).tolist()
    if CFG["cap_e1_rows"]:
        t = t[: CFG["cap_e1_rows"]]
    return t


def tokenize(tok, texts):
    """[eot] + 글 토큰(최대 511, 뒤 자름). 돌려줌: 토큰 id 목록들, 잘린 글 수."""
    out, ncut = [], 0
    B = 512
    for i in range(0, len(texts), B):
        enc = tok(texts[i:i + B], add_special_tokens=False)["input_ids"]
        for e in enc:
            if len(e) > CFG["max_text_tokens"]:
                ncut += 1
                e = e[: CFG["max_text_tokens"]]
            if len(e) == 0:
                e = [CFG["eot_id"]]  # 빈 글 방지(데이터에 없음)
            out.append([CFG["eot_id"]] + list(e))
    return out, ncut


# ---------------------------------------------------------------- 모델
def get_torch():
    import torch
    return torch


def pick_device():
    torch = get_torch()
    if CFG["device"] != "auto":
        return torch.device(CFG["device"])
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def build_model(device):
    torch = get_torch()
    from torch import nn
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    transformers.logging.set_verbosity_error()
    mdir = find_model()
    tok = AutoTokenizer.from_pretrained(mdir)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    assert eot == CFG["eot_id"], f"<|endoftext|> id {eot} (기대 {CFG['eot_id']})"
    mc = AutoConfig.from_pretrained(mdir)
    dt = torch.float16 if device.type == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(mdir, dtype=dt, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=dt, attn_implementation="sdpa")
    if next(model.parameters()).dtype != dt:
        model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=dt, attn_implementation="sdpa")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)

    class LoRALinear(nn.Module):  # name_that_llm_v12_H6.ipynb 셀 18 LoRALinear 복사 (v9 방식)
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

    n = 0
    for module in list(model.model.modules()):
        for name, child in list(module.named_children()):
            if name in CFG["targets"] and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, CFG["lora_r"], CFG["lora_alpha"], CFG["lora_dropout"]))
                n += 1
    model.to(device)
    loras = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in loras:  # LoRA 파라미터 fp32
        m.A.float()
        m.B.float()
    params = [p for m in loras for p in (m.A.weight, m.B.weight)]
    for p in params:
        p.requires_grad_(True)
    names = [nm for nm, p in model.named_parameters() if p.requires_grad]
    return model, tok, mc, loras, params, names, mdir


def config_check(mc, params, loras, mdir):
    """R8: 모델 config와 LoRA 학습 파라미터 수."""
    got = {k: getattr(mc, k, None) for k in CFG["expect"]}
    npar = int(sum(p.numel() for p in params))
    ok_cfg = got == CFG["expect"]
    ok_n = npar == CFG["expect_lora_params"]
    log(f"[R8] 모델 {mdir} | config {got} -> {'같음' if ok_cfg else '다름'} (기대 {CFG['expect']})")
    log(f"[R8] LoRA 모듈 {len(loras)}개, 학습 파라미터 {npar:,} (기대 {CFG['expect_lora_params']:,}) -> {'같음' if ok_n else '다름'}")
    return ok_cfg and ok_n, got, npar


def reset_lora(loras, seed):
    torch = get_torch()
    from torch import nn
    torch.manual_seed(seed)
    with torch.no_grad():
        for m in loras:
            nn.init.kaiming_uniform_(m.A.weight, a=math.sqrt(5))
            nn.init.zeros_(m.B.weight)


def lora_state(names, params):
    return {n: p.detach().float().cpu().clone() for n, p in zip(names, params)}


def load_lora(names, params, state):
    torch = get_torch()
    with torch.no_grad():
        for n, p in zip(names, params):
            p.copy_(state[n].to(p.device, p.dtype))


def pad_batch(seqs, device):
    torch = get_torch()
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), CFG["eot_id"], dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, : len(s)] = 1
    return ids.to(device), att.to(device)


def autocast(device):
    torch = get_torch()
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")


def hidden_targets(model, ids, att):
    """마지막 은닉 상태에서 글 토큰을 예측하는 자리 [N, H]와 그 정답 [N], 행 번호 [N]."""
    out = model.model(input_ids=ids, attention_mask=att, use_cache=False)
    h = out.last_hidden_state[:, :-1]
    m = att[:, 1:].bool()
    tgt = ids[:, 1:][m]
    rows = get_torch().arange(ids.shape[0], device=ids.device)[:, None].expand_as(m)[m]
    return h[m], tgt, rows


def nll_chunks(model, hs, tg, grad):
    """토큰 청크마다 LM 머리 -> fp32 CE(합). grad면 청크를 checkpoint로(로짓을 저장하지 않음)."""
    torch = get_torch()
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def f(h, t):
        return F.cross_entropy(model.lm_head(h).float(), t, reduction="none")
    parts = []
    for i in range(0, hs.shape[0], CFG["ce_chunk"]):
        if grad:
            parts.append(checkpoint(f, hs[i:i + CFG["ce_chunk"]], tg[i:i + CFG["ce_chunk"]], use_reentrant=False))
        else:
            parts.append(f(hs[i:i + CFG["ce_chunk"]], tg[i:i + CFG["ce_chunk"]]))
    return torch.cat(parts)


def set_ckpt(model, on):
    if on:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    model.config.use_cache = False


def train_lm(model, params, device, seqs, epochs, lr, bs, micro, warmup, order_seed_fn, tag, curve=None, max_steps=None, ckpt=False):
    """실효 배치 bs(마이크로 micro × 누적 bs/micro). 돌려줌: 통계 dict."""
    torch = get_torch()
    set_ckpt(model, ckpt)
    model.train()
    n = len(seqs)
    spe = math.ceil(n / bs)
    total = spe * epochs if max_steps is None else max_steps
    w = max(1, math.ceil(warmup * total))
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / w if s < w else 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, total - w))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    step, skipped, losses, toks = 0, 0, [], []
    gB = None
    t0 = time.time()
    times = []
    rec_every = max(1, total // 100)
    acc_l, acc_t = 0.0, 0
    done = False
    for ep in range(epochs):
        order = np.random.default_rng(order_seed_fn(ep)).permutation(n)
        for b0 in range(0, n, bs):
            if max_steps is not None and step >= max_steps:
                done = True
                break
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts = time.time()
            idx = order[b0:b0 + bs]
            ntok = sum(len(seqs[i]) - 1 for i in idx)
            opt.zero_grad(set_to_none=True)
            lsum = 0.0
            for m0 in range(0, len(idx), micro):
                ids, att = pad_batch([seqs[i] for i in idx[m0:m0 + micro]], device)
                with autocast(device):
                    hs, tg, _ = hidden_targets(model, ids, att)
                    l = nll_chunks(model, hs, tg, grad=True).sum()
                scaler.scale(l / ntok).backward()
                lsum += float(l.detach())
            scaler.unscale_(opt)
            if gB is None:
                gB = float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params[1::2] if p.grad is not None)))
            torch.nn.utils.clip_grad_norm_(params, CFG["clip"])
            sc0 = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.step(opt)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < sc0:
                skipped += 1
            sched.step()
            step += 1
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - ts)
            losses.append(lsum / ntok)
            toks.append(ntok)
            acc_l += lsum
            acc_t += ntok
            if curve is not None and (step % rec_every == 0 or step == total):
                curve.append(dict(tag=tag, step=step, n_steps=total, frac=round(step / total, 4), loss=acc_l / max(acc_t, 1),
                                  lr=sched.get_last_lr()[0], scale=scaler.get_scale() if scaler.is_enabled() else 1.0,
                                  sec=round(time.time() - t0, 1)))
                acc_l, acc_t = 0.0, 0
        if done:
            break
    set_ckpt(model, False)
    model.eval()
    tail = max(1, len(losses) // 10)
    tl = np.array(losses[-tail:], dtype=float)
    tw = np.array(toks[-tail:], dtype=float)
    return dict(steps=step, total=total, skipped=skipped, first_B_grad_norm=gB, sec=round(time.time() - t0, 1),
                s_per_step=float(np.mean(times)) if times else float("nan"), times=times,
                loss_first=float(losses[0]) if losses else float("nan"),
                loss_last10=float((tl * tw).sum() / tw.sum()) if len(tl) else float("nan"))


def score(model, device, seqs):
    """글 토큰 평균 ln p (fp32), 합, 토큰 수. 길이순 배치."""
    torch = get_torch()
    model.eval()
    n = len(seqs)
    s_sum = np.zeros(n)
    ntok = np.array([len(s) - 1 for s in seqs])
    order = np.argsort([len(s) for s in seqs])
    with torch.no_grad():
        for b0 in range(0, n, CFG["score_bs"]):
            idx = order[b0:b0 + CFG["score_bs"]]
            ids, att = pad_batch([seqs[i] for i in idx], device)
            with autocast(device):
                hs, tg, rows = hidden_targets(model, ids, att)
                nll = nll_chunks(model, hs, tg, grad=False)
            acc = torch.zeros(len(idx), dtype=torch.float64, device=nll.device)
            acc.index_add_(0, rows, (-nll).double())
            s_sum[idx] = acc.cpu().numpy()
    return s_sum / ntok, s_sum, ntok


# ---------------------------------------------------------------- 탐침 (3.6절)
def probe(model, params, names, loras, device, seqs, seed):
    """후보 (마이크로 × 누적) × checkpointing: 가장 긴 글(511토큰)로 채운 배치로 최대 메모리, 실제 E1 스텝 25번(앞 5번 뺌)의 s/스텝."""
    torch = get_torch()
    res = []
    longest = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    init = None
    reset_lora(loras, seed)
    init = lora_state(names, params)
    for micro, accum in CFG["probe_cands"]:
        for ck in (False, True):
            r = dict(micro=micro, accum=accum, ckpt=ck)
            load_lora(names, params, init)
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                big = [seqs[i] for i in longest[:micro]] * accum  # 한 스텝 = 마이크로 micro개 × accum
                train_lm(model, params, device, big, 1, CFG["e1_lr"], micro * accum, micro, CFG["e1_warmup"], lambda e: 0,
                         "probe_mem", ckpt=ck)
                if device.type == "cuda":
                    r["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
                    r["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
                else:
                    r["peak_alloc_gib"] = r["peak_reserved_gib"] = 0.0
                r["max_len"] = max(len(s) for s in big)
                load_lora(names, params, init)
                st = train_lm(model, params, device, seqs, 1, CFG["e1_lr"], CFG["e1_bs"], micro, CFG["e1_warmup"],
                              lambda e: seed, "probe_speed", max_steps=CFG["probe_steps"], ckpt=ck)
                r["s_per_step"] = float(np.mean(st["times"][CFG["probe_skip"]:]))
                r["oom"] = False
            except torch.cuda.OutOfMemoryError:
                r["oom"] = True
                model.zero_grad(set_to_none=True)
                set_ckpt(model, False)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            r["ok"] = (not r["oom"]) and r.get("peak_reserved_gib", 99) <= CFG["probe_mem_gib"]
            log(f"  탐침 {micro}×{accum} ckpt {'켬' if ck else '끔'}: " +
                ("OOM" if r["oom"] else f"최대 메모리 allocated {r['peak_alloc_gib']:.2f} / reserved {r['peak_reserved_gib']:.2f} GiB "
                 f"(배치 최대 길이 {r['max_len']}), s/스텝 {r['s_per_step']:.3f}") + f" -> {'후보' if r['ok'] else '제외'}")
            res.append(r)
    load_lora(names, params, init)
    ok = [r for r in res if r["ok"]]
    if not ok:
        return res, None
    best = min(r["s_per_step"] for r in ok)
    near = [r for r in ok if r["s_per_step"] <= best * 1.05]
    near.sort(key=lambda r: (r["ckpt"], -r["micro"]))  # 5% 안 동률: checkpointing 끔, 큰 마이크로 배치 우선
    return res, near[0]


# ---------------------------------------------------------------- 시간 추정
def job_estimate(job, n_e1, n_train_c, sps, n_all):
    """한 라벨 작업의 예상 초. sps = 탐침 E1 s/스텝(실효 16행)."""
    b, seed, lab, todo = job
    per_row = sps / CFG["e1_bs"]
    t = CFG["overhead_min"] * 60
    if "e1" in todo:
        t += math.ceil(n_e1 / CFG["e1_bs"]) * sps
    if "sc" in todo:
        t += n_all * per_row / 3  # E1 점수 (순전파만 ≈ 학습의 1/3, 추정)
        t += 5 * CFG["e2_epochs"] * n_train_c * 0.8 * per_row  # E2 fold 5개
        t += n_all * per_row / 3  # E2 점수
    if "full" in todo:
        t += CFG["e2_epochs"] * n_train_c * per_row
    return t


def n_gpus():
    if CFG["device"] != "auto":
        return int(SMOKE.get("n_workers", 1))
    try:
        torch = get_torch()
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


# ---------------------------------------------------------------- 하위 명령
def cmd_plan(stage):
    torch = get_torch()
    S = STAGES[stage]
    os.makedirs(WORK, exist_ok=True)
    log(f"== H16 plan {stage} {el()} | torch {torch.__version__} | GPU {torch.cuda.device_count()}개 "
        f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]} | 입력 {INPUT} | 실행 폴더 {WORK}")
    import transformers
    log(f"  transformers {transformers.__version__} | SMOKE {SMOKE}")
    tt = load_train()
    for b, seed, lab, todo in S["jobs"]:  # 앞 커널 출력이 필요한 작업(m1의 G E2 전체)은 학습 전에 확인
        if "e1_load" in todo and not find_resume(f"adapters/{lab}_s{seed}_e1.pt"):
            log(f"== H16 FAIL == {lab} s{seed} E1 어댑터가 입력에 없습니다 (P0 커널 출력이 필요)")
            sys.exit(6)
    device = pick_device()
    model, tok, mc, loras, params, names, mdir = build_model(device)
    ok, got, npar = config_check(mc, params, loras, mdir)
    if not ok and not SMOKE:
        log("== H16 FAIL == R8 config 또는 LoRA 파라미터 수가 다릅니다 (S2에 알림)")
        sys.exit(3)
    seqs_tr, ncut_tr = tokenize(tok, tt["text"].tolist())
    log(f"[R8] train 지문 {len(seqs_tr)}개 중 511토큰 넘어 잘린 지문 {ncut_tr}개 ({ncut_tr / len(seqs_tr):.4f}) | "
        f"글 토큰 수 중앙값 {int(np.median([len(s) - 1 for s in seqs_tr]))}, 평균 {np.mean([len(s) - 1 for s in seqs_tr]):.1f}")
    # 탐침: 이전 커널의 probe.json이 있으면 그대로 씀(이어 하기)
    prev = find_one("probe.json", required=False)
    first = S["jobs"][0]
    if prev and json.load(open(prev)).get("stage") == stage:
        pj = json.load(open(prev))
        log(f"  탐침: 이전 결과 {prev} 사용 -> {pj['chosen']}")
    elif CFG["probe"] != "run":
        pj = dict(stage=stage, results=[], chosen=CFG["probe"], label=first[2], fixed=True)
        log(f"  탐침 건너뜀(SMOKE): {pj['chosen']}")
    else:
        e1 = load_e1(first[0], first[1], first[2])
        seqs_e1, _ = tokenize(tok, e1)
        log(f"  탐침 ({first[2]} E1 {len(seqs_e1):,}행) {el()}")
        res, ch = probe(model, params, names, loras, device, seqs_e1, first[1])
        pj = dict(stage=stage, results=res, chosen=ch, label=first[2])
        if ch is None:
            json.dump(pj, open(os.path.join(WORK, "probe.json"), "w"), indent=1)
            log("== H16 STOP 탐침 == 모든 후보가 OOM이거나 13.5GiB 넘음 (S2에 알림)")
            sys.exit(4)
    json.dump(pj, open(os.path.join(WORK, "probe.json"), "w"), indent=1)
    ch = pj["chosen"]
    log(f"  선택: 마이크로 {ch['micro']} × 누적 {ch['accum']}, checkpointing {'켬' if ch['ckpt'] else '끔'}, s/스텝 {ch.get('s_per_step')}")
    # 시간 추정과 일꾼 나누기
    sps = ch.get("s_per_step") or 1.0
    ng = n_gpus()
    est = []
    for job in S["jobs"]:
        b, seed, lab, todo = job
        n_e1 = len(load_e1(b, seed, lab)) if "e1" in todo else 0
        n_c = int((tt["model"] == lab).sum())
        est.append(job_estimate(job, n_e1, n_c, sps, len(tt)))
    loads = [0.0] * ng
    assign = [[] for _ in range(ng)]
    for j in sorted(range(len(est)), key=lambda j: -est[j]):  # 큰 작업부터 가장 가벼운 일꾼에
        w = int(np.argmin(loads))
        assign[w].append(j)
        loads[w] += est[j]
    for a in assign:
        a.sort()
    elapsed_h = (time.time() - T_START) / 3600
    total_h = elapsed_h + max(loads) / 3600
    limit = S["limit_h"] * CFG["limit_scale"]
    log(f"  예상 (탐침 s/스텝 기준, 추정): 작업별 " + ", ".join(f"{S['jobs'][j][2]} s{S['jobs'][j][1]} {est[j] / 3600:.2f}h" for j in range(len(est)))
        + f" | 일꾼 {ng}개 몫 " + ", ".join(f"{l / 3600:.2f}h" for l in loads) + f" | 지금까지 {elapsed_h:.2f}h | 커널 전체 예상 {total_h:.2f}h "
        f"(한도 {limit}h)")
    plan = dict(stage=stage, n_workers=ng, assign=[[S["jobs"][j][:3] + (list(S["jobs"][j][3]),) for j in a] for a in assign],
                est_h=[e / 3600 for e in est], total_h=total_h, limit_h=limit, chosen=ch, probe_sec=None,
                ncut_train=ncut_tr, config=got, lora_params=npar)
    json.dump(plan, open(os.path.join(WORK, "plan.json"), "w"), indent=1, default=str)
    if total_h > limit:
        log(f"== H16 STOP 시간 == 예상 {total_h:.2f}h > 한도 {limit}h: 학습을 시작하지 않습니다 (S2에 알림)")
        sys.exit(5)
    log(f"== H16 PLAN OK {stage} == {el()}")


def save_part(path, **kw):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def find_resume(name):
    """WORK에 없고 INPUT(이전 커널 출력)에 있으면 WORK로 복사."""
    import shutil
    dst = os.path.join(WORK, name)
    if os.path.exists(dst):
        return dst
    hits = sorted(glob.glob(os.path.join(INPUT, "**", os.path.basename(name)), recursive=True))
    if hits:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(hits[0], dst)
        log(f"  이어 하기: 입력에서 복사 {hits[0]} -> {dst}")
        return dst
    return None


def over_time():
    return (time.time() - T_START) / 3600 > CFG["kernel_hard_h"]


def cmd_work(stage, wi):
    torch = get_torch()
    plan = json.load(open(os.path.join(WORK, "plan.json")))
    my = plan["assign"][wi]
    ch = plan["chosen"]
    os.makedirs(os.path.join(WORK, "adapters"), exist_ok=True)
    os.makedirs(os.path.join(WORK, "parts"), exist_ok=True)
    device = pick_device()
    log(f"== H16 work {stage} 일꾼 {wi} {el()} | 장치 {device} "
        f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else ''} | 작업 {[j[2] + ' s' + str(j[1]) for j in my]}")
    tt = load_train()
    model, tok, mc, loras, params, names, mdir = build_model(device)
    seqs_tr, _ = tokenize(tok, tt["text"].tolist())
    y = tt["y"].values
    fold = tt["fold"].values
    stop_after = os.environ.get("NTL_H16_STOP_AFTER", "")
    for b, seed, lab, todo in my:
        c = LABELS.index(lab)
        tag = f"{lab}_s{seed}"
        info_path = os.path.join(WORK, "parts", f"{tag}_info.json")
        info = json.load(open(find_resume(f"parts/{tag}_info.json"))) if find_resume(f"parts/{tag}_info.json") else {}
        info.update(label=lab, seed=seed, bundle=b, worker=wi, device=str(device))
        t_job = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        # ---------------- E1
        e1p = f"adapters/{tag}_e1.pt"
        have = find_resume(e1p)
        if have:
            st = torch.load(have, map_location="cpu")
            load_lora(names, params, st)
            log(f"[{tag}] E1 어댑터 읽음 {have} (학습 건너뜀) {el()}")
        elif "e1_load" in todo:
            log(f"== H16 FAIL == [{tag}] E1 어댑터 {e1p}가 입력에 없습니다 (P0 커널 출력이 필요)")
            sys.exit(6)
        else:
            texts = load_e1(b, seed, lab)
            seqs, ncut = tokenize(tok, texts)
            log(f"[{tag}] E1 {len(seqs):,}행, 511토큰 넘어 잘린 행 {ncut} ({ncut / len(seqs):.4f}), 글 토큰 평균 "
                f"{np.mean([len(s) - 1 for s in seqs]):.1f} | 마이크로 {ch['micro']} × 누적 {CFG['e1_bs'] // ch['micro']} "
                f"ckpt {ch['ckpt']} {el()}")
            reset_lora(loras, seed)
            curve = []
            stt = train_lm(model, params, device, seqs, CFG["e1_epochs"], CFG["e1_lr"], CFG["e1_bs"], ch["micro"], CFG["e1_warmup"],
                           lambda e: seed, f"{tag}_e1", curve=curve, ckpt=ch["ckpt"])
            pd.DataFrame(curve).assign(label=lab, seed=seed).to_csv(os.path.join(WORK, "parts", f"{tag}_e1_curve.csv"), index=False)
            frac_skip = stt["skipped"] / max(1, stt["steps"])
            log(f"[{tag}] E1 끝: {stt['steps']}스텝, {stt['sec']:.0f}초 ({stt['s_per_step']:.3f} s/스텝), 손실 처음 {stt['loss_first']:.4f} "
                f"-> 마지막 10% {stt['loss_last10']:.4f}, GradScaler 건너뜀 {stt['skipped']} ({frac_skip:.4f}), "
                f"첫 갱신 LoRA B grad norm {stt['first_B_grad_norm']:.4g} {el()}")
            info["e1"] = {k: v for k, v in stt.items() if k != "times"}
            info["e1"].update(rows=len(seqs), ncut=ncut)
            if frac_skip > 0.02 or not np.isfinite(stt["loss_last10"]):
                json.dump(info, open(info_path, "w"), indent=1)
                log(f"== H16 STOP 비정상 손실 == [{tag}] 건너뛴 스텝 비율 {frac_skip:.4f} (> 0.02?) 또는 마지막 10% 손실 {stt['loss_last10']}")
                sys.exit(7)
            if not (stt["first_B_grad_norm"] and stt["first_B_grad_norm"] > 0):
                log(f"== H16 FAIL == [{tag}] 첫 갱신 LoRA B grad norm {stt['first_B_grad_norm']} (R8 기대 > 0)")
                sys.exit(8)
            torch.save(lora_state(names, params), os.path.join(WORK, e1p))
            json.dump(info, open(info_path, "w"), indent=1)
            if stop_after == f"e1:{lab}":
                log(f"== H16 STOP 점검 == NTL_H16_STOP_AFTER {stop_after}")
                sys.exit(9)
        e1_state = lora_state(names, params)
        # ---------------- E1 점수 + E2 fold
        if "sc" in todo:
            p1 = f"parts/{tag}_e1score.npz"
            if not find_resume(p1):
                ts = time.time()
                s, ssum, nt = score(model, device, seqs_tr)
                save_part(os.path.join(WORK, p1), s=s, sum=ssum, ntok=nt)
                log(f"[{tag}] E1 점수 2,699행 {time.time() - ts:.0f}초 | 정답 {lab} 지문 평균 s {s[y == c].mean():.4f}, 그 밖 {s[y != c].mean():.4f} {el()}")
            for k in range(5):
                pk = f"parts/{tag}_e2f{k}.npz"
                if find_resume(pk):
                    continue
                if over_time():
                    log(f"== H16 STOP 시간 == 커널 {CFG['kernel_hard_h']}h 넘음, 다음 커널에서 이어 함")
                    sys.exit(10)
                tr_rows = np.where((y == c) & (fold != k))[0]
                if CFG["cap_e2_rows"]:
                    tr_rows = tr_rows[: CFG["cap_e2_rows"]]
                assert (fold[tr_rows] != k).all()
                load_lora(names, params, e1_state)
                get_torch().manual_seed(seed * 1000 + 100 + k)
                st2 = train_lm(model, params, device, [seqs_tr[i] for i in tr_rows], CFG["e2_epochs"], CFG["e2_lr"], CFG["e2_bs"],
                               min(ch["micro"], CFG["e2_bs"]), CFG["e2_warmup"], lambda e, k=k: seed + 100 * k + e, f"{tag}_e2f{k}",
                               ckpt=ch["ckpt"])
                te = np.where(fold == k)[0]
                s, ssum, nt = score(model, device, [seqs_tr[i] for i in te])
                save_part(os.path.join(WORK, pk), rows=te, s=s, sum=ssum, ntok=nt, train_rows=tr_rows)
                info.setdefault("e2", {})[str(k)] = {kk: v for kk, v in st2.items() if kk != "times"} | dict(n_train=len(tr_rows))
                json.dump(info, open(info_path, "w"), indent=1)
                log(f"[{tag}] E2 fold {k}: 학습 {len(tr_rows)}행 (fold {k} 지문 {int((fold[tr_rows] == k).sum())}개), {st2['steps']}스텝 "
                    f"{st2['sec']:.0f}초, 손실 {st2['loss_first']:.4f} -> {st2['loss_last10']:.4f}, 건너뜀 {st2['skipped']} | "
                    f"fold {k} {len(te)}행 점수, 정답 {lab} 평균 s {s[y[te] == c].mean():.4f} {el()}")
        # ---------------- E2 전체
        if "full" in todo:
            pf = f"adapters/{tag}_full.pt"
            if not find_resume(pf):
                tr_rows = np.where(y == c)[0]
                if CFG["cap_e2_rows"]:
                    tr_rows = tr_rows[: CFG["cap_e2_rows"]]
                load_lora(names, params, e1_state)
                get_torch().manual_seed(seed * 1000 + 100 + 5)
                st3 = train_lm(model, params, device, [seqs_tr[i] for i in tr_rows], CFG["e2_epochs"], CFG["e2_lr"], CFG["e2_bs"],
                               min(ch["micro"], CFG["e2_bs"]), CFG["e2_warmup"], lambda e: seed + 500 + e, f"{tag}_full", ckpt=ch["ckpt"])
                torch.save(lora_state(names, params), os.path.join(WORK, pf))
                info["full"] = {kk: v for kk, v in st3.items() if kk != "times"} | dict(n_train=len(tr_rows))
                log(f"[{tag}] E2 전체: 학습 {len(tr_rows)}행, {st3['steps']}스텝 {st3['sec']:.0f}초, 손실 {st3['loss_first']:.4f} -> "
                    f"{st3['loss_last10']:.4f} -> {pf} {el()}")
        info["job_sec"] = info.get("job_sec", 0) + round(time.time() - t_job, 1)
        if device.type == "cuda":
            info["peak_alloc_gib"] = max(info.get("peak_alloc_gib", 0), torch.cuda.max_memory_allocated() / 2 ** 30)
        json.dump(info, open(info_path, "w"), indent=1)
        log(f"[{tag}] 작업 끝 ({info['job_sec']:.0f}초, 최대 메모리 {info.get('peak_alloc_gib', 0):.2f} GiB) {el()}")
    log(f"== H16 WORK DONE {stage} 일꾼 {wi} == {el()}")


def cmd_merge(stage):
    S = STAGES[stage]
    tt = load_train()
    ids, y, fold = tt["id"].values.astype(str), tt["y"].values, tt["fold"].values
    N = len(tt)
    ok = True
    times = dict(stage=stage, plan=json.load(open(os.path.join(WORK, "plan.json"))), jobs={})
    curves = []
    for b, seed, lab, todo in S["jobs"]:
        tag = f"{lab}_s{seed}"
        ip = os.path.join(WORK, "parts", f"{tag}_info.json")
        if os.path.exists(ip):
            times["jobs"][tag] = json.load(open(ip))
        cp = os.path.join(WORK, "parts", f"{tag}_e1_curve.csv")
        if os.path.exists(cp):
            curves.append(pd.read_csv(cp))
        for need in ([f"adapters/{tag}_e1.pt"] if "e1" in todo else []) + ([f"adapters/{tag}_full.pt"] if "full" in todo else []):
            if not os.path.exists(os.path.join(WORK, need)):
                log(f"  없음: {need}")
                ok = False
    for b, seed in S["merge"]:
        labs = BUNDLES[b]
        K = len(labs)
        out = {k: np.full((N, K), np.nan) for k in ("s_e2", "s_e1", "sum_e2", "sum_e1")}
        ntok = None
        for j, lab in enumerate(labs):
            tag = f"{lab}_s{seed}"
            e1 = np.load(os.path.join(WORK, "parts", f"{tag}_e1score.npz"))
            out["s_e1"][:, j], out["sum_e1"][:, j] = e1["s"], e1["sum"]
            ntok = e1["ntok"] if ntok is None else ntok
            assert (e1["ntok"] == ntok).all()
            for k in range(5):
                p = np.load(os.path.join(WORK, "parts", f"{tag}_e2f{k}.npz"))
                assert (fold[p["rows"]] == k).all() and len(p["rows"]) == int((fold == k).sum())
                assert not np.isin(p["train_rows"], np.where(fold == k)[0]).any()
                out["s_e2"][p["rows"], j], out["sum_e2"][p["rows"], j] = p["s"], p["sum"]
                assert (p["ntok"] == ntok[p["rows"]]).all()
        fin = all(np.isfinite(v).all() for v in out.values())
        ok &= fin
        path = os.path.join(WORK, f"h16_scores_{b}_s{seed}.npz")
        np.savez(path, **out, ntok=ntok, labels=np.array(labs), ids=ids, y=y, fold=fold)
        log(f"[R8] {os.path.basename(path)}: 키 {sorted(out)} [{N} × {K}], 값 유한 {'맞음' if fin else '틀림'}, ids·y·fold = train_folds 표 | "
            f"라벨 LM별 평균 s_e2 " + ", ".join(f"{l} {np.nanmean(out['s_e2'][:, j]):.4f}" for j, l in enumerate(labs)))
        for j, l in enumerate(labs):
            c = LABELS.index(l)
            log(f"    {l} LM: 정답 {l} 지문 평균 s_e2 {out['s_e2'][y == c, j].mean():.4f} / s_e1 {out['s_e1'][y == c, j].mean():.4f} | "
                f"그 밖 지문 s_e2 {out['s_e2'][y != c, j].mean():.4f} / s_e1 {out['s_e1'][y != c, j].mean():.4f}")
    if curves:
        pd.concat(curves, ignore_index=True).to_csv(os.path.join(WORK, "train_log.csv"), index=False)
    times["kernel_h"] = (time.time() - T_START) / 3600
    json.dump(times, open(os.path.join(WORK, "times.json"), "w"), indent=1, default=str)
    if not ok:
        log("== H16 FAIL == merge 점검 어긋남")
        sys.exit(11)
    log(f"== H16 KERNEL DONE {stage} == {el()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "work", "merge"])
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    {"plan": lambda: cmd_plan(a.stage), "work": lambda: cmd_work(a.stage, a.worker), "merge": lambda: cmd_merge(a.stage)}[a.cmd]()
