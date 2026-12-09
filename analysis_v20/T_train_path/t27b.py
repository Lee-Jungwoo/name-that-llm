"""v20-T (ours): train the public Qwen3.8-27B reader (Run 6A closest, fold 0: LoRA r16 + 18-way head) further on 2x T4.

Modes
  probe  K0: copy/load the NF4 base (d27b path), score with d27b's own hooks (fold identification + fold-0 baseline),
         swap in trainable LoRA, check step-0 equality, find the micro batch (4 -> 2 -> 1) and time training, save/load roundtrip.
  train  K2 sessions: stage list (pool rows, official folds 1-4 / all), 8.3h self-stop with a resumable checkpoint, fold-0 checks,
         fold-0 evaluation with the EMA weights at the end, adapter export in the PEFT key layout of the public adapter.

Model loading, the T4 gated delta rule and the adapter key layout come from d27b.py (itself the public notebook
tarunnn123/ntl-27b-reader-on-2x-t4-run-6a-closest, Apache 2.0). Training settings follow the adapter's dataset card
(closest-first stage: LR 5e-5 / head 1.5e-4, batch 32; official stage: LR 2.5e-5 / head 1e-4, batch 16, EMA 0.95;
LoRA dropout 0.05, weight decay 0.01, gradient checkpointing).
"""
import argparse
import re
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import d27b
from d27b import LABELS, MAX_LEN

T0 = time.time()
REC = dict(script="t27b")
LAB_IDX = {l: i for i, l in enumerate(LABELS)}
DEV0, AMP_DEV = "cuda:0", "cuda"      # CPU tests set both to "cpu"


def log(*a):
    print(f"[t27b {time.strftime('%H:%M:%S')} | {(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def elapsed_h(t_start):
    return (time.time() - t_start) / 3600


# ------------------------------------------------------------------------------------------------ pure-python parts (CPU tested)
def balanced_accuracy(y, p, n_classes=18):
    y, p = np.asarray(y), np.asarray(p)
    rec = [float((p[y == k] == k).mean()) for k in range(n_classes) if (y == k).any()]
    return float(np.mean(rec)) if rec else float("nan")


def nll_rows(logits, y):
    z = logits - logits.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y]


def identify_fold(folds, sample_idx, nll, min_gap=0.4, min_hit=0.6):
    """Which candidate split's fold the adapter never saw. folds: DataFrame (id, prompt_id, cand...), rows aligned with train;
    sample_idx: train row indices scored; nll: their true-label NLL. Returns dict(method, cand, fold, prompts, table)."""
    cands = [c for c in folds.columns if c not in ("id", "prompt_id")]
    s = folds.iloc[sample_idx].assign(nll=nll)
    per_prompt = s.groupby("prompt_id").nll.mean().sort_values(ascending=False)
    top = set(per_prompt.index[:30])
    table, best = {}, None
    for c in cands:
        m = s.groupby(c).nll.mean()
        k = int(m.idxmax())
        others = float(m.drop(k).mean())
        prompts = set(folds.prompt_id[folds[c] == k])
        hit = len(prompts & top) / max(1, len(prompts))
        table[c] = dict(fold=k, nll_fold=round(float(m[k]), 4), nll_others=round(others, 4), gap=round(float(m[k]) - others, 4),
                        hit_top30=round(hit, 3), by_fold={int(i): round(float(v), 4) for i, v in m.items()})
        if best is None or table[c]["gap"] > table[best]["gap"]:
            best = c
    t = table[best]
    if t["gap"] >= min_gap and t["hit_top30"] >= min_hit:
        prompts = sorted(folds.prompt_id[folds[best] == t["fold"]].unique().tolist())
        return dict(method="candidate", cand=best, fold=t["fold"], prompts=prompts, table=table)
    return dict(method="fallback_top30", cand=None, fold=None, prompts=sorted(top), table=table)


def stratified_sample(df, per_group, key, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _, g in df.groupby(key, sort=True):
        idx = g.index.to_numpy()
        out.extend(rng.choice(idx, size=min(per_group, len(idx)), replace=False).tolist())
    return sorted(out)


def plan_updates(n_rows, eff_batch, epochs, seed):
    """Row index lists, one per optimizer update (the last one may be short), epochs reshuffled with seed + e."""
    ups = []
    for e in range(epochs):
        order = np.random.default_rng(seed + e).permutation(n_rows)
        ups.extend(order[i:i + eff_batch].tolist() for i in range(0, n_rows, eff_batch))
    return ups


def micro_batches(rows, lengths, mb):
    """Split one update's rows into micro batches of similar length (longest first). Gradient is the same sum."""
    rows = sorted(rows, key=lambda j: -lengths[j])
    return [rows[i:i + mb] for i in range(0, len(rows), mb)]


def lr_factor(step, total, warmup_frac=0.05):
    w = max(1, int(round(total * warmup_frac)))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - w) / max(1, total - w))))


def check_points(total, n=4):
    """Update indices after which the fold-0 check runs: 25/50/75/100% of a stage."""
    return sorted({max(1, int(round(total * k / n))) - 1 for k in range(1, n + 1)})


# ------------------------------------------------------------------------------------------------ torch parts
def _l2n32(x, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def train_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                                 use_qk_l2norm_in_kernel=False, **kwargs):
    """d27b's T4 kernel with q/k L2-normalised in float32 first. d27b normalises the fp16 q/k, and the fp16 rsqrt backward
    (-0.5 g rsqrt(s)^3) overflows for small-norm keys -> NaN LoRA grads in every row at any loss scale (K0c, 12-10)."""
    dt = query.dtype
    if use_qk_l2norm_in_kernel:
        query, key = _l2n32(query), _l2n32(key)
    out, st = d27b.triangular_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=chunk_size, initial_state=initial_state,
                                                     output_final_state=output_final_state, use_qk_l2norm_in_kernel=False, **kwargs)
    return out.to(dt), st


def install_train_kernel(model):
    n = 0
    for layer in model.model.language_model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.chunk_gated_delta_rule = train_chunk_gated_delta_rule
            n += 1
    REC["train_kernel_layers"] = n
    return n


def gpu_load(input_root, temp, local):
    """d27b.main's load path: inputs check, sequential shard copy, wheels, NF4 base. Returns (model, tok, loc, staged)."""
    loc = d27b.locate(input_root)
    REC["check"], _ = d27b.check_inputs(loc)
    staged, REC["stage"] = d27b.stage_shards(loc["shards"], local)
    py38 = temp / "d27b_py38"
    t = time.time()
    if not (py38 / "transformers").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check",
                        "--quiet", "--target", str(py38), *loc["wheels"]], check=True)
    REC["install_s"] = round(time.time() - t, 1)
    d27b.gpu_setup(py38)
    global torch, F
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    t = time.time()
    model = d27b.load_backbone(d27b.build_base(temp / "d27b_base", staged, loc["reference"]))
    tok = AutoTokenizer.from_pretrained(loc["reference"], local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    REC["load_s"] = round(time.time() - t, 1)
    log(f"27B NF4 loaded in {REC['load_s']} s, GPU {[round(torch.cuda.memory_allocated(d) / 2**30, 2) for d in range(2)]} GiB")
    return model, tok, loc, staged


def hook_snapshot(model):
    return {name: set(m._forward_hooks.keys()) for name, m in model.named_modules()}


def remove_new_hooks(model, before):
    n = 0
    for name, m in model.named_modules():
        for k in list(m._forward_hooks.keys()):
            if k not in before.get(name, set()):
                del m._forward_hooks[k]
                n += 1
    return n


class TrainLoRA:
    """Trainable LoRA (fp32 A, B per adapted linear, PEFT keys kept) as forward hooks + the 18-way head, on the model's devices."""

    def __init__(self, model, state, cfg, dropout=0.05):
        import torch.nn as nn
        self.model, self.cfg, self.dropout, self.training = model, cfg, dropout, False
        self.r, self.scale = int(cfg["r"]), float(cfg["lora_alpha"]) / int(cfg["r"])
        self.keys, self.A, self.B, self.handles = [], {}, {}, []
        for key in sorted(k for k in state if k.endswith(".lora_A.weight")):
            name = key.removesuffix(".lora_A.weight").replace("base_model.model.model.", "model.", 1)
            mod = model.get_submodule(name)
            a = nn.Parameter(state[key].to(mod.weight.device, torch.float32).clone())
            b = nn.Parameter(state[key.replace(".lora_A.", ".lora_B.")].to(mod.weight.device, torch.float32).clone())
            assert a.shape == (self.r, mod.in_features) and b.shape == (mod.out_features, self.r), name
            self.keys.append(key)
            self.A[key], self.B[key] = a, b
            self.handles.append(mod.register_forward_hook(self._hook(a, b)))
        self.head = nn.Parameter(state["base_model.model.score.weight"].to(model.score.weight.device, torch.float32).clone())
        assert self.head.shape[0] == 18

    def _hook(self, a, b):
        def h(m, args, out):
            x = args[0].float()
            if self.training and self.dropout > 0:
                x = F.dropout(x, self.dropout, True)
            return (out.float() + self.scale * F.linear(F.linear(x, a), b)).to(out.dtype)
        return h

    def lora_params(self):
        return [p for k in self.keys for p in (self.A[k], self.B[k])]

    def state(self):
        st = {k: self.A[k].detach().cpu().clone() for k in self.keys}
        st.update({k.replace(".lora_A.", ".lora_B."): self.B[k].detach().cpu().clone() for k in self.keys})
        st["base_model.model.score.weight"] = self.head.detach().cpu().clone()
        return st

    def load(self, st):
        with torch.no_grad():
            for k in self.keys:
                self.A[k].copy_(st[k])
                self.B[k].copy_(st[k.replace(".lora_A.", ".lora_B.")])
            self.head.copy_(st["base_model.model.score.weight"])

    def n_params(self):
        return sum(p.numel() for p in self.lora_params()) + self.head.numel()


class Engine:
    def __init__(self, model, tok, lora):
        self.model, self.tok, self.lora = model, tok, lora

    def tokenize(self, texts):
        ids = self.tok(list(texts), add_special_tokens=True, truncation=True, max_length=MAX_LEN)["input_ids"]
        return [x or [self.tok.eos_token_id] for x in ids]

    def logits(self, batch_ids):
        batch = self.tok.pad({"input_ids": batch_ids}, padding=True, return_tensors="pt")
        ids, mask = batch.input_ids.to(DEV0), batch.attention_mask.to(DEV0)
        hidden = self.model.model.language_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(hidden), device=hidden.device), (mask.sum(1) - 1).to(hidden.device)]
        return F.linear(last.to(self.lora.head.device, torch.float32), self.lora.head)

    def set_train(self, on):
        self.lora.training = on
        self.model.train(on)

    def score(self, ids_list, batch=4, deadline=None, what="eval"):
        """Eval-mode logits for every row (longest first, halving on OOM)."""
        self.set_train(False)
        order = np.argsort([-len(x) for x in ids_list], kind="stable")
        out = np.zeros((len(ids_list), 18), np.float32)
        done = np.zeros(len(ids_list), bool)
        bs, i, t = batch, 0, time.time()
        while i < len(order):
            if deadline is not None and time.time() > deadline:
                log(f"{what}: deadline, {len(order) - i} rows unscored")
                break
            idx = order[i:i + bs]
            try:
                with torch.no_grad():
                    out[idx] = self.logits([ids_list[j] for j in idx]).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                assert bs > 1, "OOM at eval batch 1"
                bs //= 2
                continue
            done[idx] = True
            i += len(idx)
        log(f"{what}: {done.sum()}/{len(done)} rows in {time.time() - t:.0f} s ({(time.time() - t) / max(1, done.sum()):.3f} s/row)")
        return out, done


class Trainer:
    """AdamW (LoRA lr, head lr), fp16 autocast-free (the base already runs fp16) + GradScaler, optional EMA."""

    def __init__(self, eng, lr, head_lr, total_updates, wd=0.01, ema=None, init_scale=2.0 ** 12):
        self.eng, self.total, self.step_i = eng, total_updates, 0
        lp = eng.lora.lora_params()
        self.opt = torch.optim.AdamW([dict(params=lp, lr=lr), dict(params=[eng.lora.head], lr=head_lr)], weight_decay=wd,
                                     betas=(0.9, 0.999), eps=1e-8)
        self.base_lr = [lr, head_lr]
        self.scaler = torch.amp.GradScaler(AMP_DEV, init_scale=init_scale, enabled=AMP_DEV == "cuda")
        self.ema_decay = ema
        self.ema = None
        if ema:
            self.ema = {k: v.detach().clone() for k, v in self._named().items()}
        self.skipped = 0

    def _named(self):
        lo = self.eng.lora
        d = {k: lo.A[k] for k in lo.keys}
        d.update({k.replace(".lora_A.", ".lora_B."): lo.B[k] for k in lo.keys})
        d["base_model.model.score.weight"] = lo.head
        return d

    def update(self, ids_list, labels, rows, mb):
        """One optimizer update over `rows` (indices into ids_list), micro batches of mb. Returns (loss, n_tokens)."""
        eng = self.eng
        eng.set_train(True)
        lens = [len(x) for x in ids_list]
        f = lr_factor(self.step_i, self.total)
        for g, base in zip(self.opt.param_groups, self.base_lr):
            g["lr"] = base * f
        self.opt.zero_grad(set_to_none=True)
        tot, ntok = 0.0, 0
        for chunk in micro_batches(rows, lens, mb):
            y = torch.tensor([labels[j] for j in chunk], device=eng.lora.head.device)
            logits = eng.logits([ids_list[j] for j in chunk])
            loss = F.cross_entropy(logits, y, reduction="sum") / len(rows)
            self.scaler.scale(loss).backward()
            tot += float(loss.detach())
            ntok += sum(lens[j] for j in chunk)
        scale_before = self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        self.last_skipped = self.scaler.get_scale() < scale_before
        if self.last_skipped:
            self.skipped += 1
        if self.ema is not None:
            with torch.no_grad():
                for k, p in self._named().items():
                    self.ema[k].mul_(self.ema_decay).add_(p.detach(), alpha=1 - self.ema_decay)
        self.step_i += 1
        return tot, ntok

    def state(self):
        return dict(opt=self.opt.state_dict(), scaler=self.scaler.state_dict(), step_i=self.step_i, skipped=self.skipped,
                    ema={k: v.cpu() for k, v in self.ema.items()} if self.ema is not None else None)

    def load(self, st):
        self.opt.load_state_dict(st["opt"])
        self.scaler.load_state_dict(st["scaler"])
        self.step_i, self.skipped = st["step_i"], st["skipped"]
        if st.get("ema") is not None:
            self.ema = {k: v.to(self._named()[k].device) for k, v in st["ema"].items()}

    def ema_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.ema.items()}


def peak_gib():
    return [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(2)]


def reset_peak():
    for d in range(2):
        torch.cuda.reset_peak_memory_stats(d)


def read_train(comp_root):
    tr = pd.read_csv(comp_root / "train.csv")
    tr["y"] = tr.model.map(LAB_IDX)
    assert tr.y.notna().all() and len(tr) == 2699
    return tr


def find_data(input_root):
    hits = sorted(input_root.glob("**/ntl-v20t-data/rows_v20t.parquet")) or sorted(input_root.glob("**/rows_v20t.parquet"))
    assert hits, "ntl-v20t-data is not attached"
    return hits[0].parent


def find_comp(input_root):
    hits = sorted(input_root.glob("**/name-that-llm/train.csv")) or sorted(input_root.glob("**/train.csv"))
    assert hits, "competition data is not attached"
    return hits[0].parent


# ------------------------------------------------------------------------------------------------ K0 probe
def run_probe_lite(a):
    """K0b: no scoring. Trainable LoRA straight from the adapter, 8 real updates (16 rows, mb 4, LR 2.5e-5 / 1e-4) to check
    that the optimizer actually steps (GradScaler skips), the speed, the memory and that the weights move."""
    t_start = T0
    input_root, temp, work = Path(a.input_root), Path(a.temp), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    res = dict(stage="start", lite=True)
    try:
        tr = read_train(find_comp(input_root))
        model, tok, loc, staged = gpu_load(input_root, temp, Path(a.local))
        install_train_kernel(model)
        res["load_h"] = round(elapsed_h(t_start), 3)
        from safetensors.torch import load_file
        cfg = json.loads((loc["adapter"] / "adapter_config.json").read_text())
        st0 = load_file(str(loc["adapter"] / "adapter_model.safetensors"))
        lora = TrainLoRA(model, st0, cfg)
        eng = Engine(model, tok, lora)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        rows = np.random.default_rng(2).choice(len(tr), 16 * a.updates, replace=False)
        ids_list = eng.tokenize(tr.text.iloc[rows].tolist())
        labels = tr.y.values[rows].tolist()
        trn = Trainer(eng, 2.5e-5, 1e-4, total_updates=a.updates, init_scale=a.init_scale)
        trn.step_i = max(0, int(0.05 * a.updates))         # skip the warmup ramp: full LR from the first update
        reset_peak()
        ups = []
        for u in range(a.updates):
            torch.cuda.synchronize()
            t = time.time()
            sc = trn.scaler.get_scale()
            loss, ntok = trn.update(ids_list, labels, list(range(16 * u, 16 * u + 16)), a.mb)
            torch.cuda.synchronize()
            ups.append(dict(u=u, s=round(time.time() - t, 2), loss=round(loss, 4), scale_before=sc, skipped=bool(trn.last_skipped)))
            log(f"update {u}: {ups[-1]}")
        delta = sum(float((lora.A[k].detach().cpu() - st0[k]).float().norm() ** 2) for k in lora.keys) ** 0.5
        hd = float((lora.head.detach().cpu() - st0["base_model.model.score.weight"]).norm())
        stepped = sum(not x["skipped"] for x in ups)
        r = sum(x["s"] for x in ups[1:]) / (16 * (a.updates - 1))
        res.update(updates=ups, stepped=stepped, skipped=trn.skipped, final_scale=trn.scaler.get_scale(), lora_A_delta=delta,
                   head_delta=hd, r=round(r, 3), mb=a.mb, peak_gib=peak_gib(), total_h=round(elapsed_h(t_start), 3), stage="timed")
        ok = stepped >= a.updates // 2 and delta > 0 and all(math.isfinite(x["loss"]) for x in ups)
        res["stage"] = "pass" if ok else "fail"
        res["rec"] = REC
        (work / "probe_lite.json").write_text(json.dumps(res, indent=1, default=str))
        if ok:
            print(f"== T PROBE PASS r={res['r']} mb={a.mb} == " + json.dumps(dict(stepped=stepped, skipped=trn.skipped, final_scale=res["final_scale"])), flush=True)
        else:
            print(f"== T PROBE FAIL: stepped {stepped}/{a.updates}, delta {delta} ==", flush=True)
        return 0
    except Exception as e:
        import traceback
        res.update(error=repr(e)[:2000], trace=traceback.format_exc()[-4000:], total_h=round(elapsed_h(t_start), 3), rec=REC)
        (work / "probe_lite.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"== T PROBE FAIL: {res['stage']}: {repr(e)[:300]} ==", flush=True)
        return 0


# ------------------------------------------------------------------------------------------------ K0c diagnosis
def _layer_of(key):
    m = re.search(r"layers\.(\d+)\.", key)
    return int(m.group(1)) if m else -1


def grad_report(lora):
    """Which layers' LoRA grads (and the head grad) are non-finite, plus the overall finite grad norm."""
    bad, nb, sq = {}, 0, 0.0
    for k in lora.keys:
        for p in (lora.A[k], lora.B[k]):
            if p.grad is None:
                continue
            fin = torch.isfinite(p.grad)
            if not bool(fin.all()):
                nb += 1
                bad[_layer_of(k)] = bad.get(_layer_of(k), 0) + 1
            sq += float(p.grad[fin].float().pow(2).sum())
    hg = lora.head.grad
    head_ok = hg is not None and bool(torch.isfinite(hg).all())
    lays = sorted(bad)
    return dict(bad_tensors=nb, bad_layers=lays[:80], n_bad_layers=len(lays), top_bad_layer=lays[-1] if lays else None,
                head_finite=head_ok, finite_grad_norm=round(sq ** 0.5, 6))


def run_diag(a):
    """K0c: why every update overflows. Unscaled fp32 loss, one backward per case, json after each case."""
    t_start = T0
    input_root, temp, work = Path(a.input_root), Path(a.temp), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    res = dict(stage="start", diag=True, cases={})
    out_path = work / "probe_diag.json"

    def save():
        res["total_h"] = round(elapsed_h(t_start), 3)
        out_path.write_text(json.dumps(res, indent=1, default=str))

    def late():
        return elapsed_h(t_start) > a.stop_h

    try:
        tr = read_train(find_comp(input_root))
        model, tok, loc, staged = gpu_load(input_root, temp, Path(a.local))
        res["load_h"] = round(elapsed_h(t_start), 3)
        from safetensors.torch import load_file
        cfg = json.loads((loc["adapter"] / "adapter_config.json").read_text())
        st0 = load_file(str(loc["adapter"] / "adapter_model.safetensors"))
        lora = TrainLoRA(model, st0, cfg)
        eng = Engine(model, tok, lora)
        rows = np.random.default_rng(2).choice(len(tr), 16, replace=False)       # = probe6 update 0
        ids_all = eng.tokenize(tr.text.iloc[rows].tolist())
        lab_all = tr.y.values[rows].tolist()
        layers = model.model.language_model.layers
        cur = dict(rec=False, lens=None, fix=False, fwd={})

        def fh(i):
            def h(m, args, out):
                o = out[0] if isinstance(out, tuple) else out
                lens = cur["lens"]
                if cur["rec"] and lens is not None:
                    with torch.no_grad():
                        real = torch.arange(o.shape[1], device=o.device)[None, :] < torch.tensor(lens, device=o.device)[:, None]
                        fin = torch.isfinite(o)
                        cur["fwd"][i] = (int((~fin[real]).sum()), int((~fin[~real]).sum()),
                                         float(o[real].float().abs().max()) if bool(fin[real].all()) else float("inf"))
                if cur["fix"] and lens is not None and len(lens) > 1:
                    real = torch.arange(o.shape[1], device=o.device)[None, :] < torch.tensor(lens, device=o.device)[:, None]
                    o = o.masked_fill(~real[..., None], 0)
                    return (o, *out[1:]) if isinstance(out, tuple) else o
                return None
            return h

        for i, lay in enumerate(layers):
            lay.register_forward_hook(fh(i))

        def case(name, idx, gc=True, fix=False, anomaly=False, trunc=None):
            if late():
                res["cases"][name] = "skipped: stop_h"
                save()
                return None
            if gc:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                model.gradient_checkpointing_disable()
            eng.set_train(True)
            for p in lora.lora_params() + [lora.head]:
                p.grad = None
            ids = [ids_all[j][:trunc] if trunc else ids_all[j] for j in idx]
            cur.update(rec=True, lens=[len(x) for x in ids], fix=fix, fwd={})
            torch.cuda.synchronize()
            t = time.time()
            rec = dict(rows=[int(j) for j in idx], lens=cur["lens"], gc=gc, fix=fix, anomaly=anomaly)
            try:
                with torch.autograd.set_detect_anomaly(anomaly, check_nan=True):
                    lg = eng.logits(ids)
                    y = torch.tensor([lab_all[j] for j in idx], device=lora.head.device)
                    loss = F.cross_entropy(lg, y)
                    cur["rec"] = False
                    rec["loss"] = float(loss.detach())
                    rec["logits_finite"] = bool(torch.isfinite(lg).all())
                    loss.backward()
            except Exception as e:
                rec["error"] = repr(e)[:3000]
            cur["rec"] = False
            torch.cuda.synchronize()
            rec["s"] = round(time.time() - t, 2)
            fw = cur["fwd"]
            rec["fwd_nonfinite_real_layers"] = [i for i, v in sorted(fw.items()) if v[0]][:20]
            rec["fwd_nonfinite_pad_layers"] = [i for i, v in sorted(fw.items()) if v[1]][:20]
            rec["fwd_max_abs_real"] = {i: round(v[2], 1) for i, v in sorted(fw.items()) if i % 8 == 7 or i < 2 or v[2] > 3e4}
            rec.update(grad_report(lora))
            rec["peak_gib"] = peak_gib()
            res["cases"][name] = rec
            log(f"diag {name}: " + json.dumps({k: rec.get(k) for k in ("lens", "loss", "s", "bad_tensors", "top_bad_layer", "head_finite",
                                                                         "fwd_nonfinite_real_layers", "fwd_nonfinite_pad_layers", "error")}))
            save()
            return rec

        reset_peak()
        res["stage"] = "cases"
        d1 = case("D1_mb4_pad_gc", [0, 1, 2, 3])
        # D6: the exact Trainer path (GradScaler 512, mb 4) -> found_inf per device, grads after unscale
        if not late():
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            eng.set_train(True)
            trn = Trainer(eng, 2.5e-5, 1e-4, total_updates=8, init_scale=512.0)
            trn.opt.zero_grad(set_to_none=True)
            ids = ids_all[:4]
            cur.update(rec=False, lens=[len(x) for x in ids], fix=False, fwd={})
            rec6 = dict(rows=[0, 1, 2, 3], lens=cur["lens"])
            try:
                lg = eng.logits(ids)
                y = torch.tensor(lab_all[:4], device=lora.head.device)
                loss = F.cross_entropy(lg, y, reduction="sum") / 4
                trn.scaler.scale(loss).backward()
                rec6["scaled"] = grad_report(lora)
                trn.scaler.unscale_(trn.opt)
                fi = getattr(trn.scaler, "_per_optimizer_states", {}).get(id(trn.opt), {}).get("found_inf_per_device", {})
                rec6["found_inf_per_device"] = {str(k): float(v) for k, v in fi.items()}
                rec6["unscaled"] = grad_report(lora)
                rec6["param_devices"] = sorted({str(p.device) for p in lora.lora_params()} | {str(lora.head.device)})
            except Exception as e:
                rec6["error"] = repr(e)[:3000]
            res["cases"]["D6_trainer_scaler_mb4"] = rec6
            log("diag D6: " + json.dumps(rec6)[:1500])
            save()
        singles = []
        for j in range(4):
            singles.append(case(f"D2_mb1_row{j}_gc", [j]))
        bad1 = [j for j, r in enumerate(singles) if r and (r["bad_tensors"] or not r["head_finite"] or "error" in r)]
        res["mb1_bad_rows"] = bad1
        res["mb1_s_per_row"] = round(sum(r["s"] for r in singles[1:] if r) / 3, 2) if all(singles) else None
        save()
        if d1 and (d1["bad_tensors"] or not d1["head_finite"]):
            case("D4_mb4_pad_gc_fixzero", [0, 1, 2, 3], fix=True)
        pick = min(bad1, key=lambda j: len(ids_all[j])) if bad1 else int(np.argmin([len(x) for x in ids_all[:4]]))
        case("D3_mb1_nogc", [pick], gc=False, trunc=160)
        case("D5_mb1_nogc_anomaly", [pick], gc=False, anomaly=True, trunc=160)
        res["stage"] = "done"
        save()
        print(f"== T DIAG DONE == " + json.dumps(dict(mb1_bad_rows=bad1, d1_bad=d1 and d1["bad_tensors"])), flush=True)
        return 0
    except Exception as e:
        import traceback
        res.update(error=repr(e)[:2000], trace=traceback.format_exc()[-4000:], rec=REC)
        save()
        print(f"== T DIAG FAIL: {res['stage']}: {repr(e)[:300]} ==", flush=True)
        return 0


def run_probe(a):
    t_start = T0
    input_root, temp, work = Path(a.input_root), Path(a.temp), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    res = dict(stage="start")
    stop_h = a.stop_h
    try:
        comp, data = find_comp(input_root), find_data(input_root)
        tr = read_train(comp)
        folds = pd.read_csv(data / "folds_cand.csv")
        assert (folds.id.astype(str).values == tr.id.astype(str).values).all(), "folds_cand row order differs from train.csv"
        model, tok, loc, staged = gpu_load(input_root, temp, Path(a.local))
        res.update(stage="loaded", load_h=round(elapsed_h(t_start), 3))
        # ① d27b's own hooks (the inference path of D) -> fold identification + fold-0 baseline
        before = hook_snapshot(model)
        head, n_hooks = d27b.attach_adapter(model, loc["adapter"])
        reader = d27b.Reader(model, head, tok)
        samp = stratified_sample(tr, 4, "prompt_id", seed=0)
        lg_s, sc_s, st_s = d27b.score(reader, tr.text.iloc[samp].tolist(), time.time() + 3600, batch=4, what="sample600")
        assert sc_s.all(), "sample not fully scored"
        nll = nll_rows(lg_s, tr.y.values[samp])
        ident = identify_fold(folds, samp, nll)
        res["fold_ident"] = {k: v for k, v in ident.items() if k != "table"}
        res["fold_ident_table"] = ident["table"]
        log("fold identification:", json.dumps(res["fold_ident"])[:600])
        f0 = tr.index[tr.prompt_id.isin(ident["prompts"])].to_numpy()
        rest = np.setdiff1d(f0, samp)
        lg_r, sc_r, st_r = d27b.score(reader, tr.text.iloc[rest].tolist(), time.time() + 3600, batch=4, what="fold0rest")
        lg_all = {int(i): lg_s[k] for k, i in enumerate(samp)}
        lg_all.update({int(i): lg_r[k] for k, i in enumerate(rest)})
        L0 = np.stack([lg_all[int(i)] for i in f0])
        y0 = tr.y.values[f0]
        res["fold0_rows"], res["fold0_prompts"] = int(len(f0)), len(ident["prompts"])
        res["fold0_ba"] = round(balanced_accuracy(y0, L0.argmax(1)), 4)
        res["fold0_acc"] = round(float((L0.argmax(1) == y0).mean()), 4)
        res["sample_ba_in"] = round(balanced_accuracy(tr.y.values[np.setdiff1d(samp, f0)], np.stack([lg_all[int(i)] for i in np.setdiff1d(samp, f0)]).argmax(1)), 4)
        res["infer_s_per_row"] = round((st_s["score_s"] + st_r["score_s"]) / (len(samp) + len(rest)), 4)
        np.savez(work / "k0_fold0_closest.npz", ids=tr.id.astype(str).values[f0].astype("U"), y=y0, logits=L0.astype(np.float32),
                 labels=np.asarray(LABELS, dtype="U"), sample_ids=tr.id.astype(str).values[samp].astype("U"),
                 sample_logits=lg_s.astype(np.float32))
        (work / "fold0_prompts.json").write_text(json.dumps(ident["prompts"]))
        log(f"closest-fold0 (NF4, ours) fold0 BA {res['fold0_ba']} acc {res['fold0_acc']} on {len(f0)} rows; in-fold sample BA {res['sample_ba_in']}")
        res["stage"] = "baseline"
        # ③ reference logits for 8 rows (two batches of 4) through d27b hooks
        eq_rows = tr.index[~tr.index.isin(f0)][:8].to_numpy()
        eq_ids = reader.tokenize(tr.text.iloc[eq_rows].tolist())
        ref = np.concatenate([reader.forward(eq_ids[0:4]), reader.forward(eq_ids[4:8])])
        n_removed = remove_new_hooks(model, before)
        assert n_removed == n_hooks, (n_removed, n_hooks)
        del reader, head
        torch.cuda.empty_cache()
        # ② trainable wrapper
        from safetensors.torch import load_file
        cfg = json.loads((loc["adapter"] / "adapter_config.json").read_text())
        st0 = load_file(str(loc["adapter"] / "adapter_model.safetensors"))
        lora = TrainLoRA(model, st0, cfg)
        eng = Engine(model, tok, lora)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        res["gc_layers"] = sum(bool(getattr(m, "gradient_checkpointing", False)) for m in model.modules())
        res["lora_layers"], res["trainable_params"] = len(lora.keys), int(lora.n_params())
        eng.set_train(False)
        with torch.no_grad():
            got = np.concatenate([eng.logits(eq_ids[0:4]).cpu().numpy(), eng.logits(eq_ids[4:8]).cpu().numpy()])
        res["step0_maxdiff"] = round(float(np.abs(got - ref).max()), 5)
        log(f"step-0 equality: max |wrapper - d27b| = {res['step0_maxdiff']}")
        if not res["step0_maxdiff"] < 0.05:
            raise RuntimeError(f"step-0 equality failed: {res['step0_maxdiff']}")
        res["stage"] = "equal"
        # ④ micro batch 4 -> 2 -> 1, 16 rows x 3 updates each (first excluded)
        pool = tr.index[~tr.index.isin(f0)].to_numpy()
        rng = np.random.default_rng(1)
        res["mb_tries"] = []
        chosen = None
        for mb in (4, 2, 1):
            if elapsed_h(t_start) > stop_h - 0.08:
                res["mb_tries"].append(dict(mb=mb, skipped="time"))
                break
            rows = rng.choice(pool, 48, replace=False)
            ids_list = eng.tokenize(tr.text.iloc[rows].tolist())
            labels = tr.y.values[rows].tolist()
            trn = Trainer(eng, 1e-7, 1e-7, total_updates=3)
            reset_peak()
            times, losses = [], []
            try:
                for u in range(3):
                    torch.cuda.synchronize()
                    t = time.time()
                    loss, _ = trn.update(ids_list, labels, list(range(16 * u, 16 * u + 16)), mb)
                    torch.cuda.synchronize()
                    times.append(time.time() - t)
                    losses.append(loss)
            except torch.cuda.OutOfMemoryError as e:
                trn.opt.zero_grad(set_to_none=True)
                del trn
                torch.cuda.empty_cache()
                res["mb_tries"].append(dict(mb=mb, oom=True, peak_gib=peak_gib(), msg=str(e)[:200]))
                log(f"mb {mb}: OOM")
                continue
            r = sum(times[1:]) / 32
            mean_tok = float(np.mean([len(x) for x in ids_list[16:]]))
            res["mb_tries"].append(dict(mb=mb, oom=False, update_s=[round(x, 2) for x in times], s_per_row=round(r, 3),
                                        peak_gib=peak_gib(), losses=[round(x, 4) for x in losses], finite=bool(np.isfinite(losses).all()),
                                        scale=trn.scaler.get_scale(), skipped=trn.skipped, mean_tokens=round(mean_tok, 1)))
            log(f"mb {mb}: {r:.3f} s/row, peak {peak_gib()} GiB, losses {losses}, skipped {trn.skipped}")
            if chosen is None:
                chosen = (mb, r, trn)
                break
        if chosen is None:
            raise RuntimeError("no micro batch fits (OOM at 1) or out of time")
        mb, r, trn = chosen
        res.update(mb=mb, r=round(r, 3), stage="timed")
        if not all(t.get("finite", True) for t in res["mb_tries"] if not t.get("oom")):
            raise RuntimeError("non-finite training loss")
        # ⑤ save -> perturb -> load -> same logits
        ck = temp / "t_probe_ckpt.pt"
        torch.save(dict(lora=lora.state(), trainer=trn.state()), ck)
        res["ckpt_mb"] = round(ck.stat().st_size / 2**20, 1)
        eng.set_train(False)
        with torch.no_grad():
            l1 = eng.logits(eq_ids[0:4]).cpu().numpy()
            for p in lora.lora_params()[:20]:
                p.add_(0.01)
            lora.head.add_(0.01)
        st = torch.load(ck, map_location="cpu", weights_only=False)
        lora.load(st["lora"])
        trn.load(st["trainer"])
        with torch.no_grad():
            l2 = eng.logits(eq_ids[0:4]).cpu().numpy()
        res["roundtrip_maxdiff"] = float(np.abs(l1 - l2).max())
        ck.unlink(missing_ok=True)
        log(f"save/load roundtrip max diff {res['roundtrip_maxdiff']}, checkpoint {res['ckpt_mb']} MB")
        if res["roundtrip_maxdiff"] > 1e-4:
            raise RuntimeError("roundtrip mismatch")
        res["stage"] = "pass"
        res["total_h"] = round(elapsed_h(t_start), 3)
        res["rec"] = REC
        (work / "probe.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"== T PROBE PASS r={res['r']} mb={res['mb']} == " + json.dumps({k: res[k] for k in ("fold0_ba", "step0_maxdiff", "total_h")}), flush=True)
        return 0
    except Exception as e:
        import traceback
        res["error"] = repr(e)[:2000]
        res["trace"] = traceback.format_exc()[-4000:]
        res["total_h"] = round(elapsed_h(t_start), 3)
        res["rec"] = REC
        (work / "probe.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"== T PROBE FAIL: {res['stage']}: {repr(e)[:300]} ==", flush=True)
        return 0


# ------------------------------------------------------------------------------------------------ K2 sessions
def run_train(a):
    """Stages from a JSON config. Resumes from the newest attached state.pt; self-stops at stop_h with a checkpoint."""
    t_start = T0
    cfgj = json.loads(Path(a.config).read_text())
    input_root, temp, work = Path(a.input_root), Path(a.temp), Path(a.work)
    (work / "ckpt").mkdir(parents=True, exist_ok=True)
    comp, data = find_comp(input_root), find_data(input_root)
    tr = read_train(comp)
    pool = pd.read_parquet(data / "rows_v20t.parquet").sort_values("order").reset_index(drop=True)
    f0_prompts = set(cfgj["fold0_prompts"])
    f0 = tr.index[tr.prompt_id.isin(f0_prompts)].to_numpy()
    off14 = tr.index[~tr.prompt_id.isin(f0_prompts)].to_numpy()
    assert len(f0) == cfgj["fold0_rows"], (len(f0), cfgj["fold0_rows"])
    chk = np.asarray(stratified_sample(tr.loc[f0], 10, "model", seed=0))   # 180 fixed fold-0 rows for the curve
    model, tok, loc, staged = gpu_load(input_root, temp, Path(a.local))
    install_train_kernel(model)
    from safetensors.torch import load_file, save_file
    cfg = json.loads((loc["adapter"] / "adapter_config.json").read_text())
    lora = TrainLoRA(model, load_file(str(loc["adapter"] / "adapter_model.safetensors")), cfg)
    eng = Engine(model, tok, lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    resume = sorted(input_root.glob("**/ckpt/state.pt"), key=lambda p: p.stat().st_mtime) if cfgj.get("resume", True) else []
    prog = dict(stage_i=0, done_stages=[], curve=[], sessions=[])
    trn_state = None
    if resume:
        st = torch.load(resume[-1], map_location="cpu", weights_only=False)
        lora.load(st["lora"])
        prog, trn_state = st["prog"], st["trainer"]
        log(f"resumed from {resume[-1]}: stage {prog['stage_i']} update {trn_state['step_i'] if trn_state else 0}")
    elif cfgj.get("start_adapter") == "ckpt_pool":
        hits = sorted(input_root.glob("**/ckpt_pool/adapter_model.safetensors"))
        assert hits, "ckpt_pool not attached"
        lora.load(load_file(str(hits[-1])))
        log(f"started from {hits[-1]}")
    prog["sessions"].append(dict(start=time.strftime("%Y-%m-%d %H:%M:%S"), slug=cfgj.get("slug")))
    mb = int(cfgj["mb"])
    stop_h = float(cfgj.get("stop_h", 8.3))
    ids_cache = {}

    def rows_of(stage):
        if stage["data"] == "pool":
            return eng.tokenize(pool.text.tolist()), pool.model.map(LAB_IDX).astype(int).tolist()
        idx = off14 if stage["data"] == "off14" else tr.index.to_numpy()
        return eng.tokenize(tr.text.iloc[idx].tolist()), tr.y.values[idx].astype(int).tolist()

    def save_state(trn, tag):
        t = time.time()
        torch.save(dict(lora=lora.state(), trainer=trn.state() if trn is not None else None, prog=prog), work / "ckpt/state.pt.tmp")
        os.replace(work / "ckpt/state.pt.tmp", work / "ckpt/state.pt")
        log(f"checkpoint {tag} saved in {time.time() - t:.0f} s ({(work / 'ckpt/state.pt').stat().st_size / 2**30:.2f} GiB)")

    def export(tensors, folder, extra=None):
        folder.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(folder / "adapter_model.safetensors"))
        c = dict(cfg)
        c.update(extra or {})
        (folder / "adapter_config.json").write_text(json.dumps(c, indent=1))
        return d27b.sha256(folder / "adapter_model.safetensors")

    finished = True
    while prog["stage_i"] < len(cfgj["stages"]):
        stage = cfgj["stages"][prog["stage_i"]]
        if stage["name"] not in ids_cache:
            ids_cache[stage["name"]] = rows_of(stage)
        ids_list, labels = ids_cache[stage["name"]]
        ups = plan_updates(len(ids_list), stage["eff_batch"], stage["epochs"], seed=stage.get("seed", 0))
        trn = Trainer(eng, stage["lr"], stage["head_lr"], total_updates=len(ups), ema=stage.get("ema"),
                      init_scale=float(cfgj.get("init_scale", 2.0 ** 12)))
        if trn_state is not None:
            trn.load(trn_state)
            trn_state = None
        cps = check_points(len(ups)) if stage.get("curve") else []
        log(f"stage {stage['name']}: {len(ids_list)} rows, {len(ups)} updates (from {trn.step_i}), mb {mb}")
        t_upd = None
        while trn.step_i < len(ups):
            need = (t_upd or 0) * 1.5 + 0.05
            if elapsed_h(t_start) + need / 1 > stop_h:
                save_state(trn, f"{stage['name']}@{trn.step_i}")
                print(f"== T CKPT SAVED {stage['name']} {trn.step_i}/{len(ups)} ==", flush=True)
                finished = False
                break
            t = time.time()
            k = trn.step_i
            loss, ntok = trn.update(ids_list, labels, ups[k], mb)
            t_upd = (time.time() - t) / 3600
            if k % 10 == 0 or k == len(ups) - 1:
                log(f"{stage['name']} update {k + 1}/{len(ups)} loss {loss:.4f} rows {len(ups[k])} {t_upd * 3600:.1f} s "
                    f"({t_upd * 3600 / len(ups[k]):.2f} s/row) scale {trn.scaler.get_scale():.0f} skipped {trn.skipped}")
            if trn.step_i >= 8 and trn.skipped > 0.5 * trn.step_i:
                raise RuntimeError(f"fp16 overflow: {trn.skipped} of {trn.step_i} updates skipped")
            if k in cps:
                cl, _ = eng.score([ids_cache.setdefault("_chk", eng.tokenize(tr.text.iloc[chk].tolist()))[j] for j in range(len(chk))],
                                  what=f"curve {stage['name']} {k + 1}")
                ba = balanced_accuracy(tr.y.values[chk], cl.argmax(1))
                prog["curve"].append(dict(stage=stage["name"], update=k + 1, of=len(ups), ba180=round(ba, 4)))
                log(f"CURVE {stage['name']} {k + 1}/{len(ups)} fold0-180 BA {ba:.4f}")
        if not finished:
            break
        print(f"== T STAGE DONE {stage['name']} ==", flush=True)
        if stage.get("ema"):
            lora.load(trn.ema_state())                 # the stage's EMA weights are its result (author's recipe)
        if stage.get("save_as"):
            sha = export(lora.state(), work / stage["save_as"], dict(v20t_stage=stage["name"]))
            log(f"exported {stage['save_as']} sha256 {sha}")
        prog["done_stages"].append(stage["name"])
        prog["stage_i"] += 1
        del trn
        save_state(None, f"after {stage['name']}")
    res = dict(prog=prog, finished=finished, total_h=round(elapsed_h(t_start), 3), rec=REC)
    if finished and cfgj.get("eval_fold0"):
        lg, done = eng.score(eng.tokenize(tr.text.iloc[f0].tolist()), what="fold0 eval")
        ba = balanced_accuracy(tr.y.values[f0], lg.argmax(1))
        np.savez(work / "k2_fold0_v20t.npz", ids=tr.id.astype(str).values[f0].astype("U"), y=tr.y.values[f0], logits=lg,
                 labels=np.asarray(LABELS, dtype="U"))
        res["fold0_ba"] = round(ba, 4)
        print(f"== T EVAL fold0 BA={ba:.4f} ==", flush=True)
    if finished and cfgj.get("final_export"):
        sha = export(lora.state(), work / "final_adapter", dict(v20t="final"))
        res["final_sha256"] = sha
        print(f"== T FINAL SAVED sha256={sha} ==", flush=True)
    if finished:
        (work / "ckpt/state.pt").unlink(missing_ok=True)       # nothing left to resume
    (work / "train.json").write_text(json.dumps(res, indent=1, default=str))
    print("== T SESSION END ==", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "train"])
    ap.add_argument("--config")
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--temp", default="/kaggle/temp")
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--local", default="/kaggle/tmp/d27b_nf4")
    ap.add_argument("--stop-h", type=float, default=0.55)
    ap.add_argument("--lite", action="store_true")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--updates", type=int, default=8)
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--init-scale", type=float, default=2.0 ** 9)
    a = ap.parse_args(argv)
    try:
        if a.mode == "probe":
            return run_diag(a) if a.diag else run_probe_lite(a) if a.lite else run_probe(a)
        return run_train(a)
    finally:
        shutil.rmtree(a.local, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
