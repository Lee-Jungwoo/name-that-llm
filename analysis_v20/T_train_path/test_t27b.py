"""CPU tests for t27b.py with a tiny fake reader (no Kaggle, no GPU). Run with a python that has torch (CPU):
    <python> analysis_v20/T_train_path/test_t27b.py
"""
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v19/H2_D"))
sys.path.insert(0, str(HERE))
import d27b  # noqa: E402
import t27b  # noqa: E402

t27b.torch, t27b.F = torch, F
t27b.DEV0, t27b.AMP_DEV = "cpu", "cpu"
d27b.torch, d27b.F = torch, F
N_OK = 0


def ok(cond, what):
    global N_OK
    assert cond, what
    N_OK += 1
    print("PASS", what, flush=True)


# ------------------------------------------------------------------ fake 27B-shaped reader
H, V, NL = 16, 50, 3


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(H, H, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(H, H, bias=False)

    def forward(self, x):
        return x + torch.tanh(self.mlp.down_proj(torch.relu(self.self_attn.q_proj(x))))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, H)
        self.layers = nn.ModuleList(Layer() for _ in range(NL))

    def forward(self, input_ids, attention_mask, use_cache=False):
        x = self.embed_tokens(input_ids)
        for l in self.layers:
            x = l(x)
        return types.SimpleNamespace(last_hidden_state=x)


class Fake(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = LM()
        self.score = nn.Linear(H, 18, bias=False)
        self.requires_grad_(False)          # as d27b.load_backbone leaves the base

    def gradient_checkpointing_enable(self, **kw):
        pass


class Tok:
    eos_token_id, pad_token_id = 1, 0

    def __call__(self, texts, add_special_tokens=True, truncation=True, max_length=512):
        return {"input_ids": [[2 + (hash(w) % (V - 2)) for w in t.split()][:max_length] for t in texts]}

    def pad(self, d, padding=True, return_tensors="pt"):
        ids = d["input_ids"]
        n = max(len(x) for x in ids)
        return types.SimpleNamespace(input_ids=torch.tensor([x + [0] * (n - len(x)) for x in ids]),
                                     attention_mask=torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids]))


def fake_adapter(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    st = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and name.startswith("model.language_model"):
            k = "base_model.model." + name.replace("model.", "model.model.", 0)
            k = "base_model.model.model." + name[len("model."):]
            st[k + ".lora_A.weight"] = torch.randn(4, H, generator=g) * 0.1
            st[k + ".lora_B.weight"] = torch.randn(H, 4, generator=g) * 0.1
    st["base_model.model.score.weight"] = torch.randn(18, H, generator=g) * 0.3
    return st, dict(r=4, lora_alpha=8, task_type="SEQ_CLS", labels=t27b.LABELS)


def ref_logits(model, st, cfg, tok, texts):
    """d27b.attach_adapter path on the fake model."""
    with tempfile.TemporaryDirectory() as d:
        from safetensors.torch import save_file
        save_file(st, d + "/adapter_model.safetensors")
        Path(d, "adapter_config.json").write_text(json.dumps(cfg))
        before = t27b.hook_snapshot(model)
        head, n = d27b.attach_adapter(model, Path(d))
        r = d27b.Reader(model, head, tok)
        ids = r.tokenize(texts)

        def fwd(batch_ids):            # d27b.Reader.forward with "cuda:0" -> "cpu"
            with torch.inference_mode():
                b = tok.pad({"input_ids": batch_ids})
                hid = model.model.language_model(input_ids=b.input_ids, attention_mask=b.attention_mask).last_hidden_state
                last = hid[torch.arange(len(hid)), b.attention_mask.sum(1) - 1]
                return F.linear(last.float(), head).numpy()
        out = torch.tensor(np.concatenate([fwd(ids[i:i + 4]) for i in range(0, len(ids), 4)]))
        removed = t27b.remove_new_hooks(model, before)
    return out, n, removed


# ------------------------------------------------------------------ pure parts
def test_pure():
    ok(abs(t27b.balanced_accuracy([0, 0, 1, 1], [0, 1, 1, 1]) - 0.75) < 1e-9, "balanced_accuracy")
    ups = t27b.plan_updates(100, 32, 2, seed=3)
    ok(len(ups) == 8 and sorted(sum(ups[:4], [])) == list(range(100)) and sorted(sum(ups[4:], [])) == list(range(100)),
       "plan_updates: every row once per epoch, short last update")
    ok(ups == t27b.plan_updates(100, 32, 2, seed=3), "plan_updates deterministic")
    mbs = t27b.micro_batches([0, 1, 2, 3, 4], [5, 9, 1, 7, 3], 2)
    ok(mbs == [[1, 3], [0, 4], [2]], "micro_batches longest first")
    f = [t27b.lr_factor(s, 100) for s in range(100)]
    ok(abs(f[4] - 1.0) < 1e-9 and f[0] == 0.2 and f[-1] < 0.01 and all(a >= b for a, b in zip(f[5:], f[6:])), "lr warmup 5% + cosine")
    ok(t27b.check_points(250) == [61, 124, 187, 249] and t27b.check_points(3) == [0, 1, 2], "check_points 25/50/75/100%")
    # fold identification on the real candidate file
    folds = pd.read_csv(ROOT / "out/v20/T/data/folds_cand.csv")
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", usecols=["id", "prompt_id", "model"])
    samp = t27b.stratified_sample(tr, 4, "prompt_id", seed=0)
    ok(len(samp) == 600 and tr.prompt_id.iloc[samp].value_counts().eq(4).all(), "stratified_sample 4 per prompt (600)")
    rng = np.random.default_rng(0)
    for cand in ("gkf_shuf0", "perm_rng0_first", "mod5_sorted"):
        held = folds[cand].values[samp] == 0
        nll = np.where(held, rng.gamma(2, 0.65, len(samp)), rng.gamma(2, 0.2, len(samp)))
        r = t27b.identify_fold(folds, samp, nll)
        ok(r["method"] == "candidate" and r["cand"] == cand and r["fold"] == 0 and len(r["prompts"]) == 30,
           f"identify_fold finds {cand}")
    # held-out = a fold of none of the candidates (random 30 prompts) -> fallback
    pr = tr.prompt_id.unique()
    held_p = set(rng.choice(pr, 30, replace=False))
    held = tr.prompt_id.iloc[samp].isin(held_p).values
    nll = np.where(held, rng.gamma(2, 0.65, len(samp)), rng.gamma(2, 0.2, len(samp)))
    r = t27b.identify_fold(folds, samp, nll)
    hit = len(set(r["prompts"]) & held_p)
    ok(r["method"] == "fallback_top30" and hit >= 24, f"identify_fold fallback (top-30 hits {hit}/30)")


# ------------------------------------------------------------------ torch parts
def test_wrapper():
    torch.manual_seed(0)
    model, tok = Fake(), Tok()
    st, cfg = fake_adapter(model)
    texts = [" ".join(f"w{i}x{j}" for j in range(3 + i % 7)) for i in range(8)]
    ref, n, removed = ref_logits(model, st, cfg, tok, texts)
    ok(n == 2 * NL and removed == n, "d27b hooks attached and removed")
    lora = t27b.TrainLoRA(model, st, cfg)
    eng = t27b.Engine(model, tok, lora)
    eng.set_train(False)
    ids = eng.tokenize(texts)
    with torch.no_grad():
        got = torch.cat([eng.logits(ids[i:i + 4]) for i in range(0, 8, 4)])
    ok(float((got - ref).abs().max()) < 1e-5, f"step-0 equality wrapper vs d27b ({float((got - ref).abs().max()):.2e})")
    ok(lora.n_params() == 2 * NL * (4 * H + H * 4) + 18 * H, "trainable parameter count")
    # training lowers the loss on a learnable toy task
    labels = [i % 18 for i in range(len(texts))]
    trn = t27b.Trainer(eng, 5e-2, 5e-2, total_updates=40)
    first = None
    for _ in range(40):
        loss, _ = trn.update(ids, labels, list(range(8)), 3)
        first = first if first is not None else loss
    ok(loss < first * 0.5, f"training lowers loss ({first:.3f} -> {loss:.3f})")
    base_frozen = all(not p.requires_grad or p.grad is None for p in model.parameters())
    ok(base_frozen, "base weights get no gradient")
    # EMA
    trn2 = t27b.Trainer(eng, 1e-2, 1e-2, total_updates=5, ema=0.5)
    before = lora.state()
    trn2.update(ids, labels, list(range(8)), 4)
    after = lora.state()
    k = lora.keys[0]
    ok(torch.allclose(trn2.ema[k].cpu(), 0.5 * before[k] + 0.5 * after[k], atol=1e-6), "EMA 0.5 after one update")
    # save / perturb / load
    with tempfile.TemporaryDirectory() as d:
        torch.save(dict(lora=lora.state(), trainer=trn2.state()), d + "/s.pt")
        eng.set_train(False)
        with torch.no_grad():
            l1 = eng.logits(ids[:4])
            for p in lora.lora_params():
                p.add_(0.1)
        s = torch.load(d + "/s.pt", weights_only=False)
        lora.load(s["lora"])
        trn2.load(s["trainer"])
        with torch.no_grad():
            l2 = eng.logits(ids[:4])
    ok(float((l1 - l2).abs().max()) == 0.0 and trn2.step_i == 1, "save/load roundtrip exact")
    # dropout only in train mode
    eng.set_train(True)
    with torch.no_grad():
        a, b = eng.logits(ids[:4]), eng.logits(ids[:4])
    eng.set_train(False)
    with torch.no_grad():
        c, d_ = eng.logits(ids[:4]), eng.logits(ids[:4])
    ok(not torch.equal(a, b) and torch.equal(c, d_), "LoRA dropout on in train, off in eval")


def make_inputs(root):
    """Fake /kaggle/input: competition train.csv (2699 rows, 150 prompts), ntl-v20t-data."""
    rng = np.random.default_rng(0)
    comp = root / "competitions/name-that-llm"
    comp.mkdir(parents=True)
    pid = np.repeat(np.arange(150), 18)[:2699]
    y = rng.integers(0, 18, 2699)
    words = [[f"t{y[i]}a", f"t{y[i]}b"] + [f"n{rng.integers(0, 40)}" for _ in range(rng.integers(1, 6))] for i in range(2699)]
    tr = pd.DataFrame(dict(id=[f"r{i}" for i in range(2699)], prompt_id=[f"p{p}" for p in pid],
                           text=[" ".join(w) for w in words], model=[t27b.LABELS[k] for k in y]))
    tr.to_csv(comp / "train.csv", index=False)
    data = root / "ntl-v20t-data"
    data.mkdir()
    py = rng.integers(0, 18, 64)
    pd.DataFrame(dict(order=np.arange(64), id=[f"q{i}" for i in range(64)], text=[f"t{k}a t{k}b n{i % 9}" for i, k in enumerate(py)],
                      model=[t27b.LABELS[k] for k in py], part="new")).to_parquet(data / "rows_v20t.parquet")
    return tr


def test_train_session():
    torch.manual_seed(0)
    tmp = Path(tempfile.mkdtemp())
    try:
        inp = tmp / "input"
        tr = make_inputs(inp)
        f0p = sorted(tr.prompt_id.unique()[:3].tolist())
        model, tok = Fake(), Tok()
        st, cfg = fake_adapter(model)
        ad = tmp / "adapter"
        ad.mkdir()
        from safetensors.torch import save_file
        save_file(st, str(ad / "adapter_model.safetensors"))
        (ad / "adapter_config.json").write_text(json.dumps(cfg))
        t27b.gpu_load = lambda *a: (model, tok, dict(adapter=ad), [])
        conf = dict(slug="test", mb=4, stop_h=10.0, fold0_prompts=f0p, fold0_rows=int(tr.prompt_id.isin(f0p).sum()),
                    eval_fold0=True, final_export=False,
                    stages=[dict(name="pool", data="pool", eff_batch=8, epochs=1, lr=1e-2, head_lr=3e-2, curve=True, save_as="ckpt_pool"),
                            dict(name="off14", data="off14", eff_batch=16, epochs=1, lr=5e-3, head_lr=2e-2, ema=0.95)])
        cpath = tmp / "c.json"
        # session 1: stop right after start -> checkpoint before any update
        conf["stop_h"] = 0.0
        cpath.write_text(json.dumps(conf))
        w1 = tmp / "w1"
        t27b.T0 = __import__("time").time()
        t27b.run_train(types.SimpleNamespace(config=str(cpath), input_root=str(inp), temp=str(tmp / "t"), work=str(w1), local=str(tmp / "l")))
        s = torch.load(w1 / "ckpt/state.pt", weights_only=False)
        ok(s["prog"]["stage_i"] == 0 and s["trainer"]["step_i"] == 0, "session 1 stops at once with a resumable checkpoint")
        # session 2: run the pool stage partly by patching the clock budget via update count
        conf["stop_h"] = 10.0
        cpath.write_text(json.dumps(conf))
        (inp / "prev1").mkdir()
        shutil.copytree(w1 / "ckpt", inp / "prev1/ckpt")
        real_update = t27b.Trainer.update
        calls = {"n": 0}

        def limited(self, *a, **k):
            calls["n"] += 1
            if calls["n"] == 5:
                t27b.Trainer.update = real_update
                raise KeyboardInterrupt
            return real_update(self, *a, **k)
        # instead of interrupting, emulate a stop after 4 updates: stop_h tiny but t_upd known -> use a patched elapsed_h
        orig_elapsed = t27b.elapsed_h
        t27b.elapsed_h = lambda t0: 0.0 if calls["n"] < 4 else 99.0
        t27b.Trainer.update = lambda self, *a, **k: (calls.__setitem__("n", calls["n"] + 1), real_update(self, *a, **k))[1]
        w2 = tmp / "w2"
        t27b.run_train(types.SimpleNamespace(config=str(cpath), input_root=str(inp), temp=str(tmp / "t"), work=str(w2), local=str(tmp / "l")))
        t27b.Trainer.update, t27b.elapsed_h = real_update, orig_elapsed
        s2 = torch.load(w2 / "ckpt/state.pt", weights_only=False)
        ok(s2["prog"]["stage_i"] == 0 and s2["trainer"]["step_i"] == 4, "session 2 resumes and stops at update 4 of the pool stage")
        # session 3: finish both stages, curve, ckpt_pool export, EMA, fold0 eval
        shutil.rmtree(inp / "prev1")
        (inp / "prev2").mkdir()
        shutil.copytree(w2 / "ckpt", inp / "prev2/ckpt")
        w3 = tmp / "w3"
        t27b.run_train(types.SimpleNamespace(config=str(cpath), input_root=str(inp), temp=str(tmp / "t"), work=str(w3), local=str(tmp / "l")))
        res = json.loads((w3 / "train.json").read_text())
        ok(res["finished"] and res["prog"]["done_stages"] == ["pool", "off14"], "session 3 finishes both stages")
        ok([c["update"] for c in res["prog"]["curve"]] == [2, 4, 6, 8], "pool curve at 25/50/75/100% (8 updates)")
        ok((w3 / "ckpt_pool/adapter_model.safetensors").is_file() and "fold0_ba" in res and (w3 / "k2_fold0_v20t.npz").is_file(),
           "ckpt_pool exported, fold-0 eval npz written")
        ok(not (w3 / "ckpt/state.pt").exists(), "finished session leaves no resume checkpoint")
        z = np.load(w3 / "k2_fold0_v20t.npz")
        ok(len(z["ids"]) == conf["fold0_rows"] and set(z["ids"]) == set(tr.id[tr.prompt_id.isin(f0p)]), "fold-0 eval rows = fold-0 prompts")
        from safetensors.torch import load_file
        ex = load_file(str(w3 / "ckpt_pool/adapter_model.safetensors"))
        ok(set(ex) == set(st), "exported adapter keeps the PEFT key layout")
        # final run from ckpt_pool: all official rows, final export
        shutil.rmtree(inp / "prev2")
        (inp / "s3out").mkdir()
        shutil.copytree(w3 / "ckpt_pool", inp / "s3out/ckpt_pool")
        conf2 = dict(conf, start_adapter="ckpt_pool", eval_fold0=False, final_export=True,
                     stages=[dict(name="all", data="all", eff_batch=64, epochs=1, lr=5e-3, head_lr=2e-2, ema=0.95)])
        cpath.write_text(json.dumps(conf2))
        w4 = tmp / "w4"
        t27b.run_train(types.SimpleNamespace(config=str(cpath), input_root=str(inp), temp=str(tmp / "t"), work=str(w4), local=str(tmp / "l")))
        res4 = json.loads((w4 / "train.json").read_text())
        ok(res4["finished"] and (w4 / "final_adapter/adapter_model.safetensors").is_file() and len(res4["final_sha256"]) == 64,
           "final run from ckpt_pool exports the final adapter")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_train_kernel():
    """K0c: d27b's kernel L2-normalises fp16 q/k; the fp16 rsqrt backward goes NaN for small-norm keys. The training kernel
    normalises in float32: grads finite, forward equal to d27b within fp16 rounding, output dtype unchanged."""
    def go(kernel, sc):
        torch.manual_seed(0)
        q = (torch.randn(1, 70, 4, 128) * sc).half().requires_grad_(True)
        k = (torch.randn(1, 70, 4, 128) * sc).half().requires_grad_(True)
        v = torch.randn(1, 70, 4, 128).half().requires_grad_(True)
        g, beta = -torch.rand(1, 70, 4) * 0.5, torch.rand(1, 70, 4).half()
        out, _ = kernel(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        out.float()[:, -1].pow(2).mean().backward()
        return out.detach().float(), all(bool(torch.isfinite(x.grad).all()) for x in (q, k, v)), out.dtype
    o0, f0, _ = go(d27b.triangular_chunk_gated_delta_rule, 1e-3)
    o1, f1, dt = go(t27b.train_chunk_gated_delta_rule, 1e-3)
    ok(not f0 and f1, "small-norm keys: d27b kernel grads NaN, training kernel grads finite")
    a0, _, _ = go(d27b.triangular_chunk_gated_delta_rule, 1.0)
    a1, _, _ = go(t27b.train_chunk_gated_delta_rule, 1.0)
    ok(dt == torch.float16 and float((a0 - a1).abs().max()) < 1e-3 and float((o0 - o1).abs().max()) < 1e-3,
       "training kernel forward = d27b within fp16 rounding, fp16 output")


if __name__ == "__main__":
    test_pure()
    test_train_kernel()
    test_wrapper()
    test_train_session()
    print(f"== T27B CPU TESTS PASS ({N_OK}) ==")
