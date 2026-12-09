"""v19-H2 D (ours): score passages with the public Qwen3.8-27B reader "Run 6A closest, fold 0" on 2x T4.

The model code (NF4 base from four public shards, T4-safe gated delta rule, LoRA as float32 forward hooks, 18-way head
on the last real token, max 512 tokens, batch 4 longest-first with halving on OOM) is taken from the public notebook
tarunnn123/ntl-27b-reader-on-2x-t4-run-6a-closest (Apache 2.0, team Shilbii). Our changes: it runs as a subprocess with
a hard deadline (unscored rows are left to the caller), the shards are copied sequentially to local disk first when
there is room (our R30'), the inputs are checked (adapter sha256, shard sizes and headers) and everything is recorded.

Inputs (public datasets): tarunnn123/ntl-run6a-closest-fold0 (adapter + head, Apache 2.0),
nischaydnk/ntl-27b-nf4-shard1..4 (NF4 base, Apache 2.0), takasuh168/qwen38-27b-nf4-name-that-llm (config + tokenizer,
licence not stated), lightningv08/ntl-olmo2-native24-final-inference-assets (qwen38-offline-linux wheels).

Output npz: ids, labels (head order = alphabetical), logits [n, 18] float32, scored [n] bool, rec (json).
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
MAX_LEN = 512
LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
          "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3",
          "qwen3.8-max"]                       # the head's order (alphabetical), as adapter_config.json says
SHARD_BYTES = {1: 3967729345, 2: 3973498935, 3: 3992447327, 4: 3177373561}   # 12-09 dataset listing
ADAPTER_SHA256 = "6a1c5d675bebf6fd49b36bf548a6cde27cd190f1f42de3ac294948d8824ae229"  # dataset card
REC = dict(script="d27b", labels_head=LABELS)


def log(*a):
    print(f"[d27b {time.strftime('%H:%M:%S')} | {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def dataset(input_root, owner, slug):
    """The folder of an attached dataset, whichever way Kaggle mounted it."""
    for p in (input_root / "datasets" / owner / slug, input_root / slug):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"dataset {owner}/{slug} is not attached under {input_root}")


BUNDLE = ("blkbeansoymilk", "ntl-27b-run6a-bundle")   # our private byte copy of the six 27B inputs (SOURCES.md in it)


def locate(input_root):
    """Our one-dataset bundle when it is attached (Dv20pp: the notebook input limit), else the six public datasets."""
    try:
        root = dataset(input_root, *BUNDLE)
    except FileNotFoundError:
        root = None
    if root is not None:
        wheels = sorted(map(str, dataset(input_root, "lightningv08", "ntl-olmo2-native24-final-inference-assets").glob("**/qwen38-offline-linux/*.whl")))
        assert (root / "adapter_config.json").is_file(), f"no adapter_config.json in {root}"
        return dict(adapter=root, shards=[root / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)], reference=root / "base",
                    wheels=wheels, bundle=root)
    ad_root = dataset(input_root, "tarunnn123", "ntl-run6a-closest-fold0")
    adapter = next((p for p in (ad_root, ad_root / "adapter") if (p / "adapter_config.json").is_file()), None)
    assert adapter is not None, f"no adapter_config.json in {ad_root}"
    shards = [dataset(input_root, "nischaydnk", f"ntl-27b-nf4-shard{i}") / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    reference = dataset(input_root, "takasuh168", "qwen38-27b-nf4-name-that-llm") / "base"
    wheels = sorted(map(str, dataset(input_root, "lightningv08", "ntl-olmo2-native24-final-inference-assets").glob("**/qwen38-offline-linux/*.whl")))
    return dict(adapter=adapter, shards=shards, reference=reference, wheels=wheels)


def sha256(path, chunk=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def shard_header(path):
    with open(path, "rb") as f:
        return json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))


def check_inputs(loc, strict_sizes=True):
    """Everything the GPU run needs, without torch. Raises on a missing / wrong input; records soft mismatches."""
    rec = {}
    cfg = json.loads((loc["adapter"] / "adapter_config.json").read_text())
    assert cfg.get("labels") == LABELS, f"adapter labels {cfg.get('labels')}"
    assert cfg.get("task_type") == "SEQ_CLS", cfg.get("task_type")
    rec["adapter_cfg"] = {k: cfg.get(k) for k in ("r", "lora_alpha", "task_type", "base_model_name_or_path", "target_modules")}
    st = loc["adapter"] / "adapter_model.safetensors"
    rec["adapter_bytes"] = st.stat().st_size
    rec["adapter_sha256"] = sha256(st)
    rec["adapter_sha_ok"] = rec["adapter_sha256"] == ADAPTER_SHA256
    if not rec["adapter_sha_ok"]:
        log(f"ADAPTER SHA MISMATCH: {rec['adapter_sha256']} != card {ADAPTER_SHA256} (continuing; recorded)")
    sizes, keys = [], {}
    for i, p in enumerate(loc["shards"], 1):
        n = p.stat().st_size
        sizes.append(n)
        if n != SHARD_BYTES[i]:
            log(f"SHARD SIZE MISMATCH {p.name}: {n} != {SHARD_BYTES[i]}")
            assert not strict_sizes, p
        h = set(shard_header(p)) - {"__metadata__"}
        assert not h & keys.keys(), f"duplicate keys in {p.name}"
        keys.update(dict.fromkeys(h, p.name))
    assert "model.language_model.embed_tokens.weight" in keys and not any("visual." in k for k in keys), "unexpected shard keys"
    rec["shard_bytes"], rec["shard_keys"] = sizes, len(keys)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        assert (loc["reference"] / f).is_file(), f"missing {loc['reference'] / f}"
    assert len(loc["wheels"]) >= 6, f"expected the qwen38-offline-linux wheels, found {len(loc['wheels'])}"
    rec["wheels"] = [os.path.basename(w) for w in loc["wheels"]]
    return rec, keys


def stage_shards(shards, local_dir, reserve_gb=3.0, threads=4):
    """R30': sequential copy to local disk when there is room, else the author's parallel pre-read into the page cache."""
    t = time.time()
    total = sum(p.stat().st_size for p in shards)
    local_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(local_dir).free
    rec = dict(total_gb=round(total / 1e9, 3), free_gb=round(free / 1e9, 3))
    if free >= total + reserve_gb * 1e9:
        def cp(p):
            dst = local_dir / p.name
            if dst.exists() and dst.stat().st_size == p.stat().st_size:
                return 0
            return subprocess.run(["dd", f"if={p}", f"of={dst}", "bs=64M", "status=none"]).returncode
        with ThreadPoolExecutor(threads) as ex:
            rcs = list(ex.map(cp, shards))
        out = [local_dir / p.name for p in shards]
        if set(rcs) == {0} and all(o.stat().st_size == p.stat().st_size for o, p in zip(out, shards)):
            rec.update(path="copy", s=round(time.time() - t, 1))
            log(f"copied {total / 1e9:.1f} GB of NF4 shards to {local_dir} in {rec['s']} s (free was {rec['free_gb']} GB)")
            return out, rec
        log(f"copy failed (rc {rcs}); falling back to pre-read")
        for o in out:
            o.unlink(missing_ok=True)

    def read(job):
        path, off, n = job
        done = 0
        with open(path, "rb", buffering=0) as f:
            f.seek(off)
            while done < n:
                b = f.read(min(16 << 20, n - done))
                if not b:
                    break
                done += len(b)
        return done
    part = 256 << 20
    jobs = [(p, off, min(part, p.stat().st_size - off)) for p in shards for off in range(0, p.stat().st_size, part)]
    try:
        with ThreadPoolExecutor(8) as ex:
            got = sum(ex.map(read, jobs))
    except Exception as e:
        got = -1
        log(f"pre-read skipped: {e!r}")
    rec.update(path="preread", s=round(time.time() - t, 1), read_gb=round(got / 1e9, 3))
    log(f"pre-read {got / 1e9:.1f} GB in {rec['s']} s (free {rec['free_gb']} GB < {rec['total_gb']} + {reserve_gb})")
    return list(shards), rec


def build_base(folder, shards, reference):
    """A folder from_pretrained can read: links to the four NF4 shards, an index built from their headers, the config."""
    folder.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for path in shards:
        keys = set(shard_header(path)) - {"__metadata__"}
        assert not keys & weight_map.keys()
        weight_map.update(dict.fromkeys(keys, path.name))
        link = folder / path.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(path)
    assert "model.language_model.embed_tokens.weight" in weight_map and not any("visual." in k for k in weight_map)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (folder / "config.json").write_bytes((reference / "config.json").read_bytes())
    return folder


# ----------------------------------------------------------------- GPU part (author's code) -----------------------------------------------------------------
def gpu_setup(py38):
    sys.path.insert(0, str(py38))
    global torch, F
    import torch
    import torch.nn.functional as F
    import transformers
    import bitsandbytes
    assert transformers.__file__.startswith(str(py38)), "an older transformers was imported first"
    assert torch.cuda.device_count() == 2, f"needs 2x T4, found {torch.cuda.device_count()} GPUs"
    REC["versions"] = dict(torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__,
                           gpus=[torch.cuda.get_device_name(i) for i in range(2)])
    log("versions", REC["versions"])


def triangular_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                                      use_qk_l2norm_in_kernel=False, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    with torch.autocast(device_type=query.device.type, enabled=False):
        identity = torch.eye(chunk_size, dtype=torch.float32, device=attn.device)
        coefficient = identity - attn.float()
        identity = identity.expand_as(coefficient)
        attn = torch.linalg.solve_triangular(coefficient, identity, upper=False, unitriangular=True)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
                            if initial_state is None else initial_state.to(value))
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (last_recurrent_state * g[:, :, i, -1, None, None].exp()
                                + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def load_backbone(folder):
    from transformers import AutoConfig, AutoModelForSequenceClassification
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    parent = AutoModelForSequenceClassification._model_mapping[type(cfg)]

    class TextOnly(parent):                     # the checkpoint has no vision tower, so don't build one
        def __init__(self, config):
            super().__init__(config)
            del self.model.visual

    device_map = {"model.language_model.embed_tokens": 0, "model.language_model.rotary_emb": 0,
                  "model.language_model.norm": 1, "score": 1}
    device_map.update({f"model.language_model.layers.{i}": int(i >= 30) for i in range(64)})
    qwen.FusedRMSNormGated = None               # the fused kernel needs a newer GPU than the T4
    model, info = TextOnly.from_pretrained(folder, config=cfg, local_files_only=True, device_map=device_map,
                                           dtype=torch.float16, attn_implementation="sdpa", output_loading_info=True)
    assert model.is_loaded_in_4bit, "the base did not load in 4 bits"
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), str(info)[:1000]
    model.eval().requires_grad_(False)
    for layer in model.model.language_model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.causal_conv1d_fn = None
            layer.linear_attn.chunk_gated_delta_rule = triangular_chunk_gated_delta_rule
    return model


def attach_adapter(model, folder):
    """LoRA as forward hooks: output + scale * (x A^T) B^T on every adapted linear layer, in float32."""
    from safetensors.torch import load_file
    cfg = json.loads((folder / "adapter_config.json").read_text())
    assert cfg["labels"] == LABELS and cfg["task_type"] == "SEQ_CLS"
    r, scale = int(cfg["r"]), float(cfg["lora_alpha"]) / int(cfg["r"])
    st = load_file(str(folder / "adapter_model.safetensors"))
    n = 0
    for key in sorted(k for k in st if k.endswith(".lora_A.weight")):
        name = key.removesuffix(".lora_A.weight").replace("base_model.model.model.", "model.", 1)
        mod = model.get_submodule(name)
        a = st[key].to(mod.weight.device, torch.float32)
        b = st[key.replace(".lora_A.", ".lora_B.")].to(mod.weight.device, torch.float32)
        assert a.shape == (r, mod.in_features) and b.shape == (mod.out_features, r), name
        mod.register_forward_hook(lambda m, args, out, a=a, b=b:
                                  (out.float() + scale * F.linear(F.linear(args[0].float(), a), b)).to(out.dtype))
        n += 1
    head = st["base_model.model.score.weight"].to(model.score.weight.device, torch.float32)
    assert head.shape[0] == 18 and torch.isfinite(head).all()
    return head, n


class Reader:
    def __init__(self, model, head, tok):
        self.model, self.head, self.tok = model, head, tok

    def tokenize(self, texts):
        ids = self.tok(list(texts), add_special_tokens=True, truncation=True, max_length=MAX_LEN)["input_ids"]
        return [x or [self.tok.eos_token_id] for x in ids]

    def forward(self, batch_ids):
        with torch.inference_mode():
            batch = self.tok.pad({"input_ids": batch_ids}, padding=True, return_tensors="pt")
            ids, mask = batch.input_ids.to("cuda:0"), batch.attention_mask.to("cuda:0")
            hidden = self.model.model.language_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(hidden), device=hidden.device), (mask.sum(1) - 1).to(hidden.device)]
            return F.linear(last.to(self.head.device, torch.float32), self.head).cpu().numpy()

    def is_oom(self, e):
        return isinstance(e, torch.cuda.OutOfMemoryError)

    def empty_cache(self):
        torch.cuda.empty_cache()


class DryReader:
    """CPU stand-in for the tests: word-count 'tokens', random logits, optional sleep per row."""
    def __init__(self, sleep_s=0.0, oom_at=()):
        self.sleep_s, self.oom_at, self.calls = sleep_s, set(oom_at), 0

    def tokenize(self, texts):
        return [[0] * min(max(len(str(t).split()), 1), MAX_LEN) for t in texts]

    def forward(self, batch_ids):
        self.calls += 1
        if self.calls in self.oom_at:
            raise MemoryError("dry OOM")
        time.sleep(self.sleep_s * len(batch_ids))
        return np.random.default_rng(len(batch_ids[0])).normal(0, 3, (len(batch_ids), 18)).astype(np.float32)

    def is_oom(self, e):
        return isinstance(e, MemoryError)

    def empty_cache(self):
        pass


def priority_order(lengths, priority, chunk=64):
    """Rows to score, in order: the priority list cut into chunks of `chunk` rows, longest first inside each chunk
    (so a deadline leaves the end of the priority list unscored, and batches still have similar lengths)."""
    out = []
    for k in range(0, len(priority), chunk):
        part = np.asarray(priority[k:k + chunk], dtype=np.int64)
        out.append(part[np.argsort([-lengths[j] for j in part], kind="stable")])
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def score(reader, texts, deadline, batch=4, what="rows", clock=time.time, priority=None, chunk=64):
    """18 logits per text (head order) and which texts were scored before the deadline. Author's loop + deadline.
    priority (D'' only): row indices to score, most important first; the other rows are never scored."""
    ids = reader.tokenize(texts)
    if priority is None:
        order = np.argsort([-len(x) for x in ids], kind="stable")
    else:
        order = priority_order([len(x) for x in ids], priority, chunk)
    logits = np.zeros((len(ids), 18), np.float32)
    scored = np.zeros(len(ids), bool)
    bs, i, t, shown = batch, 0, clock(), clock()
    st = dict(halvings=0, first_batch_s=None, first_batch_rows=0, deadline_hit=False)
    while i < len(order):
        if clock() > deadline:
            st["deadline_hit"] = True
            log(f"{what}: deadline reached, {len(order) - i:,} rows left unscored")
            break
        idx = order[i:i + bs]
        tb = clock()
        try:
            logits[idx] = reader.forward([ids[j] for j in idx])
        except Exception as e:
            if not reader.is_oom(e) or bs == 1:
                raise
            reader.empty_cache()
            bs = max(1, bs // 2)
            st["halvings"] += 1
            log(f"{what}: out of GPU memory, batch size now {bs}")
            continue
        if st["first_batch_s"] is None:
            st["first_batch_s"], st["first_batch_rows"] = clock() - tb, len(idx)
        scored[idx] = True
        i += len(idx)
        if clock() - shown > 120 or i == len(order):
            rate = (clock() - t) / i
            log(f"{what}: {i:,}/{len(order):,} rows | {rate:.2f} s each | about {rate * (len(order) - i) / 60:.0f} min left")
            shown = clock()
    bad = scored & ~np.isfinite(logits).all(1)
    st["nonfinite_rows"] = int(bad.sum())
    if bad.any():
        log(f"{what}: {bad.sum()} rows gave non-finite scores; treated as unscored")
        scored &= ~bad
        logits[bad] = 0
    st["score_s"] = clock() - t
    st["rows"], st["scored"], st["planned"] = len(ids), int(scored.sum()), int(len(order))
    st["max_tokens"] = int(max((len(x) for x in ids), default=0))
    st["mean_tokens"] = float(np.mean([len(x) for x in ids])) if ids else 0.0
    n_rest = st["scored"] - st["first_batch_rows"]
    st["s_per_row"] = st["score_s"] / max(1, st["scored"])
    st["s_per_row_after_first"] = (st["score_s"] - (st["first_batch_s"] or 0)) / n_rest if n_rest > 0 else None
    return logits, scored, st


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-csv", required=False)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--out", required=False)
    ap.add_argument("--deadline-epoch", type=float, default=None)
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--temp", default="/kaggle/temp")
    ap.add_argument("--local", default="/kaggle/tmp/d27b_nf4")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="CPU test: no torch, random logits")
    ap.add_argument("--dry-sleep", type=float, default=0.0)
    ap.add_argument("--keep-local", action="store_true")
    ap.add_argument("--priority-ids", default=None, help="D'': file of ids (one per line), most important first; only these are scored")
    ap.add_argument("--chunk", type=int, default=64)
    a = ap.parse_args(argv)
    input_root, temp = Path(a.input_root), Path(a.temp)
    loc = locate(input_root)
    REC["inputs"] = {k: (str(v) if not isinstance(v, list) else [str(x) for x in v]) for k, v in loc.items() if k != "wheels"}
    REC["check"], _ = check_inputs(loc, strict_sizes=not a.dry_run)
    log("inputs ok:", json.dumps({k: REC["check"][k] for k in ("adapter_bytes", "adapter_sha_ok", "shard_bytes", "shard_keys")}))
    if a.check_only:
        print("== D27B CHECK OK ==", flush=True)
        return 0
    rows = pd.read_csv(a.rows_csv, dtype={a.id_col: str})
    texts = rows[a.text_col].fillna("").astype(str).tolist()
    priority = None
    if a.priority_ids:
        pos = {x: i for i, x in enumerate(rows[a.id_col].astype(str))}
        want = [x.strip() for x in Path(a.priority_ids).read_text().splitlines() if x.strip()]
        assert len(set(want)) == len(want) and all(x in pos for x in want), "priority ids: duplicates or ids not in the rows"
        priority = [pos[x] for x in want]
        REC["priority_rows"] = len(priority)
    deadline = a.deadline_epoch if a.deadline_epoch is not None else T0 + 8.4 * 3600
    REC.update(rows=len(rows), deadline_epoch=deadline, deadline_in_h=round((deadline - time.time()) / 3600, 3))
    staged = []
    try:
        staged, REC["stage"] = stage_shards(loc["shards"], Path(a.local))
        if a.dry_run:
            reader = DryReader(a.dry_sleep)
        else:
            py38 = temp / "d27b_py38"
            t = time.time()
            if not (py38 / "transformers").is_dir():
                subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check",
                                "--quiet", "--target", str(py38), *loc["wheels"]], check=True)
            REC["install_s"] = round(time.time() - t, 1)
            gpu_setup(py38)
            from transformers import AutoTokenizer
            t = time.time()
            model = load_backbone(build_base(temp / "d27b_base", staged, loc["reference"]))
            head, n_hooks = attach_adapter(model, loc["adapter"])
            tok = AutoTokenizer.from_pretrained(loc["reference"], local_files_only=True)
            tok.padding_side = "right"
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            REC.update(load_s=round(time.time() - t, 1), lora_layers=n_hooks,
                       gpu_alloc_after_load_gib=[round(torch.cuda.memory_allocated(d) / 2**30, 2) for d in range(2)])
            log(f"27B (NF4) + adapter ready in {REC['load_s']} s: {n_hooks} LoRA layers, GPU {REC['gpu_alloc_after_load_gib']} GiB")
            for d in range(2):
                torch.cuda.reset_peak_memory_stats(d)
            reader = Reader(model, head, tok)
        logits, scored, st = score(reader, texts, deadline, batch=a.batch, what="d27b", priority=priority, chunk=a.chunk)
        REC["score"] = st
        if not a.dry_run:
            REC["gpu_peak_alloc_gib"] = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(2)]
            REC["gpu_peak_reserved_gib"] = [round(torch.cuda.max_memory_reserved(d) / 2**30, 2) for d in range(2)]
    finally:
        if not a.keep_local:
            for p in staged:
                if str(p).startswith(str(Path(a.local))):
                    Path(p).unlink(missing_ok=True)
    REC["total_s"] = round(time.time() - T0, 1)
    np.savez(a.out, ids=np.asarray(rows[a.id_col].astype(str).tolist(), dtype="U"), labels=np.asarray(LABELS, dtype="U"),
             logits=logits.astype(np.float32), scored=scored, rec=np.asarray(json.dumps(REC, default=str)))
    log("record", json.dumps(REC, default=str)[:4000])
    print("== D27B DONE ==", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
