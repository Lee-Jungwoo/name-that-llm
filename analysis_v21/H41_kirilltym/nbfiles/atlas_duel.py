"""Compare two candidate authors with the public ATLAS adapter on Qwen3-4B-Base.

Checkpoint and label order: harshitakumari256/ntl-atlas-bundle v1, CC BY-SA 4.0.
Only the tensor file and the configuration are read from the adapter dataset.
The paired layout and direct likelihood calculation below are independent.
"""

import json
from pathlib import Path

import numpy as np
import torch
from clm_member import load_model, sha256
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

CONFIG = "atlas_config.json"
ADAPTER = "atlas_trainable.safetensors"
PUBLIC_OOF = "oof_all.parquet"
FILE_HASHES = {
    CONFIG: "7fc2a48025875946756bac4936221ea05440b6a107b445db94a4540412f43adc",
    ADAPTER: "a5af76fc6bc5f465dac26f44dfb8e1122b149312e61ec8712e425db11e03e48c",
    PUBLIC_OOF: "59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798",
}


def read_config(folder, files=(CONFIG, ADAPTER)):
    for name in files:
        if sha256(folder / name) != FILE_HASHES[name]:
            raise ValueError(f"Unexpected ATLAS asset {name}")
    cfg = json.loads((folder / CONFIG).read_text())
    if (
        cfg["n_prefix"] != 8
        or cfg["r"] != 16
        or cfg["max_len"] != 384
        or not cfg["append_eos"]
        or len(set(cfg["labels"])) != 18
    ):
        raise ValueError("Incompatible ATLAS settings")
    return cfg


class RoutedProjection(nn.Module):
    """Keep the base projection fixed and look up only the desired low-rank updates."""

    def __init__(self, base, common, sources, factor):
        super().__init__()
        self.base = base
        self.register_buffer("common", common)
        self.register_buffer("sources", sources)
        self.factor = factor
        self.route = None

    def forward(self, x):
        base = self.base(x)
        small = F.linear(x.to(self.common.dtype), self.common)
        matrices = self.sources.index_select(0, self.route).transpose(1, 2)
        delta = torch.bmm(small, matrices)
        return base + (self.factor * delta).to(base.dtype)


def attach(model, tensors, cfg):
    """Verify every target and reject any extra or missing tensors."""
    count = len(cfg["labels"])
    rank = cfg["r"]
    prefix = tensors["prefix"]
    if tuple(prefix.shape) != (count, cfg["n_prefix"], model.config.hidden_size):
        raise ValueError("Wrong prefix shape")
    modules = dict(model.named_modules())
    paths = {
        name
        for name, layer in modules.items()
        if isinstance(layer, nn.Linear) and name.rsplit(".", 1)[-1] in cfg["targets"]
    }
    if len(paths) != len(cfg["targets"]) * model.config.num_hidden_layers:
        raise ValueError("Unexpected decoder projection layout")
    keys = {f"lm.{name}.lora_{letter}" for name in paths for letter in ("A", "B")}
    if set(tensors) != keys | {"prefix"}:
        raise ValueError("LoRA keys do not match this checkpoint")

    dtype = model.get_input_embeddings().weight.dtype
    device = model.get_input_embeddings().weight.device
    projections = []
    for name in sorted(paths):
        base = modules[name]
        a = tensors[f"lm.{name}.lora_A"]
        b = tensors[f"lm.{name}.lora_B"]
        if a.shape != (rank, base.in_features) or b.shape != (
            count,
            base.out_features,
            rank,
        ):
            raise ValueError(f"Wrong adapter dimensions at {name}")
        update = RoutedProjection(
            base,
            a.to(device=device, dtype=dtype),
            b.to(device=device, dtype=dtype),
            cfg["alpha"] / rank,
        )
        parent, attr = name.rsplit(".", 1)
        setattr(modules[parent], attr, update)
        projections.append(update)
    return projections, prefix.to(device=device, dtype=dtype)


def encode(tokenizer, texts, end_token, width):
    """One EOS per text. The 384-token limit includes EOS."""
    return [
        t.ids[: width - 1] + [end_token]
        for t in tokenizer.encode_batch(list(texts), add_special_tokens=False)
    ]


def token_logp(head, hidden, targets, chunk_size=128):
    """Reduce the vocabulary dimension before moving on to the next chunk."""
    pieces = []
    for h, t in zip(hidden.split(chunk_size), targets.split(chunk_size), strict=True):
        logits = head(h).float()
        picked = logits.gather(1, t[:, None]).squeeze(1)
        pieces.append(picked - torch.logsumexp(logits, dim=-1))
        del logits
    return torch.cat(pieces)


class DuelReader:
    """Compute exactly two mean log probabilities per answer, in candidate order."""

    def __init__(self, model, tensors, cfg):
        self.model = model
        self.updates, self.prefix = attach(model, tensors, cfg)
        self.device = self.prefix.device
        self.max_tokens = cfg["max_len"]
        self.eos = model.config.eos_token_id
        self.model.eval()

    @torch.inference_mode()
    def score(self, seqs, pairs):
        if len(seqs) == 0 or len(pairs) != len(seqs):
            raise ValueError("Expected one author pair per passage")
        pair = np.asarray(pairs)
        if (
            pair.shape != (len(seqs), 2)
            or pair.dtype.kind not in "iu"
            or (pair < 0).any()
            or (pair >= self.prefix.size(0)).any()
            or (pair[:, 0] == pair[:, 1]).any()
        ):
            raise ValueError("Invalid author pairs")
        lengths = np.array([len(s) for s in seqs])
        if lengths.min() < 1 or lengths.max() > self.max_tokens:
            raise ValueError("Invalid sequence length")
        if any(s[-1] != self.eos for s in seqs):
            raise ValueError("Missing EOS")

        # Place each answer twice, once for each candidate. Pad only on the right.
        targets = np.full((len(seqs), lengths.max()), self.eos, dtype=np.int64)
        for row, seq in zip(targets, seqs, strict=True):
            row[: len(seq)] = seq
        tokens = torch.as_tensor(targets, device=self.device).repeat_interleave(2, dim=0)
        route = torch.as_tensor(pair.reshape(-1), dtype=torch.long, device=self.device)
        for layer in self.updates:
            layer.route = route

        # EOS is a target only. The final prefix state predicts the first token.
        prompt = self.prefix.index_select(0, route)
        words = self.model.get_input_embeddings()(tokens[:, :-1])
        embeds = torch.cat((prompt, words), dim=1)
        hidden = self.model.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
        preds = hidden[:, prompt.shape[1] - 1 :]
        if preds.shape[:2] != tokens.shape:
            raise ValueError("Off-by-one error at the prefix boundary")
        active = (
            torch.arange(tokens.shape[1], device=self.device)[None, :]
            < (torch.as_tensor(lengths, device=self.device).repeat_interleave(2)[:, None])
        )
        values = token_logp(self.model.get_output_embeddings(), preds[active], tokens[active])
        total = values.new_zeros(tokens.shape)
        total[active] = values
        mean = total.sum(1) / active.sum(1)
        scores = mean.reshape(-1, 2).cpu().numpy()
        if not np.isfinite(scores).all() or np.max(scores) > 1e-4:
            raise ValueError("Invalid language model score")
        return scores


def load(base, folder, device):
    base = Path(base)
    cfg = read_config(folder)
    model = load_model(str(base), torch.float16, device)
    if (
        model.config.model_type != "qwen3"
        or model.config.hidden_size != 2560
        or model.config.num_hidden_layers != 36
        or model.config.eos_token_id != 151643
    ):
        raise ValueError("Expected Qwen3-4B-Base")
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    if tokenizer.token_to_id("<|endoftext|>") != model.config.eos_token_id:
        raise ValueError("Tokenizer EOS mismatch")
    tensors = load_file(folder / ADAPTER, device="cpu")
    return DuelReader(model, tensors, cfg), tokenizer, cfg