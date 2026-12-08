"""v18-H8: 공식 Qwen3.8-27B(Qwen3.5 VLM 꼴) 조각에서 언어 몸통 앞 N층 + 임베딩 + 마지막 norm만 뽑아
Qwen3_5TextModel이 AutoModel.from_pretrained로 바로 읽는 폴더를 만듭니다(design.md 3장).

- 키: `model.language_model.` 접두를 뗌(layers.i.*, embed_tokens.weight, norm.weight). 시각·MTP·lm_head·i >= N 층은 뺌.
- config: 원본 text_config 그대로(model_type qwen3_5_text, num_hidden_layers 64, layer_types 64개) + architectures Qwen3_5TextModel.
  학습 코드 load_trunk가 앞 keep층으로 자르므로, keep > N이면 누락 키로 T2가 실패합니다(안전장치).
- 텐서 바이트는 복사만 합니다. 텐서마다 원본 바이트 md5와 쓴 뒤 다시 읽은 바이트 md5를 대조합니다(다르면 종료 코드 1).
- 토크나이저 파일(tokenizer.json, tokenizer_config.json, vocab.json, merges.txt, chat_template.jinja)이 있으면 복사.
사용: python prep_text_ckpt.py <원본 폴더> <출력 폴더> <N> [조각 크기 GB, 기본 5]"""
import hashlib, json, re, shutil, sys, time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC, DST, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
SHARD_B = float(sys.argv[4] if len(sys.argv) > 4 else 5) * 1e9
PFX = "model.language_model."
t0 = time.time()
cfg = json.load(open(SRC / "config.json"))
tc = dict(cfg["text_config"])
assert tc.get("model_type") == "qwen3_5_text", tc.get("model_type")
NL = tc["num_hidden_layers"]
assert 0 < N <= NL and len(tc["layer_types"]) == NL, (N, NL)
idx_p = SRC / "model.safetensors.index.json"
wmap = json.load(open(idx_p))["weight_map"] if idx_p.exists() else None
if wmap is None:  # 조각 하나(작은 smoke 모델)
    with safe_open(SRC / "model.safetensors", "pt") as g:
        wmap = {k: "model.safetensors" for k in g.keys()}


def keep(k):
    if not k.startswith(PFX):
        return False
    r = k[len(PFX):]
    m = re.match(r"layers\.(\d+)\.", r)
    return (m is not None and int(m.group(1)) < N) or r in ("embed_tokens.weight", "norm.weight")


want = sorted(k for k in wmap if keep(k))
n_lay = len({int(re.match(re.escape(PFX) + r"layers\.(\d+)\.", k).group(1)) for k in want if ".layers." in k})
assert n_lay == N and PFX + "embed_tokens.weight" in want and PFX + "norm.weight" in want, (n_lay, N)
shards_in = sorted({wmap[k] for k in want})
print(f"[prep] {SRC} -> {DST}: 앞 {N}층 / {NL}, 키 {len(want)}개 (전체 {len(wmap)}), 읽을 조각 {len(shards_in)}개 {shards_in}", flush=True)
if DST.exists():
    shutil.rmtree(DST)
DST.mkdir(parents=True)


def tb(t):  # 텐서 원래 바이트(bf16도 그대로)
    return t.contiguous().view(torch.uint8).numpy().tobytes() if t.dtype != torch.uint8 else t.numpy().tobytes()


src_md5, out_map, buf, buf_b, n_out, tot_b, tot_p = {}, {}, {}, 0, 0, 0, 0


def flush():
    global buf, buf_b, n_out
    if not buf:
        return
    n_out += 1
    name = f"model-{n_out:05d}.safetensors"
    save_file(buf, str(DST / name), metadata={"format": "pt"})
    for k in buf:
        out_map[k] = name
    buf, buf_b = {}, 0


by_shard = {}
for k in want:
    by_shard.setdefault(wmap[k], []).append(k)
for sh in shards_in:
    with safe_open(SRC / sh, "pt") as g:
        for k in by_shard[sh]:
            t = g.get_tensor(k)
            nk = k[len(PFX):]
            src_md5[nk] = hashlib.md5(tb(t)).hexdigest()
            buf[nk] = t
            b = t.numel() * t.element_size()
            buf_b += b
            tot_b += b
            tot_p += t.numel()
            if buf_b >= SHARD_B:
                flush()
flush()
names = sorted(set(out_map.values()))
final = {n: f"model-{i + 1:05d}-of-{len(names):05d}.safetensors" for i, n in enumerate(names)}
for n in names:
    (DST / n).rename(DST / final[n])
out_map = {k: final[v] for k, v in out_map.items()}
json.dump({"metadata": {"total_size": tot_b, "source": str(SRC), "keep_layers": N}, "weight_map": dict(sorted(out_map.items()))},
          open(DST / "model.safetensors.index.json", "w"), indent=1)
tc2 = dict(tc)
tc2["architectures"] = ["Qwen3_5TextModel"]
tc2.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
json.dump(tc2, open(DST / "config.json", "w"), indent=1)
for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja", "generation_config.json"):
    if (SRC / f).exists():
        shutil.copy2(SRC / f, DST / f)
bad = []
for n in sorted(set(out_map.values())):
    with safe_open(DST / n, "pt") as g:
        for k in g.keys():
            if hashlib.md5(tb(g.get_tensor(k))).hexdigest() != src_md5[k]:
                bad.append(k)
ok = not bad and set(src_md5) == set(out_map)
json.dump(dict(src=str(SRC), n_keep=N, n_keys=len(out_map), params=tot_p, bytes=tot_b, tensor_md5=src_md5, ok=ok),
          open(DST / "prep_manifest.json", "w"), indent=0)
print(f"[prep] 씀: 조각 {len(set(out_map.values()))}개, 키 {len(out_map)}, 파라미터 {tot_p:,} ({tot_b / 2**30:.2f}GiB), 텐서 바이트 md5 대조 "
      f"{'모두 같음' if ok else f'다름 {bad[:3]}'} | {time.time() - t0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
