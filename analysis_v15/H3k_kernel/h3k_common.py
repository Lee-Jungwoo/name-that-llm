"""v15-H3k 공통: H3m 판독기 셀 원문을 만듭니다 (추론 방식 재기 커널과 제출 커널이 같은 원문을 씀, design.md 3·4장).

- train_h3.py(읽기만)의 LoRALinear, add_lora, StyleClassifier, make_batches, tokenize_all, collate, predict_logits를 ast로 잘라 그대로 옮깁니다(손으로 다시 쓰지 않음).
- 그 뒤에 Kaggle용 몸통 읽기(h3k_build: fp16 / nf4-fp16 / nf4-bf16 / cpu)와 어댑터 확인(h3k_load_adapter)을 붙입니다.
  h3k_build는 train_h3.py의 load_trunk·build_classifier와 같은 순서입니다(앞 keep층 config → AutoModel(sdpa) → norm = Identity → LoRA → 머리).
  다른 점: 계산 dtype을 인자로 받음(PC는 nf4 + bf16 고정), fp16 판은 양자화 없이 읽어 GPU로 옮긴 뒤 LoRA를 붙임, 학습용 설정(gradient checkpointing, 탐침)은 없음.
"""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_H3 = ROOT / "analysis_v15/H3_qwen8b_l24/train_h3.py"
TAKE = ["LoRALinear", "add_lora", "StyleClassifier", "make_batches", "tokenize_all", "collate", "predict_logits"]
OWN = "blkbeansoymilk"
BASE_MODEL = "qwen-lm/qwen-3/Transformers/8b-base/1"  # Qwen 공식 원본 (expq 허용 목록)
# PC(HF Qwen/Qwen3-8B-Base rev 49e3418f)의 파일 sha256 (12-05 PC에서 sha256sum)
BASE_SHA256 = {
    "model-00001-of-00005.safetensors": "9983f1b9ef2f60e7c3730d9bc11ada914e6ec630639b5b020a89bd158cd0446b",
    "model-00002-of-00005.safetensors": "9aa12339835bf7a093d3d0b0a0d2d77f8538301cfc7f8e7ec7a585858ebf7a1f",
    "model-00003-of-00005.safetensors": "c7dd5a191c8da555def0714550375b3c0117751add408fcdda0c2a79ac0186bc",
    "model-00004-of-00005.safetensors": "ad8b708792105133e03fe19e2d56c89c709f677f01285f8b3ede8947d59fd9fe",
    "model-00005-of-00005.safetensors": "fbf24915d47ea030bb68ab0b9488f4515a907185baa6dc26837c9c3f2326a550",
    "config.json": "3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
}
WHEEL = "bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
# H3m L18A의 구조 값 (train_h3.py STRUCTS["L18A"]·CFG, h3_gpu_main.log의 CFG 줄과 같음). 두 커널의 CFG에 넣습니다.
READER_CFG = dict(struct="L18A", keep_layers=18, depths=[2, 4, 6, 9, 12, 15, 18], echo_input=True, echo_sep="\n\n",
                  lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"], lora_r=16, lora_alpha=32, lora_dropout=0.05,
                  max_len=384, bos_id=151643, pad_id=151643, predict_batch_size=16, lora_pool_mode="full",
                  h3k_trainable=8241170, h3k_n_lora=72, h3k_n_linear4bit=126)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def taken_source():
    """train_h3.py에서 TAKE의 정의를 원문 그대로(데코레이터 포함) 잘라 이름 -> 원문으로 돌려줍니다."""
    text = TRAIN_H3.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    out = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in TAKE:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[node.name] = "".join(lines[start - 1:node.end_lineno])
    assert sorted(out) == sorted(TAKE), sorted(set(TAKE) - set(out))
    return out


H3K_TAIL = '''

# ---- v15-H3k: Kaggle용 몸통 읽기와 어댑터 확인 (train_h3.py load_trunk·build_classifier·load_lora와 같은 순서) ----
H3K_MODES = ("fp16", "nf4-fp16", "nf4-bf16", "cpu")


def h3k_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def h3k_install_bnb():
    """bitsandbytes가 없으면 입력 데이터셋의 PyPI 공식 wheel을 인터넷 없이 설치합니다. 버전을 돌려줍니다(실패하면 예외)."""
    import importlib, importlib.util, subprocess, sys
    if importlib.util.find_spec("bitsandbytes") is None:
        hits = sorted(glob.glob(str(INPUT_ROOT / "**/bitsandbytes-*.whl"), recursive=True))
        assert hits, "bitsandbytes wheel이 입력에 없습니다."
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", hits[0]],
                           capture_output=True, text=True)
        print(f"[H3K] pip install {Path(hits[0]).name}: 종료 코드 {r.returncode} {(r.stdout + r.stderr).strip()[-300:]}", flush=True)
        assert r.returncode == 0, "bitsandbytes 설치 실패"
        importlib.invalidate_caches()
    import bitsandbytes as bnb
    return bnb.__version__


def h3k_find_base():
    """Qwen3-8B-Base 폴더 (model_type qwen3이고 경로에 8b-base). NTL_BASE_MODEL이 있으면 그것(로컬 점검)."""
    if os.environ.get("NTL_BASE_MODEL"):
        return os.environ["NTL_BASE_MODEL"]
    for cfg_path in sorted(glob.glob(str(INPUT_ROOT / "**/config.json"), recursive=True)):
        try:
            if json.load(open(cfg_path)).get("model_type") == "qwen3" and "8b-base" in str(Path(cfg_path).parent):
                return str(Path(cfg_path).parent)
        except (OSError, ValueError):
            continue
    return None


def h3k_build(base_dir, device, mode):
    """H3m L18A 판독기를 올립니다. mode: fp16(양자화 없음, fp16 autocast) / nf4-fp16·nf4-bf16(bitsandbytes nf4 double quant, 계산 dtype) / cpu(fp32).
    돌려주는 값: model, tok, info."""
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    assert mode in H3K_MODES, mode
    transformers.logging.set_verbosity_error()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"], (
        tok.convert_ids_to_tokens(CFG["bos_id"]), tok.pad_token_id)  # Qwen3 토크나이저는 BOS를 붙이지 않음 -> 접두 151643을 직접 붙임
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(CFG["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    bnb_version = None
    if mode.startswith("nf4"):
        assert device.type == "cuda", "nf4는 GPU에서만"
        bnb_version = h3k_install_bnb()
        from transformers import BitsAndBytesConfig
        amp = torch.float16 if mode == "nf4-fp16" else torch.bfloat16
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=amp),
                  dtype=amp, device_map={"": 0})
    elif mode == "fp16":
        assert device.type == "cuda", "fp16은 GPU에서만"
        amp = torch.float16
        kw.update(dtype=torch.float16)
    else:
        amp = None
        kw.update(dtype=torch.float32)
    t1 = time.time()
    trunk, linfo = AutoModel.from_pretrained(base_dir, **kw)
    if mode == "fp16":
        trunk.to(device)  # 양자화가 없으므로 몸통을 먼저 옮기고 LoRA를 같은 장치에 만듦
    t2 = time.time()
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    torch.manual_seed(CFG["seed"])
    n_lora = add_lora(trunk, tuple(CFG["lora_targets"]))
    depths = [d for d in CFG["depths"] if d <= keep]
    model = StyleClassifier(trunk, depths, K, amp)
    model.norms.to(device)  # 머리만 옮김 (4비트 몸통은 통째로 .to()하지 않음)
    model.head.to(device)
    model.eval()
    h3k_sync(device)
    n4 = 0
    if mode.startswith("nf4"):
        import bitsandbytes as bnb
        n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unexpected = sorted(linfo["unexpected_keys"])
    left = [k for k in unexpected if not (k.startswith("lm_head") or (re.search(r"layers\\.(\\d+)\\.", k) and int(re.search(r"layers\\.(\\d+)\\.", k).group(1)) >= keep))]
    info = dict(mode=mode, base=str(base_dir), model_class=type(trunk).__name__, model_type=cfg.model_type, hidden_size=cfg.hidden_size,
                layers_orig=n_orig, keep=len(trunk.layers), n_lora=n_lora, n_linear4bit=n4, trainable=trainable, depths=depths,
                missing=len(linfo["missing_keys"]), unexpected=len(unexpected), unexpected_kept_layers=len(left),
                attn=trunk.config._attn_implementation, emb_dtype=str(trunk.embed_tokens.weight.dtype), amp=str(amp), bitsandbytes=bnb_version,
                tok_config_s=t1 - t0, read_s=t2 - t1, total_s=time.time() - t0,
                gpu_alloc_gib=torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else None)
    print(f"[H3K] 판독기 올림 ({mode}): {info['model_class']} hidden {info['hidden_size']} / 원래 {n_orig}층 / 남긴 층 {info['keep']} / LoRA 층 {n_lora} / "
          f"Linear4bit {n4} / 학습 파라미터 {trainable:,} / 누락 키 {info['missing']} / 남는 키 {info['unexpected']} (남긴 층 것 {len(left)}) | "
          f"어텐션 {info['attn']} | 임베딩 {info['emb_dtype']} | autocast {amp} | bitsandbytes {bnb_version} | "
          f"읽기 {info['read_s']:.1f}초, 합 {info['total_s']:.1f}초"
          + (f" | GPU 할당 {info['gpu_alloc_gib']:.2f}GiB" if info["gpu_alloc_gib"] is not None else ""), flush=True)
    assert info["missing"] == 0 and not left, f"몸통 읽기: 누락 키 {info['missing']}, 남긴 층의 남는 키 {left[:3]}"
    if os.environ.get("NTL_H3K_CPU_CHECK") == "1":
        print("CPU 점검: 8B 구조 assert 끔")
    else:
        assert (info["model_type"] == "qwen3" and info["hidden_size"] == 4096 and n_orig == 36 and info["keep"] == CFG["keep_layers"]
                and n_lora == CFG["h3k_n_lora"] and trainable == CFG["h3k_trainable"]), f"H3m L18A 구조가 아닙니다: {info}"
        if mode.startswith("nf4"):
            assert n4 == CFG["h3k_n_linear4bit"], f"Linear4bit {n4} != {CFG['h3k_n_linear4bit']}"
    return model, tok, info


def h3k_load_adapter(model, path, seed=None, fold=None):
    """H3m fold 어댑터를 얹습니다. 라벨 순서·구조·입력 방식이 설정과 같고 학습 파라미터 키 집합이 모델과 같아야 합니다(어긋나면 예외)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["labels"]) == LABELS, f"{path}의 라벨 순서가 노트북 LABELS와 다릅니다."
    c = ckpt["cfg"]
    for key in ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id",
                "lora_pool_mode"):
        assert c.get(key) == CFG[key], f"{path}의 {key}={c.get(key)!r}가 지금 설정 {CFG[key]!r}와 다릅니다."
    if seed is not None:
        assert int(ckpt["seed"]) == int(seed), f"{path}의 seed {ckpt['seed']} != {seed}"
    if fold is not None:
        assert int(ckpt["fold"]) == int(fold), f"{path}의 fold {ckpt['fold']} != {fold}"
    want, got = {n for n, p in model.named_parameters() if p.requires_grad}, set(ckpt["state"])
    assert want == got, f"{path}의 학습 파라미터 키가 모델과 다릅니다: 없는 것 {len(want - got)}, 남는 것 {len(got - want)}"
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    model.eval()


def h3k_timed_predict(model, tok, device, texts, tag):
    """predict_logits와 걸린 초(토큰화 포함, GPU 동기화 뒤).

    design.md 3.3 규칙 6: GPU 메모리가 모자라면(OOM) 배치를 8로 내려 그 호출부터 다시 합니다(그 뒤 호출도 8). 알림을 H3["notes"]에 남깁니다."""
    h3k_sync(device)
    t = time.time()
    try:
        out = predict_logits(model, tok, device, texts, tag=tag)
    except torch.OutOfMemoryError as e:
        if CFG["predict_batch_size"] <= 8:
            raise
        msg = f"H3K OOM ({tag}): 배치 {CFG['predict_batch_size']} → 8로 내려 다시 함 | {str(e).splitlines()[0][:160]}"
        del e
        CFG["predict_batch_size"] = 8
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H3K] {msg}", flush=True)
        globals().setdefault("H3", {}).setdefault("notes", []).append(msg)
        out = predict_logits(model, tok, device, texts, tag=tag)
    h3k_sync(device)
    return out, time.time() - t


@torch.no_grad()
def h3k_longest_probe(model, tok, device, bs):
    """최대 길이(접두 1 + 383 + 구분 + 383)로 꽉 찬 가짜 배치를 3번 순전파해 최대 메모리와 배치당 초를 잽니다."""
    sep = tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    lim = CFG["max_len"] - 1
    width, start = 1 + lim + len(sep) + lim, 1 + lim + len(sep)
    fill = tok(" the", add_special_tokens=False)["input_ids"][0]
    r = dict(bs=bs, tokens=width, oom=False, error=None, s_per_batch=None, peak_alloc_gib=None, peak_reserved_gib=None)
    ids = mask = pool = logits = None
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ids = torch.full((bs, width), fill, dtype=torch.long, device=device)
        ids[:, 0] = CFG["bos_id"]
        mask, pool = torch.ones_like(ids), torch.zeros_like(ids)
        pool[:, start:] = 1
        ts = []
        for _ in range(3):
            h3k_sync(device)
            t = time.time()
            logits = model(ids, mask, pool)
            h3k_sync(device)
            ts.append(time.time() - t)
        r["s_per_batch"] = float(np.mean(ts[1:]))
        r["finite"] = bool(torch.isfinite(logits).all())
        if device.type == "cuda":
            r["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
            r["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    except torch.OutOfMemoryError as e:
        r["oom"], r["error"] = True, str(e).splitlines()[0][:200]
    ids = mask = pool = logits = None
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[H3K] 가장 긴 배치 {bs}행 x {width}토큰: OOM {r['oom']}"
          + (f" | {r['s_per_batch']:.3f}초/배치 ({r['s_per_batch'] / bs:.4f}초/행)" if r["s_per_batch"] is not None else "")
          + (f" | 최대 할당 {r['peak_alloc_gib']:.2f}GiB / 예약 {r['peak_reserved_gib']:.2f}GiB" if r["peak_alloc_gib"] is not None else ""), flush=True)
    return r
'''


def reader_source():
    """판독기 셀 원문. 앞에서 정의돼 있어야 하는 이름: CFG, K, LABELS, INPUT_ROOT, np, os, re, glob, json, gc, math, time, Path."""
    src = taken_source()
    head = ('# v15-H3k: H3m(Qwen3-8B-Base 앞 18층 L18A) 판독기. 아래 정의 일곱 개는 analysis_v15/H3_qwen8b_l24/train_h3.py에서 원문 그대로 옮긴 것입니다\n'
            '# (LoRALinear, add_lora, StyleClassifier, make_batches, tokenize_all, collate, predict_logits). 학습 함수는 없습니다.\n'
            'import hashlib\n'
            'from contextlib import nullcontext\n\n'
            'import torch\n'
            'from torch import nn\n'
            'from torch.nn import functional as F\n\n\n'
            'def pick_device():\n'
            '    if torch.cuda.is_available():\n'
            '        return torch.device("cuda:0")\n'
            '    return torch.device("cpu")\n\n\n'
            'TOK_STATS = {}  # tokenize_all이 tag를 받으면 적는 값 (잘린 지문 수 등)\n'
            'TOK_CACHE = {}  # 같은 지문 목록을 여러 번 토큰화하지 않게 (가장 최근 목록 하나)\n'
            'BAD_LOGITS = {}  # 예측마다 NaN/inf 행 수 (0으로 바꾸기 전)\n\n\n')
    body = "\n\n".join(src[n].rstrip("\n") + "\n" for n in TAKE)
    return head + body + H3K_TAIL


if __name__ == "__main__":
    s = reader_source()
    ast.parse(s)
    print(f"판독기 원문 {len(s.splitlines())}줄 | train_h3.py md5 {md5(TRAIN_H3)} | 옮긴 정의 {TAKE}")
