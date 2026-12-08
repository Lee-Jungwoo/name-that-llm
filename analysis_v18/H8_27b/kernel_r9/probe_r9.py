# v18-H8 R9 실측 (design 4.3, S1 msg_eeddad3b2059): Qwen3.8-27B 앞 32층 몸통(우리 비공개 데이터셋 p1·p2·p3, 공식 텐서 그대로)을
# Kaggle T4 x 2에 fp16 두 장 나누기(임베딩 CPU, 층 0~15 GPU 0, 층 16~31 + 머리 GPU 1)로 올려 추론 속도·메모리·fp16 넘침을 잽니다.
# 학습된 LoRA는 아직 없음: LoRA 104개는 학습 초기값(B = 0, A 무작위)이라 출력은 베이스 몸통과 같고, 계산량은 실제 판독기와 같음. 머리·LayerNorm은 무작위.
# 재는 것: (1) 초/행(fold 하나) → 숨은 test 4,000·6,000행 x fold 3 시간, (2) 장당 최대 메모리, (3) 풀링 깊이 은닉 최대 |h| / fp16 한계 65504, NaN·inf 수.
# 길: fla(Triton) 빠른 길을 먼저, 그다음 torch 대체 길(fla·causal_conv1d 막음)을 짧게. 어느 길이 돌았는지 기록. 외부 가중치 없음(남의 가중치 0).
import glob, json, os, subprocess, sys, time

T0 = time.time()
OUT = "/kaggle/working"
DEADLINE_S = float(os.environ.get("R9_DEADLINE_S", 1.3 * 3600))  # 2회(12-09): 1.3h
TRUNK = "/kaggle/tmp/t32"


def log(*a):
    print(f"[+{time.time() - T0:7.1f}s]", *a, flush=True)


def sh(c, timeout=None):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        return -9, f"timeout {timeout}s"


# ---------------------------------------------------------------- 작업자 (서브프로세스) ----------------------------------------------------------------
def worker(path, n_rows, budget, res_file):
    import importlib.util as iu
    if path == "torch":  # 대체 길: fla·causal_conv1d를 못 찾게 막고 transformers를 들임
        sys.modules["fla"] = None
        sys.modules["causal_conv1d"] = None
    import math, re
    import numpy as np
    import torch
    import torch.nn as nn
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()
    R = dict(path=path, n_rows_req=n_rows, budget=budget, torch=torch.__version__, transformers=transformers.__version__,
             cuda=torch.version.cuda, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    for m in ("fla", "causal_conv1d", "triton"):
        try:
            mod = __import__(m)
            R[f"{m}_version"] = getattr(mod, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            R[f"{m}_version"] = f"없음 ({type(e).__name__})"
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    # 데코레이터가 고른 구현: 감싼 함수의 원래 모듈 이름
    def impl_name(f):  # hub_kernels.use_kernel_func_from_hub_with_fallback의 wrapped가 가둔 'implementation'
        seen = set()
        while f is not None and id(f) not in seen:
            seen.add(id(f))
            fv = getattr(getattr(f, "__code__", None), "co_freevars", ())
            cells = dict(zip(fv, getattr(f, "__closure__", None) or ()))
            if "implementation" in cells:
                v = cells["implementation"].cell_contents
                return f"{getattr(v, '__module__', '?')}.{getattr(v, '__name__', '?')}"
            f = getattr(f, "__wrapped__", None)
        return "알 수 없음"
    R["impl"] = {n: impl_name(getattr(mq, n)) for n in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn")}
    log(f"[{path}] torch {R['torch']} cuda {R['cuda']} transformers {R['transformers']} fla {R['fla_version']} causal_conv1d {R['causal_conv1d_version']} "
        f"triton {R['triton_version']} | 구현 {R['impl']} | GPU {R['gpus']}")
    assert torch.cuda.device_count() >= 2, "T4 두 장이 필요합니다"

    # 데이터: 대회 train 지문(숨은 test와 같은 꼴), 무작위 n_rows
    import pandas as pd
    cands = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)]
    df = None
    for p in cands:
        d = pd.read_csv(p)
        if "text" in d.columns:
            df = d
            break
    assert df is not None, cands
    texts = df.text.astype(str).sample(n=min(n_rows, len(df)), random_state=0).tolist()
    R["data"] = dict(file=p, rows=len(texts), train_rows=len(df))

    tok = AutoTokenizer.from_pretrained(TRUNK, padding_side="right")
    BOS = PAD = 248044
    assert tok.convert_ids_to_tokens(BOS) == "<|endoftext|>", tok.convert_ids_to_tokens(BOS)
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    lim = 383
    t = time.time()
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    ids_list, starts = [], []
    for e in enc:
        e = e[:lim] or [PAD]
        ids_list.append(np.array([BOS] + e + sep + e, dtype=np.int64))
        starts.append(1 + len(e) + len(sep))
    R["tok_s"] = time.time() - t
    lengths = np.array([len(x) for x in ids_list])
    R["len"] = dict(mean=float(lengths.mean()), max=int(lengths.max()), sep=sep)

    # 몸통: 앞 32층, fp16, 두 장 나누기
    cfg = AutoConfig.from_pretrained(TRUNK)
    n_orig = cfg.num_hidden_layers
    keep = 32
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:keep]
    split = int(os.environ.get("R9_SPLIT_LAST_GPU0", 15))
    with torch.device("meta"):
        _m = AutoModel.from_config(cfg)
    names = [n for n, _ in _m.named_children()]
    del _m
    dm = {}
    for n in names:
        if n == "layers":
            dm.update({f"layers.{i}": (0 if i <= split else 1) for i in range(keep)})
        elif n == "embed_tokens":
            dm[n] = 1  # 2회: 올릴 때만 GPU 1(오프로드 훅 없음) → CPU로 옮긴 뒤 몸통에서 뺌
        elif n == "norm":
            dm[n] = 1
        else:
            dm[n] = 0
    t = time.time()
    trunk, linfo = AutoModel.from_pretrained(TRUNK, config=cfg, dtype=torch.float16, device_map=dm, attn_implementation="sdpa", output_loading_info=True)
    R["load_s"] = time.time() - t
    trunk.norm = nn.Identity()  # 학습 코드와 같음
    # 2회: 임베딩은 몸통 밖 CPU nn.Embedding(fp16)으로 직접 찾음(1회: device_map "cpu"를 accelerate가 오프로드로 보고 forward마다 2.37GiB를 GPU 0으로 옮겨 OOM)
    emb_w = trunk.embed_tokens.weight.detach().to("cpu", torch.float16)
    emb = nn.Embedding.from_pretrained(emb_w, freeze=True)
    trunk.embed_tokens = nn.Identity()
    with torch.cuda.device(1):
        torch.cuda.empty_cache()
    R["emb"] = dict(shape=list(emb_w.shape), dtype=str(emb_w.dtype), device="cpu")
    unexpected = [k for k in linfo["unexpected_keys"] if not (re.search(r"layers\.(\d+)\.", k) and int(re.search(r"layers\.(\d+)\.", k).group(1)) >= keep)]
    R["load"] = dict(missing=len(linfo["missing_keys"]), unexpected=len(unexpected), children=names, device_map={k: str(v) for k, v in dm.items() if not k.startswith("layers.")},
                     model_class=type(trunk).__name__, n_orig=n_orig, keep=len(trunk.layers), split_last_gpu0=split)
    log(f"[{path}] 몸통 올림 {R['load_s']:.1f}초 | {R['load']}")
    assert R["load"]["missing"] == 0 and not unexpected, (linfo["missing_keys"][:5], unexpected[:5])

    class LoRALinear(nn.Module):
        def __init__(self, base, r=16, alpha=32):
            super().__init__()
            self.base = base
            dv = base.weight.device
            self.A = nn.Linear(base.in_features, r, bias=False, device=dv, dtype=torch.float32)
            self.B = nn.Linear(r, base.out_features, bias=False, device=dv, dtype=torch.float32)
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.B.weight)
            self.scale = alpha / r

        def forward(self, x):
            return self.base(x) + (self.B(self.A(x.to(self.A.weight.dtype))) * self.scale).to(x.dtype)

    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj")
    for p_ in trunk.parameters():
        p_.requires_grad_(False)
    n_lora = 0
    for module in list(trunk.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child))
                n_lora += 1
    depths = [2, 5, 7, 9, 14, 19, 24, 32]
    hidden = cfg.hidden_size
    torch.manual_seed(42)
    norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths).to("cuda:1")
    head = nn.Linear(hidden * len(depths), 9).to("cuda:1")
    R["n_lora"] = n_lora
    R["alloc_after_load_gib"] = [torch.cuda.memory_allocated(i) / 2**30 for i in range(2)]
    log(f"[{path}] LoRA {n_lora}개 | 할당 GiB {[round(x, 2) for x in R['alloc_after_load_gib']]}")
    for i in range(2):
        torch.cuda.reset_peak_memory_stats(i)

    st = dict(nonfinite=0, maxabs_pool=0.0, maxabs_all=0.0, per_depth_pool=[0.0] * len(depths), logits_nonfinite=0)

    @torch.no_grad()
    def run(b):
        seqs = [ids_list[i] for i in b]
        w = max(map(len, seqs))
        ids = torch.full((len(seqs), w), PAD, dtype=torch.long)
        mask = torch.zeros((len(seqs), w), dtype=torch.long)
        pool = torch.zeros((len(seqs), w), dtype=torch.long)
        for r_, (i, s) in enumerate(zip(b, seqs)):
            ids[r_, :len(s)] = torch.from_numpy(s)
            mask[r_, :len(s)] = 1
            pool[r_, starts[i]:len(s)] = 1
        with torch.autocast("cuda", dtype=torch.float16):
            out = trunk(inputs_embeds=emb(ids).to("cuda:0"), attention_mask=mask, output_hidden_states=True, use_cache=False)
        feats = []
        for j, (d, nm) in enumerate(zip(depths, norms)):
            h = out.hidden_states[d]
            pm = pool.to(h.device).bool().unsqueeze(-1)
            vm = mask.to(h.device).bool().unsqueeze(-1)
            fin = torch.isfinite(h)
            st["nonfinite"] += int(((~fin) & vm).sum())
            a = h.abs().masked_fill(~fin, 0)
            mp = float(a.masked_fill(~pm, 0).amax())
            st["maxabs_pool"] = max(st["maxabs_pool"], mp)
            st["per_depth_pool"][j] = max(st["per_depth_pool"][j], mp)
            st["maxabs_all"] = max(st["maxabs_all"], float(a.masked_fill(~vm, 0).amax()))
            m = pm.float()
            feats.append(nm(((h.float() * m).sum(1) / m.sum(1).clamp(min=1)).to("cuda:1")))
        lg = head(torch.cat(feats, -1))
        st["logits_nonfinite"] += int((~torch.isfinite(lg)).any(1).sum())
        return lg

    def sync():
        for i in range(2):
            torch.cuda.synchronize(i)

    order = np.argsort(lengths)
    batches, cur = [], []
    for i in order:  # 길이순, bs 16, 폭 x 행 수 ≤ 예산
        if cur and (len(cur) + 1 > 16 or max(lengths[cur + [i]]) * (len(cur) + 1) > budget):
            batches.append(cur)
            cur = []
        cur.append(int(i))
    if cur:
        batches.append(cur)
    # 따뜻하게: 가장 긴 배치 하나(Triton 컴파일·최대 메모리)
    t = time.time()
    try:
        run(batches[-1])
        sync()
    except Exception as e:  # noqa: BLE001
        R["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        log(f"[{path}] 첫 배치 실패: {R['error']}")
        json.dump(R, open(res_file, "w"), indent=1)
        sys.exit(3)
    R["first_batch_s"] = time.time() - t
    log(f"[{path}] 첫 배치(가장 긴 {len(batches[-1])}행 x 폭 {int(lengths[batches[-1]].max())}) {R['first_batch_s']:.1f}초")
    n_oom, t, done = 0, time.time(), 0
    stack = list(batches)
    while stack:
        b = stack.pop(0)
        try:
            run(b)
        except torch.OutOfMemoryError:
            n_oom += 1
            for i in range(2):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
            if len(b) == 1:
                raise
            h_ = (len(b) + 1) // 2
            stack[:0] = [b[:h_], b[h_:]]
            continue
        done += len(b)
        if time.time() - T0 > DEADLINE_S:
            R["cut"] = True
            break
    sync()
    el = time.time() - t
    R.update(rows_timed=done, timed_s=el, s_per_row=el / max(done, 1), n_batches=len(batches), n_oom_split=n_oom,
             peak_alloc_gib=[torch.cuda.max_memory_allocated(i) / 2**30 for i in range(2)],
             peak_reserved_gib=[torch.cuda.max_memory_reserved(i) / 2**30 for i in range(2)],
             total_gib=[torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(2)], stats=st,
             fp16_ratio_pool=st["maxabs_pool"] / 65504.0, fp16_ratio_all=st["maxabs_all"] / 65504.0)
    for rows in (4000, 6000):
        R[f"test{rows}_fold3_h"] = rows * R["s_per_row"] * 3 / 3600
    log(f"[{path}] {done}행 {el:.1f}초 = {R['s_per_row']:.4f}초/행·fold | 최대 할당 GiB {[round(x, 2) for x in R['peak_alloc_gib']]} "
        f"(예약 {[round(x, 2) for x in R['peak_reserved_gib']]}, 장 {[round(x, 2) for x in R['total_gib']]}) | OOM 쪼갬 {n_oom} | "
        f"풀링 최대 |h| {st['maxabs_pool']:.4g} ({R['fp16_ratio_pool']:.3f} x fp16 한계), 전체 자리 {st['maxabs_all']:.4g} ({R['fp16_ratio_all']:.3f}), "
        f"NaN·inf {st['nonfinite']}, 로짓 비정상 행 {st['logits_nonfinite']} | 깊이별 풀링 최대 {[round(x, 1) for x in st['per_depth_pool']]} | "
        f"숨은 test fold 3: 4,000행 {R['test4000_fold3_h']:.2f}h, 6,000행 {R['test6000_fold3_h']:.2f}h")
    json.dump(R, open(res_file, "w"), indent=1)


if len(sys.argv) > 1 and sys.argv[1] == "--worker":
    worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    sys.exit(0)

# ---------------------------------------------------------------- 주 프로세스 ----------------------------------------------------------------
log("nvidia-smi:\n" + sh("nvidia-smi --query-gpu=name,memory.total --format=csv")[1])
log("python", sys.version.split()[0], "| 처음 판:", sh(f"{sys.executable} -c 'import torch,transformers;print(torch.__version__, torch.version.cuda, transformers.__version__)'")[1].strip())
res = dict(install={})
for name, cmd, to in (("transformers", f"{sys.executable} -m pip install -q 'transformers==5.24.1'", 900),
                      ("fla", f"{sys.executable} -m pip install -q flash-linear-attention", 600)):  # 2회: causal-conv1d는 1회에 빌드 900초 시간 초과 → 안 깖
    t = time.time()
    rc, out = sh(cmd, timeout=to)
    res["install"][name] = dict(rc=rc, s=round(time.time() - t, 1), tail=out[-400:])
    log(f"설치 {name}: 종료 코드 {rc} ({time.time() - t:.0f}초) {out[-300:] if rc else ''}")

# 몸통 폴더: 세 데이터셋의 safetensors를 한 폴더로(심볼릭 링크) + index 합치기 + p1의 config·토크나이저
t = time.time()
idx = sorted(glob.glob("/kaggle/input/**/index_p*.json", recursive=True))
os.makedirs(TRUNK, exist_ok=True)
wm, tot, COPY = {}, 0, []
for ix in idx:
    d = os.path.dirname(ix)
    j = json.load(open(ix))
    wm.update(j["weight_map"])
    tot += j["metadata"]["total_size"]
    for f in glob.glob(os.path.join(d, "*.safetensors")):  # 2회: 지역 디스크로 순차 복사(1회 from_pretrained가 gcsfuse에서 2.49h)
        dst = os.path.join(TRUNK, os.path.basename(f))
        if not os.path.exists(dst):
            COPY.append((f, dst))
    if os.path.exists(os.path.join(d, "config.json")):
        for f in os.listdir(d):
            if f.endswith((".json", ".txt", ".jinja")) and not f.startswith(("index_", "manifest_", "dataset-")):
                dst = os.path.join(TRUNK, f)
                if not os.path.exists(dst):
                    os.symlink(os.path.join(d, f), dst)
tc = time.time()
from concurrent.futures import ThreadPoolExecutor
def _cp(a):
    rc_, out_ = sh(f"dd if='{a[0]}' of='{a[1]}' bs=64M status=none")
    return rc_
with ThreadPoolExecutor(4) as ex:
    rcs = list(ex.map(_cp, COPY))
res["copy"] = dict(files=len(COPY), s=time.time() - tc, rc=rcs, df=sh("df -h /kaggle/tmp")[1])
log(f"지역 복사 {len(COPY)}개 {sum(os.path.getsize(b) for _, b in COPY) / 1e9:.2f}GB {res['copy']['s']:.1f}초 rc {set(rcs)} | {res['copy']['df'].splitlines()[-1]}")
assert set(rcs) == {0}, rcs
json.dump({"metadata": {"total_size": tot}, "weight_map": wm}, open(os.path.join(TRUNK, "model.safetensors.index.json"), "w"))
res["trunk"] = dict(index=idx, keys=len(wm), bytes=tot, files=len(glob.glob(TRUNK + "/*.safetensors")))
log(f"몸통 폴더 {TRUNK}: index {idx}, 키 {len(wm)}, {tot / 1e9:.2f}GB, safetensors {res['trunk']['files']}개 ({time.time() - t:.1f}초)")
assert len(wm) == 426, len(wm)

N_FLA, N_TORCH = int(os.environ.get("R9_ROWS", 600)), int(os.environ.get("R9_ROWS_TORCH", 160))
for path, n in (("fla", N_FLA), ("torch", N_TORCH)):
    if time.time() - T0 > DEADLINE_S - 1800:
        log(f"{path}: 시간 한도 가까움, 건너뜀")
        continue
    rf = f"{OUT}/r9_{path}.json"
    t = time.time()
    env = dict(os.environ, R9_DEADLINE_S=str(max(600.0, DEADLINE_S - (time.time() - T0))))
    p = subprocess.run([sys.executable, __file__, "--worker", path, str(n), "5120", rf], env=env)
    log(f"작업자 {path}: 종료 코드 {p.returncode} ({time.time() - t:.0f}초)")
    res[path] = json.load(open(rf)) if os.path.exists(rf) else dict(rc=p.returncode)
    res[path]["rc"] = p.returncode
res["total_s"] = time.time() - T0
json.dump(res, open(f"{OUT}/h8_r9.json", "w"), indent=1)
ok = any(isinstance(res.get(k), dict) and res[k].get("s_per_row") for k in ("fla", "torch"))
log("== H8 R9 DONE ==" if ok else "== H8 R9 FAIL == 두 길 모두 초/행 없음")
