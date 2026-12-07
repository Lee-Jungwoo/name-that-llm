# v17-H1: 둘째 14B(V17H1) 판독기 test 추론 — v16-H7 14B(H11) 셀(이 노트북 셀 29, v17-H1 바꿈 포함)의 이름 사본(h14 → h17, 만든 곳 make_k.py to17).
# 몸통(Qwen3-14B-Base)·구조(L27A)·토크나이저 파일(H11 데이터셋)·계산 방식(fp16 두 장 나누기)은 H11과 같고, 어댑터·OOF만 ntl-v17-h1-weights의 V17H1 파일입니다.
# H11 셀이 모델을 내린 뒤 몸통을 다시 올립니다(두 번째 읽기). 검증 일치 ≥ 0.98·비정상 0이면 fold 3개(R22) → 구성 <그때 구성>_h17, 아니면 V17H1 없이.
h3k_mark("h17_start")
H17_TESTS = {}
h17_oof = h17_test = None
H3["h17"] = dict(used=False, folds=[], skipped=[], dropped=[], mode=CFG["h17"]["mode"])
_c17 = CFG["h17"]
h17_units = None
H17_STATS = {}                   # 예측 tag -> 풀링 깊이 은닉 상태(풀링 토큰)의 NaN·inf 수, 최대 |h|
H17_STATS_LOCK = threading.Lock()
H17_TOK_LOCK = threading.Lock()  # tokenize_all의 TOK_CACHE를 두 단위 스레드가 함께 쓰므로
H17_BATCH = {}                   # 예측 tag -> 배치 수·예산 쪼갬·OOM 쪼갬·최대 토큰
H17_TOK = {}                     # 토크나이저 출처 기록 (한 번만 만듦)


class StyleClassifier17(nn.Module):
    """H11(train_h11_run.py) StyleClassifier와 같은 계산·같은 파라미터 이름(trunk·norms·head). 다른 점: 몸통이 두 장에 나뉘면 깊이마다 장치를 맞추고,
    풀링 깊이 은닉 상태의 NaN·inf 수와 최대 |h|를 stats_tag 이름으로 H17_STATS에 더합니다(fp16 넘침 점검)."""

    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)
        self.stats_tag = None

    def forward(self, input_ids, attention_mask, pool_mask):
        ctx = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()
        with ctx:
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        dev = self.head.weight.device
        feats = []
        nf = torch.zeros((), dtype=torch.long, device=dev)
        mx = torch.zeros((), dtype=torch.float32, device=dev)
        for depth, norm in zip(self.depths, self.norms):
            h = out.hidden_states[depth]
            pm = pool_mask.to(h.device)
            m = pm.unsqueeze(-1).float()
            fin = torch.isfinite(h)
            pb = pm.bool().unsqueeze(-1)
            nf = nf + ((~fin) & pb).sum().to(dev)
            mx = torch.maximum(mx, torch.where(fin & pb, h.abs(), torch.zeros((), dtype=h.dtype, device=h.device)).amax().float().to(dev))
            pooled = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
            feats.append(norm(pooled.to(dev)))
        if self.stats_tag is not None:
            with H17_STATS_LOCK:
                s_ = H17_STATS.setdefault(self.stats_tag, dict(nonfinite=0, maxabs=0.0))
                s_["nonfinite"] += int(nf)
                s_["maxabs"] = max(s_["maxabs"], float(mx))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def h17_find_base():
    """Qwen3-14B-Base 폴더 (model_type qwen3이고 경로 조각에 14b-base). NTL_H14_BASE가 있으면 그것(로컬 점검)."""
    if os.environ.get("NTL_H14_BASE"):
        return os.environ["NTL_H14_BASE"]
    for cfg_path in sorted(glob.glob(str(INPUT_ROOT / "**/config.json"), recursive=True)):
        try:
            if json.load(open(cfg_path)).get("model_type") == "qwen3" and "/14b-base/" in str(Path(cfg_path).parent) + "/":
                return str(Path(cfg_path).parent)
        except (OSError, ValueError):
            continue
    return None


def h17_units_of(mode):
    """단위 = 모델 하나가 쓰는 장치 목록. fp16-split: 두 장(CPU 점검은 장치 하나여도 단위 하나), nf4-fp16: 장치마다 하나."""
    if mode == "fp16-split":
        if devs[0].type == "cuda":
            assert len(devs) >= 2, f"fp16-split은 GPU 두 장이 필요합니다: {devs}"
            return [devs[:2]]
        return [devs[:2]]
    return [[d] for d in devs]


def h17_tokenizer(base_dir):
    """S1 msg_e924b28f49f9: Kaggle 14B(V17H1) tokenizer_config.json(md5 064a4c8b…)이 H11 학습 때(5a655ca7…)와 다르므로, 우리 데이터셋의 H11 토크나이저 파일 두 개
    (ntl_v15h11_tokenizer.json·ntl_v15h11_tokenizer_config.json, md5 대조)를 Kaggle 폴더의 토크나이저 쪽 파일 복사본 위에 덮어 씁니다.
    파일이 없거나 md5가 다르면 Kaggle 토크나이저 그대로 + 알림(검증 행 일치 기준이 막음). train 앞 tok_cmp_rows행의 두 토크나이저 id 차이 행 수를 기록합니다."""
    import shutil, tempfile
    from transformers import AutoTokenizer
    if "tok" in H17_TOK:
        return H17_TOK["tok"]
    tok_k = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    rec = dict(kaggle_cfg_md5=hashlib.md5(Path(f"{base_dir}/tokenizer_config.json").read_bytes()).hexdigest() if Path(f"{base_dir}/tokenizer_config.json").exists() else None)
    srcs = {f: find_optional(f) for f in _c17["tok_files"]}
    bad = {f: (str(p) if p is None else hashlib.md5(p.read_bytes()).hexdigest()) for f, p in srcs.items() if p is None or hashlib.md5(p.read_bytes()).hexdigest() != _c17["tok_files"][f][1]}
    if bad:
        msg = f"V17 14B(V17H1) 토크나이저: 우리 데이터셋 H11 파일 없음·md5 다름 {bad} → Kaggle 14B(V17H1) 토크나이저 그대로 (검증 행 일치가 막음)"
        print(f"[V17] {msg}", flush=True)
        H3.setdefault("notes", []).append(msg)
        rec.update(source="kaggle", bad=bad)
        tok = tok_k
    else:
        tmp = Path(tempfile.mkdtemp(prefix="h17_tok_"))
        for f in os.listdir(base_dir):
            if f.endswith((".json", ".txt")) and not f.startswith("model"):
                shutil.copy2(f"{base_dir}/{f}", tmp / f)
        for f, p in srcs.items():
            shutil.copy2(p, tmp / _c17["tok_files"][f][0])
        tok = AutoTokenizer.from_pretrained(tmp, padding_side="right")
        rec.update(source="dataset", dir=str(tmp), files={f: _c17["tok_files"][f][1] for f in srcs})
    n = min(_c17["tok_cmp_rows"], len(train))
    a = tok_k(list(train.text.values[:n]), add_special_tokens=False)["input_ids"]
    b = tok(list(train.text.values[:n]), add_special_tokens=False)["input_ids"]
    sep_k, sep_h = tok_k(CFG["echo_sep"], add_special_tokens=False)["input_ids"], tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    rec.update(cmp_rows=n, cmp_diff_rows=int(sum(x != y_ for x, y_ in zip(a, b))), sep=dict(kaggle=sep_k, used=sep_h),
               bos_pad=dict(kaggle=[tok_k.bos_token_id, tok_k.pad_token_id], used=[tok.bos_token_id, tok.pad_token_id]))
    print(f"[V17] 14B(V17H1) 토크나이저: {rec['source']} | Kaggle tokenizer_config md5 {rec['kaggle_cfg_md5']} | train 앞 {n}행 id 다른 행 {rec['cmp_diff_rows']} | "
          f"구분 {sep_k} / {sep_h}", flush=True)
    H17_TOK.update(tok=tok, rec=rec)
    return tok


def _h17_fwd(model, ids, mask, pool):
    return model(ids, mask, pool)


def h17_empty_cache():
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()


@torch.no_grad()
def h17_predict_logits(model, tok, device, texts, tag):
    """14B(V17H1) 전용 예측 (S1 msg_e924b28f49f9, H2 2차 batches_budget를 옮김): 길이순 bs행 배치에서 폭(가장 긴 행) x 행 수 > tok_budget이면 반으로 계속 쪼갬.
    그래도 GPU 메모리가 모자라면(OOM) 그 배치만 반으로 나눠 다시 함(한 행이 OOM이면 예외). 전역 predict_batch_size는 건드리지 않음. 비정상 로짓 행은 0 + BAD_LOGITS."""
    model.eval()
    with H17_TOK_LOCK:
        ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(x) for x in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    st = dict(batches=0, split_budget=0, split_oom=0, max_tokens=0, max_rows=0, budget=_c17["tok_budget"], bs=_c17["bs"])
    stack = list(make_batches(lengths, _c17["bs"], False))
    while stack:
        b = stack.pop(0)
        width = int(lengths[b].max())
        if len(b) > 1 and width * len(b) > _c17["tok_budget"]:
            h = (len(b) + 1) // 2
            stack[:0] = [b[:h], b[h:]]
            st["split_budget"] += 1
            continue
        oom = None
        try:
            ids, mask, pool = collate(ids_list, starts, b, CFG["pad_id"], device)
            out[b] = _h17_fwd(model, ids, mask, pool).float().cpu().numpy()
        except torch.OutOfMemoryError as e:
            if len(b) == 1:
                raise
            oom = str(e).splitlines()[0][:160]
        ids = mask = pool = None
        if oom is not None:
            h17_empty_cache()
            h = (len(b) + 1) // 2
            stack[:0] = [b[:h], b[h:]]
            st["split_oom"] += 1
            msg = f"V17 14B(V17H1) OOM ({tag}): {len(b)}행 x 폭 {width} 배치를 반으로 나눠 다시 | {oom}"
            print(f"[V17] {msg}", flush=True)
            H3.setdefault("notes", []).append(msg)
            continue
        st["batches"] += 1
        st["max_tokens"] = max(st["max_tokens"], width * len(b))
        st["max_rows"] = max(st["max_rows"], len(b))
    H17_BATCH[tag] = st
    bad = ~np.isfinite(out).all(1)
    BAD_LOGITS[tag] = BAD_LOGITS.get(tag, 0) + int(bad.sum())
    if bad.any():
        print(f"경고: [{tag}] 비정상 로짓 {bad.sum()}개는 0으로 대체합니다.", flush=True)
        out[bad] = 0
    return out


def h17_timed_predict(model, tok, device, texts, tag):
    """h17_predict_logits와 걸린 초(토큰화 포함, GPU 동기화 뒤)."""
    h3k_sync(device)
    t = time.time()
    out = h17_predict_logits(model, tok, device, texts, tag)
    h3k_sync(device)
    return out, time.time() - t


def h17_build(base_dir, mode, udevs):
    """H11 L27A 판독기를 올립니다. mode: fp16-split / nf4-fp16 / cpu(fp32, 점검). 돌려주는 값: model, tok, info, 입력 장치."""
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()
    t0 = time.time()
    tok = h17_tokenizer(base_dir)
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"], (tok.convert_ids_to_tokens(CFG["bos_id"]), tok.pad_token_id)
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(_c17["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    bnb_version, dm = None, None
    if mode == "fp16-split":
        assert len(udevs) == 2 and all(d.type == "cuda" for d in udevs), udevs
        amp = torch.float16
        with torch.device("meta"):
            _m = AutoModel.from_config(cfg)
        _names, _nl = [n for n, _ in _m.named_children()], len(_m.layers)
        del _m
        g0, g1 = udevs[0].index, udevs[1].index
        dm = {}
        for n in _names:
            if n == "layers":
                dm.update({f"layers.{i}": (g0 if i <= _c17["split_last_gpu0"] else g1) for i in range(_nl)})
            else:
                dm[n] = g1 if n == "norm" else g0
        kw.update(dtype=torch.float16, device_map=dm)
        in_dev, head_dev = udevs[0], udevs[1]
    elif mode == "nf4-fp16":
        assert len(udevs) == 1 and udevs[0].type == "cuda", udevs
        bnb_version = h3k_install_bnb()
        from transformers import BitsAndBytesConfig
        amp = torch.float16
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=amp),
                  dtype=amp, device_map={"": udevs[0].index})
        in_dev = head_dev = udevs[0]
    else:
        assert mode == "cpu" and all(d.type == "cpu" for d in udevs), (mode, udevs)
        amp = None
        kw.update(dtype=torch.float32)
        in_dev = head_dev = udevs[0]
    t1 = time.time()
    trunk, linfo = AutoModel.from_pretrained(base_dir, **kw)
    t2 = time.time()
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않음 (H11과 같음)
    torch.manual_seed(CFG["seed"])
    n_lora = add_lora(trunk, tuple(CFG["lora_targets"]))
    depths = [d for d in _c17["depths"] if d <= keep]
    model = StyleClassifier17(trunk, depths, K, amp)
    model.norms.to(head_dev)
    model.head.to(head_dev)
    model.eval()
    for d in udevs:
        h3k_sync(d)
    n4 = 0
    if mode == "nf4-fp16":
        import bitsandbytes as bnb
        n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unexpected = sorted(linfo["unexpected_keys"])
    left = [k for k in unexpected if not (k.startswith("lm_head") or (re.search(r"layers\.(\d+)\.", k) and int(re.search(r"layers\.(\d+)\.", k).group(1)) >= keep))]
    layer_dev = [str(next(l.parameters()).device) for l in trunk.layers]
    info = dict(mode=mode, units=[str(d) for d in udevs], base=str(base_dir), model_class=type(trunk).__name__, model_type=cfg.model_type, hidden_size=cfg.hidden_size,
                layers_orig=n_orig, keep=len(trunk.layers), n_lora=n_lora, n_linear4bit=n4, trainable=trainable, depths=depths,
                missing=len(linfo["missing_keys"]), unexpected=len(unexpected), unexpected_kept_layers=len(left), attn=trunk.config._attn_implementation,
                emb_dtype=str(trunk.embed_tokens.weight.dtype), emb_device=str(trunk.embed_tokens.weight.device), head_device=str(model.head.weight.device),
                layer_devices={d: [i for i, x in enumerate(layer_dev) if x == d] for d in sorted(set(layer_dev))}, amp=str(amp), bitsandbytes=bnb_version,
                tok_config_s=t1 - t0, read_s=t2 - t1, total_s=time.time() - t0,
                gpu_alloc_gib={str(d): torch.cuda.memory_allocated(d) / 2**30 for d in udevs if d.type == "cuda"})
    print(f"[V17] 14B(V17H1) 판독기 올림 ({mode}, {info['units']}): {info['model_class']} hidden {info['hidden_size']} / 원래 {n_orig}층 / 남긴 층 {info['keep']} / LoRA 층 {n_lora} / "
          f"Linear4bit {n4} / 학습 파라미터 {trainable:,} / 깊이 {depths} / 누락 키 {info['missing']} / 남는 키 {info['unexpected']} (남긴 층 것 {len(left)}) | "
          f"층 장치 { {d: (v[0], v[-1], len(v)) for d, v in info['layer_devices'].items()} } | 임베딩 {info['emb_device']} {info['emb_dtype']} | 머리 {info['head_device']} | "
          f"autocast {amp} | 읽기 {info['read_s']:.1f}초, 합 {info['total_s']:.1f}초 | GPU 할당 { {k: round(v, 2) for k, v in info['gpu_alloc_gib'].items()} }", flush=True)
    assert info["missing"] == 0 and not left, f"몸통 읽기: 누락 키 {info['missing']}, 남긴 층의 남는 키 {left[:3]}"
    if mode == "fp16-split":
        assert info["layer_devices"].get(str(udevs[0]), []) == list(range(_c17["split_last_gpu0"] + 1)) and info["head_device"] == str(udevs[1]), info["layer_devices"]
    if os.environ.get("NTL_H3K_CPU_CHECK") == "1":
        print("CPU 점검: 14B(V17H1) 구조 assert 끔")
    else:
        assert (info["model_type"] == "qwen3" and info["hidden_size"] == _c17["hidden"] and n_orig == _c17["layers_orig"] and info["keep"] == _c17["keep_layers"]
                and n_lora == _c17["n_lora"] and trainable == _c17["trainable"]), f"H11 L27A 구조가 아닙니다: {info}"
        if mode == "nf4-fp16":
            assert n4 == _c17["n_linear4bit"], f"Linear4bit {n4} != {_c17['n_linear4bit']}"
    return model, tok, info, in_dev


def h17_load_adapter(model, path, fold):
    """H11 fold 어댑터를 얹습니다. 라벨 순서·구조(L27A)·입력 방식이 맞고 학습 파라미터 키 집합이 모델과 같아야 합니다(어긋나면 예외)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["labels"]) == LABELS, f"{path}의 라벨 순서가 노트북 LABELS와 다릅니다."
    want = {k: CFG[k] for k in ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id")}
    want.update({k: _c17[k] for k in ("struct", "keep_layers", "depths", "lora_pool_mode")})
    for key, v in want.items():
        assert ckpt["cfg"].get(key) == v, f"{path}의 {key}={ckpt['cfg'].get(key)!r}가 14B(V17H1) 설정 {v!r}와 다릅니다."
    assert int(ckpt["seed"]) == int(_c17["seed"]) and int(ckpt["fold"]) == int(fold), f"{path}의 seed {ckpt['seed']}·fold {ckpt['fold']} != {_c17['seed']}·{fold}"
    w_, g_ = {n for n, p in model.named_parameters() if p.requires_grad}, set(ckpt["state"])
    assert w_ == g_, f"{path}의 학습 파라미터 키가 모델과 다릅니다: 없는 것 {len(w_ - g_)}, 남는 것 {len(g_ - w_)}"
    r_ = model.load_state_dict(ckpt["state"], strict=False)
    assert not r_.unexpected_keys, r_.unexpected_keys
    model.eval()


def h17_job(u, unit, k, rows=None):
    """단위 u의 모델에 fold k 어댑터를 얹어 test 로짓을 냅니다. rows를 주면 test 대신 그 train 행(검증 행)을 계산해 V17H1 OOF와 비교한 기록을 냅니다."""
    model, tok, _, in_dev = unit
    p = h17_paths[k]
    md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
    h3k_sync(in_dev)
    t0 = time.time()
    h17_load_adapter(model, p, fold=k)
    rec = dict(fold=k, unit=u, device=str(in_dev), file=str(p), md5=md5, load_s=time.time() - t0)
    if rows is not None:
        tag = f"h17_re_fold{k}"
        model.stats_tag = tag
        re_, s = h17_timed_predict(model, tok, in_dev, train.text.values[rows], tag)
        model.stats_tag = None
        ref = _h17_raw[rows]
        st = H17_STATS.get(tag, {})
        rec.update(re_rows=int(len(rows)), re_s=s, re_ba=float(balanced_accuracy_score(y[rows], re_.argmax(1))), re_ba_bf16=float(balanced_accuracy_score(y[rows], ref.argmax(1))),
                   re_top1_agree=float((re_.argmax(1) == ref.argmax(1)).mean()), re_n_diff=int((re_.argmax(1) != ref.argmax(1)).sum()),
                   re_maxdiff=float(np.abs(re_ - ref).max()), re_meandiff=float(np.abs(re_ - ref).mean()), re_zero_rows=int(BAD_LOGITS.get(tag, 0)),
                   re_h_nonfinite=int(st.get("nonfinite", -1)), re_h_maxabs=float(st.get("maxabs", float("nan"))))
        return None, rec
    tag = f"h17_test_fold{k}"
    model.stats_tag = tag
    tst, test_s = h17_timed_predict(model, tok, in_dev, test.text.values, tag)
    model.stats_tag = None
    assert tst.shape == (len(test), K)
    st = H17_STATS.get(tag, {})
    rec.update(test_rows=len(test), test_s=test_s, zero_rows=int(BAD_LOGITS.get(tag, 0)), h_nonfinite=int(st.get("nonfinite", -1)), h_maxabs=float(st.get("maxabs", float("nan"))),
               fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
    print(f"[V17] 단위 {u} ({in_dev}) 14B(V17H1) fold {k}: {Path(p).name} md5 {md5} 읽기 {rec['load_s']:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
          f"({test_s / max(len(test), 1):.4f}초/행) | 0으로 바꾼 행 {rec['zero_rows']} | 은닉 NaN·inf {rec['h_nonfinite']} 최대 |h| {rec['h_maxabs']:.4g} | "
          f"모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    return tst, rec


def h17_set_device(unit):
    if unit[3].type == "cuda":
        torch.cuda.set_device(unit[3])


def h17_check_worker(u, unit, k, res):
    try:
        h17_set_device(unit)
        res[u] = h17_job(u, unit, k, rows=np.where(_h17_fold == k)[0])[1]
    except BaseException as e:  # noqa: BLE001
        res[u] = dict(fold=k, error=f"{type(e).__name__}: {str(e)[:300]}")


def h17_worker(u, unit, ks, errs):
    try:
        h17_set_device(unit)
        for j, k in enumerate(ks):
            el_h = (time.time() - T0) / 3600
            mine = [f["fold_s"] for f in H3["h17"]["folds"] if f["unit"] == u]
            avg_h = float(np.mean(mine)) / 3600 if mine else 0.0
            if j > 0 and el_h + avg_h > CFG["h3s_budget_h"] - CFG["h17_rest_h"]:
                with H3S_LOCK:
                    H3["h17"]["skipped"].append(dict(fold=k, unit=u, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[V17] SKIP 단위 {u} 14B(V17H1) fold {k}: 경과 {el_h:.2f}시간 + 이 단위의 14B(V17H1) 모델 평균 {avg_h:.2f}시간 > {CFG['h3s_budget_h'] - CFG['h17_rest_h']:.2f}시간", flush=True)
                continue
            tst, rec = h17_job(u, unit, k)
            with H3S_LOCK:
                H17_TESTS[k] = tst
                H3["h17"]["folds"].append(rec)
            h3k_save()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errs[u] = (e, traceback.format_exc()[-1500:])
        print(f"[V17] 단위 {u} 14B(V17H1) 스레드 예외: {type(e).__name__}: {str(e)[:300]}", flush=True)


h17_use = False
try:
    assert CFG["h17_run"], "설정 h17_run False (v17-H1 design.md 11장: 바꾸기 = 이 판독기 가중 0) — 몸통을 올리지 않음"
    h17_paths = {k: find_optional(_c17["file"].format(k=k)) for k in CFG["h3k_folds"]}
    assert all(p is not None for p in h17_paths.values()), f"14B(V17H1) fold 어댑터가 입력에 없습니다: {h17_paths}"
    _p17 = find_optional(_c17["oof_file"])
    assert _p17 is not None, f"{_c17['oof_file']}가 입력에 없습니다."
    _z17 = np.load(_p17)
    assert (_z17["ids"].astype(str) == train.id.astype(str).values).all() and (_z17["y"] == y).all(), "14B(V17H1) OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in _z17["labels"]] == LABELS, "14B(V17H1) OOF의 라벨 순서가 노트북 LABELS와 다릅니다."
    _h17_raw = _z17["oof"].astype(np.float64)  # ntl_eval.py가 판독기 로짓을 float64로 읽으므로 같은 값이 나오게
    assert _h17_raw.shape == (len(train), K) and np.isfinite(_h17_raw).all()
    _h17_fold = _z17["fold"].astype(int)
    assert (_h17_fold == _fold_pc).all(), "14B(V17H1) OOF의 fold가 H3m OOF의 fold와 다릅니다."
    H3["h17"]["oof"] = dict(file=_p17.name, md5=hashlib.md5(_p17.read_bytes()).hexdigest(), ba=float(balanced_accuracy_score(y, _h17_raw.argmax(1))))
    print(f"[V17] 14B(V17H1) OOF {_p17.name} md5 {H3['h17']['oof']['md5']} | 단독 OOF BA {H3['h17']['oof']['ba']:.4f}", flush=True)
    base_dir17 = h17_find_base()
    assert base_dir17 is not None, "Qwen3-14B-Base 입력이 없습니다."
    _units_dev = h17_units_of(_c17["mode"])
    _mode17 = _c17["mode"] if devs[0].type == "cuda" else "cpu"
    _ks = list(CFG["h3k_folds"])
    _nU = len(_units_dev)
    H3["h17"]["units"] = [[str(d) for d in ud] for ud in _units_dev]
    h17_units = {}
    for u, ud in enumerate(_units_dev):
        for d in ud:
            if d.type == "cuda":
                torch.cuda.reset_peak_memory_stats(d)
        h17_units[u] = h17_build(base_dir17, _mode17, ud)
        H3.setdefault("build", {})[f"{u}_h17_{_mode17}"] = h17_units[u][2]
    if devs[0].type == "cuda":
        torch.cuda.set_device(devs[0])
    h3k_mark("h17_ready")
    _res17 = {}
    _th = [threading.Thread(target=h17_check_worker, args=(u, h17_units[u], _ks[u], _res17), name=f"h17_chk{u}") for u in h17_units]
    for t in _th:
        t.start()
    for t in _th:
        t.join()
    H3["h17"]["check"] = {str(u): v for u, v in _res17.items()}
    for u, v in sorted(_res17.items()):
        print(f"[V17] 14B(V17H1) 검증: 단위 {u} fold {v['fold']} " + (f"오류 {v['error']}" if "error" in v else
              f"{v['re_rows']}행 {v['re_s']:.1f}초 ({v['re_s'] / v['re_rows']:.4f}초/행) BA {v['re_ba']:.4f} (bf16 OOF {v['re_ba_bf16']:.4f}) | 1순위 일치 {v['re_top1_agree']:.4f} "
              f"(다른 행 {v['re_n_diff']}), 로짓 최대 차이 {v['re_maxdiff']:.4g}, 0으로 바꾼 행 {v['re_zero_rows']} | 은닉 상태 NaN·inf {v['re_h_nonfinite']}, 최대 |h| {v['re_h_maxabs']:.4g}"), flush=True)
    _ok17 = len(_res17) == len(h17_units) and all("error" not in v and v["re_top1_agree"] >= CFG["h3s_fp16_min_agree"] and v["re_zero_rows"] == 0 and v["re_h_nonfinite"] == 0
                                                  for v in _res17.values())
    _rg17 = {u: v["re_s"] / v["re_rows"] for u, v in _res17.items() if "error" not in v}
    _ld17 = {u: v["load_s"] for u, v in _res17.items() if "error" not in v}
    _nx17 = CFG["h17_next"]   # v17-H1: 뒤에 돌 14B(V17H1) 판독기 몫(그 R22 fold 수 x (test 행 x 이 판독기 검증 초/행 + 읽기) + 고정)을 남김
    _rsv17 = ((CFG["r22_next_fixed_s"] + CFG[f"r22_{_nx17}_folds"] * (len(test) * max(_rg17.values()) + max(_ld17.values()))) / 3600
              if _nx17 and CFG[f"{_nx17}_run"] and _rg17 else 0.0)
    _avail_h = CFG["h3s_budget_h"] - (time.time() - T0) / 3600 - CFG["h17_rest_h"] - _rsv17
    _fit = {u: int(max(0.0, _avail_h) * 3600 // (len(test) * _rg17[u] + _ld17[u] + 1e-9)) for u in _rg17}
    _kfit = min(len(_ks), sum(_fit.values()))
    _k = min(_kfit, CFG["r22_h17_folds"])   # v17-H1 R22(결과 전 고정): 12B 이상은 fold 3 (들어가는 것이 3보다 적으면 그만큼)
    H3["h17"]["k_rule"] = dict(avail_h=_avail_h, k_fit=_kfit, r22_cap=CFG["r22_h17_folds"], reserve_next_h=_rsv17, s_per_row={str(u): v for u, v in _rg17.items()}, fit={str(u): v for u, v in _fit.items()}, k=_k, min_folds=CFG["h17_min_folds"])
    if len(_rg17) == len(h17_units):
        _pl5 = {u: _ks[u::_nU] for u in h17_units}
        H3["h17"]["rerun_est_h"] = {str(N): float(max(len(_pl5[u]) * N * _rg17[u] for u in h17_units) / 3600) for N in (4000, 6000)}
        _pl3 = {u: _ks[:CFG["r22_h17_folds"]][u::_nU] for u in h17_units}   # v17-H1: 숨은 test에서 실제로 돌 fold 3개 예상
        H3["h17"]["rerun_est_h_r22"] = {str(N): float(max(len(_pl3[u]) * (N * _rg17[u] + _ld17[u]) for u in h17_units) / 3600) for N in (4000, 6000)}
    h17_use = _ok17 and _k >= CFG["h17_min_folds"]
    _ks_use = _ks[:_k]
    h17_plan = {u: _ks_use[u::_nU] for u in h17_units if _ks_use[u::_nU]}
    H3["h17"]["plan"] = {str(u): v for u, v in h17_plan.items()}
    print(f"[V17] 14B(V17H1) 일치·넘침 기준(일치 ≥ {CFG['h3s_fp16_min_agree']}, 비정상 0) → {'통과' if _ok17 else '못 미침'} | 남은 시간 {_avail_h:.2f}시간, 단위별 들어가는 fold {_fit} → "
          f"fold 수 k = {_k} (최소 {CFG['h17_min_folds']}) → {'14B(V17H1) 씀, fold ' + str(_ks_use) if h17_use else '14B(V17H1) 안 씀'} | 숨은 test 14B(V17H1) fold 5개 예상 {H3['h17'].get('rerun_est_h')}", flush=True)
    if h17_use:
        _errs17 = {}
        _th = [threading.Thread(target=h17_worker, args=(u, h17_units[u], h17_plan[u], _errs17), name=f"h17_unit{u}") for u in h17_plan]
        for t in _th:
            t.start()
        for t in _th:
            t.join()
        if _errs17:
            for u, (e, tb) in _errs17.items():
                H3["notes"].append(f"V17 14B(V17H1) 단위 {u} 스레드 실패: {type(e).__name__}: {str(e)[:200]}")
                print(f"[V17] 단위 {u} 14B(V17H1) 스레드 추적:\n{tb}", flush=True)
            _oku = [u for u in h17_plan if u not in _errs17]
            _left = [k for u in _errs17 for k in h17_plan[u] if k not in H17_TESTS and not any(s_["fold"] == k for s_ in H3["h17"]["skipped"])]
            if _oku:
                H3["notes"].append(f"V17 14B(V17H1) 이어 돌림: 실패한 단위의 fold {_left}를 단위 {_oku[0]}에서 차례로")
                print(f"[V17] {H3['notes'][-1]}", flush=True)
                h17_set_device(h17_units[_oku[0]])
                for k in _left:
                    if (time.time() - T0) / 3600 + np.mean([f["fold_s"] for f in H3["h17"]["folds"]]) / 3600 > CFG["h3s_budget_h"] - CFG["h17_rest_h"]:
                        H3["h17"]["skipped"].append(dict(fold=k, unit=_oku[0], rescue=True))
                        continue
                    tst, rec = h17_job(_oku[0], h17_units[_oku[0]], k)
                    rec["rescued_from"] = [u for u in _errs17 if k in h17_plan[u]][0]
                    H17_TESTS[k] = tst
                    H3["h17"]["folds"].append(rec)
            else:
                H3["notes"].append(f"V17 14B(V17H1) 모든 단위 실패: 끝낸 fold {sorted(H17_TESTS)}만 씀")
                print(f"[V17] {H3['notes'][-1]}", flush=True)
        for rec in H3["h17"]["folds"]:   # test 로짓·은닉 상태에 비정상이 있는 fold는 뺌
            if rec["zero_rows"] > 0 or rec["h_nonfinite"] != 0:
                H17_TESTS.pop(rec["fold"], None)
                H3["h17"]["dropped"].append(dict(fold=rec["fold"], zero_rows=rec["zero_rows"], h_nonfinite=rec["h_nonfinite"]))
                H3["notes"].append(f"V17 14B(V17H1) fold {rec['fold']} 뺌: test 비정상 로짓 {rec['zero_rows']}행, 은닉 NaN·inf {rec['h_nonfinite']}")
                print(f"[V17] {H3['notes'][-1]}", flush=True)
        assert H17_TESTS, "쓸 수 있는 14B(V17H1) fold 모델이 없습니다."
except Exception as e:  # noqa: BLE001
    h17_use = False
    H3["notes"].append(f"V17 14B(V17H1) 쓰지 못함 → 14B(V17H1) 없이 그때 구성: {type(e).__name__}: {str(e)[:200]}")
    print(f"[V17] {H3['notes'][-1]}", flush=True)
H3["h17"].update(tok=H17_TOK.get("rec"), batch=dict(H17_BATCH))
if H17_BATCH:
    _bt = list(H17_BATCH.values())
    print(f"[V17] 14B(V17H1) 배치: 예측 {len(_bt)}번, 배치 {sum(b['batches'] for b in _bt)}개, 예산 쪼갬 {sum(b['split_budget'] for b in _bt)}번, OOM 쪼갬 {sum(b['split_oom'] for b in _bt)}번, "
          f"최대 {max(b['max_rows'] for b in _bt)}행·{max(b['max_tokens'] for b in _bt)}토큰 (예산 {_c17['tok_budget']})", flush=True)
if "k_rule" in H3["h17"] and H3["h17"]["k_rule"]["s_per_row"]:
    H3["h17"]["k_rule"]["h2_s_per_row"] = _c17["h2_s_per_row"]   # H2 1차 실측(fp16 두 장, 배치 16) 비교용 기록
if h17_units is not None:
    for d in devs:
        if d.type == "cuda":
            H3["h17"].setdefault("peak_alloc_gib", {})[str(d)] = torch.cuda.max_memory_allocated(d) / 2**30
    h3s_free(h17_units)
    del h17_units
if torch.cuda.is_available():
    torch.cuda.set_device(device)
if h17_use:
    _done17 = sorted(H17_TESTS)
    h17_test = np.mean([H17_TESTS[k] for k in _done17], axis=0).astype(np.float32).astype(np.float64)
    h17_oof = _h17_raw
    _ct = H3["pick"]["cfg"] + "_h17"
    _cc = CFG["h3s_cfgs"][_ct]
    CFG.update(h3s_mix=_cc["mix"], b3_x_T=_cc["T_full"], h3s_expect=_cc["expect"])
    H3["pick"].update(cfg=_ct, desc=_cc["desc"])
    H3["h17"].update(used=True, folds_done=_done17)
    np.savez(WORK_DIR / "h7_h17_test_logits.npz", h17_test=h17_test, h17_folds=np.stack([H17_TESTS[k] for k in _done17]), fold_k=np.array(_done17),
             ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    print(f"[V17] 14B(V17H1) 판독기 test = fold 평균: 끝낸 fold {_done17}, 건너뜀 {len(H3['h17']['skipped'])}개, 뺌 {H3['h17']['dropped']} | NaN {int((~np.isfinite(h17_test)).sum())} | "
          f"구성 {_ct} = {_cc['desc']} | X T {_cc['T_full']} | {elapsed()}", flush=True)
else:
    print(f"[V17] 14B(V17H1) 안 씀: 구성 {H3['pick']['cfg']} = {H3['pick']['desc']} 그대로 | {elapsed()}", flush=True)
h3k_mark("h17")
h3k_save()
