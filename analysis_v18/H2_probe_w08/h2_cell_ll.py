# v18-H2: H5(Llama-3.1-8B base 앞 24층 L24A-Llama) 판독기 test 추론 (학습 없음. OOF는 PC 3060이 nf4·bf16으로 저장한 파일). H9 단계가 모델을 내린 뒤 GPU마다 nf4 몸통을 올립니다.
# 몸통: 우리 비공개 데이터셋 ntl-llama31-8b-base(Meta 공식 meta-llama/Llama-3.1-8B base revision d04e592b, Built with Llama, LICENSE 동봉, 바이트 그대로, v18-K2).
# 단위 = GPU마다 하나: bitsandbytes nf4 double quant(학습과 같음), 계산 dtype은 CFG ll.modes 순서(기본 nf4-fp16 → 못 미치면 nf4-bf16). CPU 점검은 fp32(양자화 없음).
# 입력은 H5 학습(train_h5.py)과 같게: 접두 BOS 128000 + 지문(383토큰) + "\n\n" + 지문, 오른쪽 패딩 128001, 두 번째 사본만 풀링. 이 셀 전용 토큰화(전역 tokenize_all은 Qwen 접두·패딩이고 캐시 키에 토크나이저가 없음).
# 1) 단위마다 첫 fold 어댑터로 그 fold 검증 행을 계산해 H5 OOF와 1순위 일치, 비정상 로짓 행, 풀링 깊이 은닉 상태의 NaN·inf 수·최대 |h|를 잽니다.
#    모두 일치 ≥ h3s_fp16_min_agree·비정상 0이 아니면 몸통을 내리고 다음 계산 dtype으로 다시 올려 한 번 더 잽니다(H3m fp16 → bf16 길). 다 못 미치면 H5 없이.
# 2) 통과하면 시간 규칙: fold 수 k = min(5, 단위마다 남은 시간(h3s_budget_h − 경과 − ll_rest_h − 14B 몫)에 들어가는 fold 수의 합).
#    R22(결과 전 고정, v17-H3 design.md 5.2): 판독기 수를 fold 수보다 먼저 지킴. 14B 몫 = 14B fold 3개의 예상 시간(몸통 올리기·검증 + 3 x (test 행 x 초/행 + 읽기)).
#    몸통 첫 읽기(데이터셋, 약 1.2시간 추정)는 이 셀 안 경과 시간에 들어가므로 시간 규칙이 그만큼 남은 시간을 줄여 봅니다.
#    k ≥ ll_min_folds면 fold 0 … k−1 test 추론(단위마다 멈춤 규칙, 실패한 단위의 fold는 다른 단위에서 이어 돌림) → 구성 <그때 구성>_ll.
# 3) 아니면, 또는 이 단계에서 오류가 나면 H5 없이 그때 구성 그대로 갑니다(알림 기록, 멈추지 않음). test 로짓에 비정상 행이 있는 fold는 평균에서 뺍니다.
h3k_mark("ll_start")
LL_TESTS = {}
ll_oof = ll_test = None
H3["ll"] = dict(used=False, folds=[], skipped=[], dropped=[], modes=list(CFG["ll"]["modes"]), mode=None, tries=[])
_cm = CFG["ll"]
ll_units = None
LL_STATS = {}                    # 예측 tag -> 풀링 깊이 은닉 상태(풀링 토큰)의 NaN·inf 수, 최대 |h|
LL_STATS_LOCK = threading.Lock()
LL_TOK_LOCK = threading.Lock()   # LL_TOK_CACHE를 두 단위 스레드가 함께 쓰므로
LL_TOK_CACHE = {}                # 가장 최근 지문 목록 하나 (Llama 토큰)
LL_BATCH = {}                    # 예측 tag -> 배치 수·예산 쪼갬·OOM 쪼갬·최대 토큰
LL_TOKREC = {}                   # 토크나이저 점검 기록 (한 번만 만듦)


class StyleClassifierLL(nn.Module):
    """H5(train_v16h5_run.py) StyleClassifier와 같은 계산·같은 파라미터 이름(trunk·norms·head). 다른 점: 풀링 깊이 은닉 상태의 NaN·inf 수와 최대 |h|를
    stats_tag 이름으로 LL_STATS에 더합니다(fp16 넘침 점검)."""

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
        mask = pool_mask.unsqueeze(-1).float()
        pb = pool_mask.bool().unsqueeze(-1)
        feats = []
        nf = torch.zeros((), dtype=torch.long, device=dev)
        mx = torch.zeros((), dtype=torch.float32, device=dev)
        for depth, norm in zip(self.depths, self.norms):
            h = out.hidden_states[depth]
            fin = torch.isfinite(h)
            nf = nf + ((~fin) & pb).sum()
            mx = torch.maximum(mx, torch.where(fin & pb, h.abs(), torch.zeros((), dtype=h.dtype, device=h.device)).amax().float())
            pooled = (h.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(norm(pooled))
        if self.stats_tag is not None:
            with LL_STATS_LOCK:
                s_ = LL_STATS.setdefault(self.stats_tag, dict(nonfinite=0, maxabs=0.0))
                s_["nonfinite"] += int(nf)
                s_["maxabs"] = max(s_["maxabs"], float(mx))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def ll_find_base():
    """Llama-3.1-8B base 폴더 (config.json의 model_type llama). NTL_LL_BASE가 있으면 그것(로컬 점검)."""
    if os.environ.get("NTL_LL_BASE"):
        return os.environ["NTL_LL_BASE"]
    for cfg_path in sorted(glob.glob(str(INPUT_ROOT / "**/config.json"), recursive=True)):
        try:
            if json.load(open(cfg_path)).get("model_type") == "llama":
                return str(Path(cfg_path).parent)
        except (OSError, ValueError):
            continue
    return None


def ll_check_files(base_dir):
    """데이터셋 파일이 v18-K2 표(Meta 공식 rev d04e592b)와 같은지: safetensors 네 개 바이트 수, config·토크나이저 md5 (sha256은 업로드 전에 서버·PC에서 대조함)."""
    bf = _cm["base_files"]
    got = dict(sizes={f: (Path(base_dir, f).stat().st_size if Path(base_dir, f).exists() else None) for f in bf["sizes"]},
               md5={f: (hashlib.md5(Path(base_dir, f).read_bytes()).hexdigest() if Path(base_dir, f).exists() else None) for f in bf["md5"]})
    ok = got["sizes"] == bf["sizes"] and got["md5"] == bf["md5"]
    H3["ll"]["base_files"] = dict(got, ok=ok)
    print(f"[H3] H5 몸통 파일 {base_dir}: safetensors 바이트 수·config·토크나이저 md5 = 공식 표 {ok} | {got}", flush=True)
    if os.environ.get("NTL_H3K_CPU_CHECK") == "1":
        print("CPU 점검: Llama 몸통 파일 대조 assert 끔")
    else:
        assert ok, f"Llama 몸통 파일이 공식 표와 다릅니다: {got}"


def ll_tokenizer(base_dir):
    """H5 학습 토크나이저와 같은지: "\\n\\n" -> [271], "Hello world" -> [9906, 1917], id 128000 = <|begin_of_text|>, id 128001 = <|end_of_text|>, 어휘 128,256. 다르면 예외(→ H5 없이)."""
    from transformers import AutoTokenizer
    if "tok" in LL_TOKREC:
        return LL_TOKREC["tok"]
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    chk = {s: tok(s, add_special_tokens=False)["input_ids"] for s in _cm["tok_check"]}
    rec = dict(cls=type(tok).__name__, ids=chk, bos=tok.convert_ids_to_tokens(_cm["bos_id"]), pad=tok.convert_ids_to_tokens(_cm["pad_id"]), vocab=len(tok))
    rec["ok"] = (all(chk[s] == v for s, v in _cm["tok_check"].items()) and rec["bos"] == _cm["bos_tok"] and rec["pad"] == _cm["pad_tok"] and rec["vocab"] == _cm["vocab"])
    print(f"[H3] H5 토크나이저 {rec['cls']}: {chk} | id {_cm['bos_id']} {rec['bos']} / id {_cm['pad_id']} {rec['pad']} | 어휘 {rec['vocab']} → {rec['ok']}", flush=True)
    LL_TOKREC.update(rec=rec)
    assert rec["ok"], f"H5 토크나이저가 학습 때(T5b)와 다릅니다: {rec}"
    LL_TOKREC["tok"] = tok
    return tok


def ll_tokenize_all(tok, texts):
    """train_h5.py tokenize_all(echo 분기)과 같은 입력: [BOS] + 지문[:383] + sep + 지문[:383], 빈 지문은 [pad]. 풀링 시작 = 두 번째 사본."""
    texts = list(texts)
    h = hashlib.md5()
    for t in texts:
        h.update(t.encode() + b"\x00")
    key = h.hexdigest()
    with LL_TOK_LOCK:
        if key in LL_TOK_CACHE:
            return LL_TOK_CACHE[key]
        sep = tok(_cm["echo_sep"], add_special_tokens=False)["input_ids"]
        bos = [_cm["bos_id"]]
        lim = _cm["max_len"] - len(bos)
        out, starts = [], []
        for i in range(0, len(texts), 10000):
            for ids in tok(texts[i:i + 10000], add_special_tokens=False)["input_ids"]:
                ids = ids[:lim]
                ids = ids if ids else [_cm["pad_id"]]
                out.append(np.asarray(bos + ids + sep + ids, dtype=np.int32))
                starts.append(len(bos) + len(ids) + len(sep))
        res = (out, np.array(starts, dtype=int))
        LL_TOK_CACHE.clear()
        LL_TOK_CACHE[key] = res
        return res


def _ll_fwd(model, ids, mask, pool):
    return model(ids, mask, pool)


@torch.no_grad()
def ll_predict_logits(model, tok, device, texts, tag):
    """H5 예측: 길이순 bs행 배치에서 폭 x 행 수 > tok_budget이면 반으로 계속 쪼갬, 그래도 OOM이면 그 배치만 반으로 나눠 다시 함(한 행이 OOM이면 예외).
    비정상 로짓 행은 0 + BAD_LOGITS (14B 셀과 같은 식)."""
    model.eval()
    ids_list, starts = ll_tokenize_all(tok, texts)
    lengths = np.array([len(x) for x in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    st = dict(batches=0, split_budget=0, split_oom=0, max_tokens=0, max_rows=0, budget=_cm["tok_budget"], bs=_cm["bs"])
    stack = list(make_batches(lengths, _cm["bs"], False))
    while stack:
        b = stack.pop(0)
        width = int(lengths[b].max())
        if len(b) > 1 and width * len(b) > _cm["tok_budget"]:
            h = (len(b) + 1) // 2
            stack[:0] = [b[:h], b[h:]]
            st["split_budget"] += 1
            continue
        oom = None
        try:
            ids, mask, pool = collate(ids_list, starts, b, _cm["pad_id"], device)
            out[b] = _ll_fwd(model, ids, mask, pool).float().cpu().numpy()
        except torch.OutOfMemoryError as e:
            if len(b) == 1:
                raise
            oom = str(e).splitlines()[0][:160]
        ids = mask = pool = None
        if oom is not None:
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            h = (len(b) + 1) // 2
            stack[:0] = [b[:h], b[h:]]
            st["split_oom"] += 1
            msg = f"H3 H5 OOM ({tag}): {len(b)}행 x 폭 {width} 배치를 반으로 나눠 다시 | {oom}"
            print(f"[H3] {msg}", flush=True)
            with H3S_LOCK:
                H3.setdefault("notes", []).append(msg)
            continue
        st["batches"] += 1
        st["max_tokens"] = max(st["max_tokens"], width * len(b))
        st["max_rows"] = max(st["max_rows"], len(b))
    LL_BATCH[tag] = st
    bad = ~np.isfinite(out).all(1)
    BAD_LOGITS[tag] = BAD_LOGITS.get(tag, 0) + int(bad.sum())
    if bad.any():
        print(f"경고: [{tag}] 비정상 로짓 {bad.sum()}개는 0으로 대체합니다.", flush=True)
        out[bad] = 0
    return out


def ll_timed_predict(model, tok, device, texts, tag):
    """ll_predict_logits와 걸린 초(토큰화 포함, GPU 동기화 뒤)."""
    h3k_sync(device)
    t = time.time()
    out = ll_predict_logits(model, tok, device, texts, tag)
    h3k_sync(device)
    return out, time.time() - t


def ll_build(base_dir, mode, dev):
    """H5 L24A-Llama 판독기를 올립니다. mode: nf4-fp16·nf4-bf16(그 GPU 하나에 bitsandbytes nf4 double quant 몸통, 계산 dtype, device_map; H3m h3k_build nf4 분기와 같은 설정)
    / cpu(fp32, 점검). 돌려주는 값: model, tok, info, 장치."""
    import transformers
    from transformers import AutoConfig, AutoModel
    transformers.logging.set_verbosity_error()
    t0 = time.time()
    tok = ll_tokenizer(base_dir)
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(_cm["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    bnb_version = None
    if mode.startswith("nf4"):
        assert dev.type == "cuda", dev
        bnb_version = h3k_install_bnb()
        from transformers import BitsAndBytesConfig
        amp = torch.float16 if mode == "nf4-fp16" else torch.bfloat16
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=amp),
                  dtype=amp, device_map={"": dev.index if dev.index is not None else 0})
    else:
        assert mode == "cpu" and dev.type == "cpu", (mode, dev)
        amp = None
        kw.update(dtype=torch.float32)
    t1 = time.time()
    trunk, linfo = AutoModel.from_pretrained(base_dir, **kw)
    t2 = time.time()
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않음 (H5 학습과 같음)
    torch.manual_seed(CFG["seed"])
    n_lora = add_lora(trunk, tuple(_cm["lora_targets"]))
    depths = [d for d in _cm["depths"] if d <= keep]
    model = StyleClassifierLL(trunk, depths, K, amp)
    model.norms.to(dev)
    model.head.to(dev)
    model.eval()
    h3k_sync(dev)
    n4 = 0
    if mode.startswith("nf4"):
        import bitsandbytes as bnb
        n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unexpected = sorted(linfo["unexpected_keys"])
    left = [k for k in unexpected if not (k.startswith("lm_head") or (re.search(r"layers\.(\d+)\.", k) and int(re.search(r"layers\.(\d+)\.", k).group(1)) >= keep))]
    info = dict(mode=mode, device=str(dev), base=str(base_dir), model_class=type(trunk).__name__, model_type=cfg.model_type, hidden_size=cfg.hidden_size,
                layers_orig=n_orig, keep=len(trunk.layers), n_lora=n_lora, n_linear4bit=n4, bitsandbytes=bnb_version, trainable=trainable, depths=depths,
                missing=len(linfo["missing_keys"]), unexpected=len(unexpected), unexpected_kept_layers=len(left), attn=trunk.config._attn_implementation,
                emb_dtype=str(trunk.embed_tokens.weight.dtype), emb_device=str(trunk.embed_tokens.weight.device), head_device=str(model.head.weight.device),
                amp=str(amp), tok_config_s=t1 - t0, read_s=t2 - t1, total_s=time.time() - t0,
                gpu_alloc_gib=torch.cuda.memory_allocated(dev) / 2**30 if dev.type == "cuda" else None)
    print(f"[H3] H5 판독기 올림 ({mode}, {dev}): {info['model_class']} hidden {info['hidden_size']} / 원래 {n_orig}층 / 남긴 층 {info['keep']} / LoRA 층 {n_lora} / "
          f"Linear4bit {n4} / 학습 파라미터 {trainable:,} / 깊이 {depths} / 누락 키 {info['missing']} / 남는 키 {info['unexpected']} (남긴 층 것 {len(left)}) | 임베딩 {info['emb_device']} {info['emb_dtype']} | "
          f"autocast {amp} | 읽기 {info['read_s']:.1f}초, 합 {info['total_s']:.1f}초" + (f" | GPU 할당 {info['gpu_alloc_gib']:.2f}GiB" if info["gpu_alloc_gib"] is not None else ""), flush=True)
    assert info["missing"] == 0 and not left, f"몸통 읽기: 누락 키 {info['missing']}, 남긴 층의 남는 키 {left[:3]}"
    if os.environ.get("NTL_H3K_CPU_CHECK") == "1":
        print("CPU 점검: Llama 구조 assert 끔")
    else:
        assert (info["model_type"] == _cm["model_type"] and info["hidden_size"] == _cm["hidden"] and n_orig == _cm["layers_orig"] and info["keep"] == _cm["keep_layers"]
                and n_lora == _cm["n_lora"] and trainable == _cm["trainable"] and info["model_class"] == "LlamaModel"), f"H5 L24A-Llama 구조가 아닙니다: {info}"
        if mode.startswith("nf4"):
            assert n4 == _cm["n_linear4bit"], f"Linear4bit {n4} != {_cm['n_linear4bit']}"
    return model, tok, info, dev


def ll_load_adapter(model, path, fold):
    """H5 fold 어댑터를 얹습니다. 라벨 순서·구조(L24A-Llama)·입력 방식(BOS 128000·패딩 128001·echo)이 맞고 학습 파라미터 키 집합이 모델과 같아야 합니다(어긋나면 예외)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["labels"]) == LABELS, f"{path}의 라벨 순서가 노트북 LABELS와 다릅니다."
    for key in _cm["adapter_cfg_keys"]:
        assert ckpt["cfg"].get(key) == _cm[key], f"{path}의 {key}={ckpt['cfg'].get(key)!r}가 H5 설정 {_cm[key]!r}와 다릅니다."
    assert int(ckpt["seed"]) == int(_cm["seed"]) and int(ckpt["fold"]) == int(fold), f"{path}의 seed {ckpt['seed']}·fold {ckpt['fold']} != {_cm['seed']}·{fold}"
    w_, g_ = {n for n, p in model.named_parameters() if p.requires_grad}, set(ckpt["state"])
    assert w_ == g_, f"{path}의 학습 파라미터 키가 모델과 다릅니다: 없는 것 {len(w_ - g_)}, 남는 것 {len(g_ - w_)}"
    r_ = model.load_state_dict(ckpt["state"], strict=False)
    assert not r_.unexpected_keys, r_.unexpected_keys
    model.eval()


def ll_job(u, unit, k, rows=None):
    """단위 u의 모델에 fold k 어댑터를 얹어 test 로짓을 냅니다. rows를 주면 test 대신 그 train 행(검증 행)을 계산해 H5 OOF와 비교한 기록을 냅니다."""
    model, tok, _, dev = unit
    p = ll_paths[k]
    md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
    h3k_sync(dev)
    t0 = time.time()
    ll_load_adapter(model, p, fold=k)
    rec = dict(fold=k, unit=u, device=str(dev), file=str(p), md5=md5, load_s=time.time() - t0)
    if rows is not None:
        tag = f"ll_re_fold{k}"
        model.stats_tag = tag
        re_, s = ll_timed_predict(model, tok, dev, train.text.values[rows], tag)
        model.stats_tag = None
        ref = _ll_raw[rows]
        st = LL_STATS.get(tag, {})
        rec.update(re_rows=int(len(rows)), re_s=s, re_ba=float(balanced_accuracy_score(y[rows], re_.argmax(1))), re_ba_bf16=float(balanced_accuracy_score(y[rows], ref.argmax(1))),
                   re_top1_agree=float((re_.argmax(1) == ref.argmax(1)).mean()), re_n_diff=int((re_.argmax(1) != ref.argmax(1)).sum()),
                   re_maxdiff=float(np.abs(re_ - ref).max()), re_meandiff=float(np.abs(re_ - ref).mean()), re_zero_rows=int(BAD_LOGITS.get(tag, 0)),
                   re_h_nonfinite=int(st.get("nonfinite", -1)), re_h_maxabs=float(st.get("maxabs", float("nan"))))
        return None, rec
    tag = f"ll_test_fold{k}"
    model.stats_tag = tag
    tst, test_s = ll_timed_predict(model, tok, dev, test.text.values, tag)
    model.stats_tag = None
    assert tst.shape == (len(test), K)
    st = LL_STATS.get(tag, {})
    rec.update(test_rows=len(test), test_s=test_s, zero_rows=int(BAD_LOGITS.get(tag, 0)), h_nonfinite=int(st.get("nonfinite", -1)), h_maxabs=float(st.get("maxabs", float("nan"))),
               fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
    print(f"[H3] 단위 {u} ({dev}) H5 fold {k}: {Path(p).name} md5 {md5} 읽기 {rec['load_s']:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
          f"({test_s / max(len(test), 1):.4f}초/행) | 0으로 바꾼 행 {rec['zero_rows']} | 은닉 NaN·inf {rec['h_nonfinite']} 최대 |h| {rec['h_maxabs']:.4g} | "
          f"모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    return tst, rec


def ll_set_device(unit):
    if unit[3].type == "cuda":
        torch.cuda.set_device(unit[3])


def ll_check_worker(u, unit, k, res):
    try:
        ll_set_device(unit)
        res[u] = ll_job(u, unit, k, rows=np.where(_ll_fold == k)[0])[1]
    except BaseException as e:  # noqa: BLE001
        res[u] = dict(fold=k, error=f"{type(e).__name__}: {str(e)[:300]}")


def ll_worker(u, unit, ks, errs):
    try:
        ll_set_device(unit)
        for j, k in enumerate(ks):
            el_h = (time.time() - T0) / 3600
            mine = [f["fold_s"] for f in H3["ll"]["folds"] if f["unit"] == u]
            avg_h = float(np.mean(mine)) / 3600 if mine else 0.0
            if j > 0 and el_h + avg_h > LL_LIMIT_H:
                with H3S_LOCK:
                    H3["ll"]["skipped"].append(dict(fold=k, unit=u, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[H3] SKIP 단위 {u} H5 fold {k}: 경과 {el_h:.2f}시간 + 이 단위의 H5 모델 평균 {avg_h:.2f}시간 > {LL_LIMIT_H:.2f}시간 (14B 몫 뺀 값)", flush=True)
                continue
            tst, rec = ll_job(u, unit, k)
            with H3S_LOCK:
                LL_TESTS[k] = tst
                H3["ll"]["folds"].append(rec)
            h3k_save()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errs[u] = (e, traceback.format_exc()[-1500:])
        print(f"[H3] 단위 {u} H5 스레드 예외: {type(e).__name__}: {str(e)[:300]}", flush=True)


ll_use = False
try:
    ll_paths = {k: find_optional(_cm["file"].format(k=k)) for k in CFG["h3k_folds"]}
    assert all(p is not None for p in ll_paths.values()), f"H5 fold 어댑터가 입력에 없습니다: {ll_paths}"
    _pm = find_optional(_cm["oof_file"])
    assert _pm is not None, f"{_cm['oof_file']}가 입력에 없습니다."
    _zm = np.load(_pm)
    assert (_zm["ids"].astype(str) == train.id.astype(str).values).all() and (_zm["y"] == y).all(), "H5 OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in _zm["labels"]] == LABELS, "H5 OOF의 라벨 순서가 노트북 LABELS와 다릅니다."
    _ll_raw = _zm["oof"].astype(np.float64)  # ntl_eval.py가 판독기 로짓을 float64로 읽으므로 같은 값이 나오게
    assert _ll_raw.shape == (len(train), K) and np.isfinite(_ll_raw).all()
    _ll_fold = _zm["fold"].astype(int)
    assert (_ll_fold == _fold_pc).all(), "H5 OOF의 fold가 H3m OOF의 fold와 다릅니다."
    H3["ll"]["oof"] = dict(file=_pm.name, md5=hashlib.md5(_pm.read_bytes()).hexdigest(), ba=float(balanced_accuracy_score(y, _ll_raw.argmax(1))))
    print(f"[H3] H5 OOF {_pm.name} md5 {H3['ll']['oof']['md5']} | 단독 OOF BA {H3['ll']['oof']['ba']:.4f}", flush=True)
    base_dir_ll = ll_find_base()
    assert base_dir_ll is not None, "Llama-3.1-8B 베이스 입력(config.json model_type llama)이 없습니다."
    ll_check_files(base_dir_ll)
    _modes = list(_cm["modes"]) if devs[0].type == "cuda" else list(_cm.get("cpu_modes", ["cpu"]))   # v18-H2: 계산 dtype 차례 (CPU 점검은 cpu)
    _ks = list(CFG["h3k_folds"])
    _nU = len(devs)
    H3["ll"]["units"] = [[str(d)] for d in devs]
    for _ti, _modem in enumerate(_modes):
        ll_units = {}
        for u, d in enumerate(devs):
            if d.type == "cuda":
                torch.cuda.set_device(d)
                torch.cuda.reset_peak_memory_stats(d)
            ll_units[u] = ll_build(base_dir_ll, _modem, d)
            H3.setdefault("build", {})[f"{u}_ll_{_modem}" + (f"_t{_ti}" if _ti else "")] = ll_units[u][2]
        if devs[0].type == "cuda":
            torch.cuda.set_device(devs[0])
        h3k_mark("ll_ready" if _ti == 0 else f"ll_ready{_ti}")
        _resm = {}
        _th = [threading.Thread(target=ll_check_worker, args=(u, ll_units[u], _ks[u], _resm), name=f"ll_chk{u}") for u in ll_units]
        for t in _th:
            t.start()
        for t in _th:
            t.join()
        H3["ll"]["check"] = {str(u): v for u, v in _resm.items()}
        for u, v in sorted(_resm.items()):
            print(f"[H3] H5 검증 ({_modem}): 단위 {u} fold {v['fold']} " + (f"오류 {v['error']}" if "error" in v else
                  f"{v['re_rows']}행 {v['re_s']:.1f}초 ({v['re_s'] / v['re_rows']:.4f}초/행) BA {v['re_ba']:.4f} (PC nf4·bf16 OOF {v['re_ba_bf16']:.4f}) | 1순위 일치 {v['re_top1_agree']:.4f} "
                  f"(다른 행 {v['re_n_diff']}), 로짓 최대 차이 {v['re_maxdiff']:.4g}, 0으로 바꾼 행 {v['re_zero_rows']} | 은닉 상태 NaN·inf {v['re_h_nonfinite']}, 최대 |h| {v['re_h_maxabs']:.4g}"), flush=True)
        _okm = len(_resm) == len(ll_units) and all("error" not in v and v["re_top1_agree"] >= CFG["h3s_fp16_min_agree"] and v["re_zero_rows"] == 0 and v["re_h_nonfinite"] == 0
                                                   for v in _resm.values())
        H3["ll"]["tries"].append(dict(mode=_modem, ok=bool(_okm), check=dict(H3["ll"]["check"])))
        H3["ll"]["mode"] = _modem
        if _okm or _ti == len(_modes) - 1:
            break
        H3["notes"].append(f"H3 H5 계산 {_modem} 검증 못 미침 → {_modes[_ti + 1]}로 다시 올림")
        print(f"[H3] {H3['notes'][-1]}", flush=True)
        h3s_free(ll_units)
        ll_units = None
    _rgm = {u: v["re_s"] / v["re_rows"] for u, v in _resm.items() if "error" not in v}
    _ldm = {u: v["load_s"] for u, v in _resm.items() if "error" not in v}
    _res14_h = (CFG["r22_h14_fixed_s"] + CFG["r22_h14_folds"] * (len(test) * CFG["r22_h14_s_per_row"] + CFG["r22_h14_load_s"])) / 3600   # R22: 14B fold 3개 몫
    LL_LIMIT_H = CFG["h3s_budget_h"] - CFG["ll_rest_h"] - _res14_h   # H5 fold를 이 시각(시간)까지만 (단위 멈춤·이어 돌림 규칙도 같은 값)
    _avail_m = LL_LIMIT_H - (time.time() - T0) / 3600
    _fitm = {u: int(max(0.0, _avail_m) * 3600 // (len(test) * _rgm[u] + _ldm[u] + 1e-9)) for u in _rgm}
    _km = min(len(_ks), sum(_fitm.values()))
    H3["ll"]["k_rule"] = dict(avail_h=_avail_m, reserve14_h=_res14_h, s_per_row={str(u): v for u, v in _rgm.items()}, fit={str(u): v for u, v in _fitm.items()}, k=_km, min_folds=CFG["ll_min_folds"],
                              design_s_per_row=_cm["design_s_per_row"])
    if len(_rgm) == len(ll_units):
        _pl5 = {u: _ks[u::_nU] for u in ll_units}
        H3["ll"]["rerun_est_h"] = {str(N): float(max(len(_pl5[u]) * N * _rgm[u] for u in ll_units) / 3600) for N in (4000, 6000)}
    ll_use = _okm and _km >= CFG["ll_min_folds"]
    _ks_use = _ks[:_km]
    ll_plan = {u: _ks_use[u::_nU] for u in ll_units if _ks_use[u::_nU]}
    H3["ll"]["plan"] = {str(u): v for u, v in ll_plan.items()}
    print(f"[H3] H5 일치·넘침 기준(일치 ≥ {CFG['h3s_fp16_min_agree']}, 비정상 0) → {'통과' if _okm else '못 미침'} | 남은 시간 {_avail_m:.2f}시간(14B fold {CFG['r22_h14_folds']}개 몫 {_res14_h:.2f}시간 뺌, R22), 단위별 들어가는 fold {_fitm} → "
          f"fold 수 k = {_km} (최소 {CFG['ll_min_folds']}) → {'H5 씀, fold ' + str(_ks_use) if ll_use else 'H5 안 씀'} | 숨은 test H5 fold 5개 예상 {H3['ll'].get('rerun_est_h')}", flush=True)
    if ll_use:
        _errsm = {}
        _th = [threading.Thread(target=ll_worker, args=(u, ll_units[u], ll_plan[u], _errsm), name=f"ll_unit{u}") for u in ll_plan]
        for t in _th:
            t.start()
        for t in _th:
            t.join()
        if _errsm:
            for u, (e, tb) in _errsm.items():
                H3["notes"].append(f"H3 H5 단위 {u} 스레드 실패: {type(e).__name__}: {str(e)[:200]}")
                print(f"[H3] 단위 {u} H5 스레드 추적:\n{tb}", flush=True)
            _oku = [u for u in ll_plan if u not in _errsm]
            _left = [k for u in _errsm for k in ll_plan[u] if k not in LL_TESTS and not any(s_["fold"] == k for s_ in H3["ll"]["skipped"])]
            if _oku:
                H3["notes"].append(f"H3 H5 이어 돌림: 실패한 단위의 fold {_left}를 단위 {_oku[0]}에서 차례로")
                print(f"[H3] {H3['notes'][-1]}", flush=True)
                ll_set_device(ll_units[_oku[0]])
                for k in _left:
                    if (time.time() - T0) / 3600 + np.mean([f["fold_s"] for f in H3["ll"]["folds"]]) / 3600 > LL_LIMIT_H:
                        H3["ll"]["skipped"].append(dict(fold=k, unit=_oku[0], rescue=True))
                        continue
                    tst, rec = ll_job(_oku[0], ll_units[_oku[0]], k)
                    rec["rescued_from"] = [u for u in _errsm if k in ll_plan[u]][0]
                    LL_TESTS[k] = tst
                    H3["ll"]["folds"].append(rec)
            else:
                H3["notes"].append(f"H3 H5 모든 단위 실패: 끝낸 fold {sorted(LL_TESTS)}만 씀")
                print(f"[H3] {H3['notes'][-1]}", flush=True)
        for rec in H3["ll"]["folds"]:   # test 로짓·은닉 상태에 비정상이 있는 fold는 뺌
            if rec["zero_rows"] > 0 or rec["h_nonfinite"] != 0:
                LL_TESTS.pop(rec["fold"], None)
                H3["ll"]["dropped"].append(dict(fold=rec["fold"], zero_rows=rec["zero_rows"], h_nonfinite=rec["h_nonfinite"]))
                H3["notes"].append(f"H3 H5 fold {rec['fold']} 뺌: test 비정상 로짓 {rec['zero_rows']}행, 은닉 NaN·inf {rec['h_nonfinite']}")
                print(f"[H3] {H3['notes'][-1]}", flush=True)
        assert LL_TESTS, "쓸 수 있는 H5 fold 모델이 없습니다."
except Exception as e:  # noqa: BLE001
    ll_use = False
    H3["notes"].append(f"H3 H5 쓰지 못함 → H5 없이 그때 구성: {type(e).__name__}: {str(e)[:200]}")
    print(f"[H3] {H3['notes'][-1]}", flush=True)
H3["ll"].update(tok=LL_TOKREC.get("rec"), batch=dict(LL_BATCH))
if LL_BATCH:
    _bt = list(LL_BATCH.values())
    print(f"[H3] H5 배치: 예측 {len(_bt)}번, 배치 {sum(b['batches'] for b in _bt)}개, 예산 쪼갬 {sum(b['split_budget'] for b in _bt)}번, OOM 쪼갬 {sum(b['split_oom'] for b in _bt)}번, "
          f"최대 {max(b['max_rows'] for b in _bt)}행·{max(b['max_tokens'] for b in _bt)}토큰 (예산 {_cm['tok_budget']})", flush=True)
if ll_units is not None:
    for d in devs:
        if d.type == "cuda":
            H3["ll"].setdefault("peak_alloc_gib", {})[str(d)] = torch.cuda.max_memory_allocated(d) / 2**30
    h3s_free(ll_units)
    del ll_units
LL_TOK_CACHE.clear()
if torch.cuda.is_available():
    torch.cuda.set_device(device)
if ll_use:
    _donem = sorted(LL_TESTS)
    ll_test = np.mean([LL_TESTS[k] for k in _donem], axis=0).astype(np.float32).astype(np.float64)
    ll_oof = _ll_raw
    _ct = H3["pick"]["cfg"] + "_ll"
    _cc = CFG["h3s_cfgs"][_ct]
    CFG.update(h3s_mix=_cc["mix"], b3_x_T=_cc["T_full"], h3s_expect=_cc["expect"])
    H3["pick"].update(cfg=_ct, desc=_cc["desc"])
    H3["ll"].update(used=True, folds_done=_donem)
    np.savez(WORK_DIR / "h2_ll_test_logits.npz", ll_test=ll_test, ll_folds=np.stack([LL_TESTS[k] for k in _donem]), fold_k=np.array(_donem),
             ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    print(f"[H3] H5 판독기 test = fold 평균: 끝낸 fold {_donem}, 건너뜀 {len(H3['ll']['skipped'])}개, 뺌 {H3['ll']['dropped']} | NaN {int((~np.isfinite(ll_test)).sum())} | "
          f"구성 {_ct} = {_cc['desc']} | X T {_cc['T_full']} | {elapsed()}", flush=True)
else:
    print(f"[H3] H5 안 씀: 구성 {H3['pick']['cfg']} = {H3['pick']['desc']} 그대로 | {elapsed()}", flush=True)
h3k_mark("ll")
h3k_save()
