"""재는 일 v15-R5 커널 만들기: v15 커널(v14-H41) 복사본의 LoRA 자리를 Qwen3-8B-Base 앞 18층 + v12-H6 fold 어댑터 5개로 바꾸고 시간을 잽니다.

바탕: analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb (읽기만, 고치지 않음. 끝에서 md5 확인).
바꾸는 것 (design.md 2·3장):
1. 셀 0 머리말 (마크다운)
2. 셀 8 CFG: base_preference 8B만, lora_pool_mode "sample"(v12-H6 어댑터가 저장한 값), R5 설정 키, 기록 도우미(R5, r5_mark, r5_save)
3. 셀 10: 대리 행 계산 시간을 R5["proxy_s"]에 적음 (계산은 그대로)
4. 셀 16 끝: 구간 표시
5. 셀 18: 8B config 확인, 모델 올리기 시간, 추론 배치 r5_pred_bs, fold 파일 이름, 라벨 순서 assert,
   cv_from_saved(fold마다 시간·저장 조각 비교·멈춤 규칙), 가장 긴 배치 탐침, nf4 부 측정
6. 셀 19: 전체를 R5 판으로 (fold 어댑터가 없으면 학습하지 않고 실패, full 모델 없음, r5_test_logits.npz, nf4 부 측정)
7. 셀 22 끝: 대리 로짓 저장(r5_proxy_logits.npz, lora_full 없음), 구간 표시
8. 셀 34 끝: 시간 표, 재실행 예상 T(k, N), r5_timing.json, 끝 표시 "== R5 DONE =="
n-gram(셀 16 본문), DeBERTa(셀 21), 블렌드·게이트·G2·Sinkhorn·제출(셀 24 ~ 34 본문)은 그대로입니다.

사용: .venv/bin/python -I analysis_v15/R5_8b_kernel_time/make_r5_kernel.py > analysis_v15/R5_8b_kernel_time/logs/make_r5_kernel.log
  -> analysis_v15/R5_8b_kernel_time/kernel/ntl-v15r5-8b-time.ipynb, kernel/kernel-metadata.json
"""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = ROOT / "analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb"
META_SRC = ROOT / "analysis_v14/H41_test_folds/kernel/kernel-metadata.json"
KERNEL = HERE / "kernel/ntl-v15r5-8b-time.ipynb"
META = HERE / "kernel/kernel-metadata.json"
KID = "blkbeansoymilk/ntl-v15r5-8b-time"
ADAPTER_KERNEL = "blkbeansoymilk/ntl-v12h6-8b-stage2"  # 우리 비공개 커널(v12-H6 Stage 2)의 출력: fold 어댑터 5개와 OOF 조각
BASE_MODEL = "qwen-lm/qwen-3/Transformers/8b-base/1"  # Qwen 공식 원본 (expq 허용 목록)

src_bytes = SRC.read_bytes()
src = json.loads(src_bytes)
nb = json.loads(json.dumps(src))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new):
    s = get(i)
    assert s.count(old) == 1, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert len(cells) == 36
assert get(0).startswith("> **v14-H41 · v11 + LoRA test 로짓 출처를")
assert get(8).startswith("import gc, glob, json")
assert get(10).startswith("COMP = locate_competition_dir()")
assert get(16).startswith("FUNCTION_WORDS = set(")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
assert get(22).startswith("deb_oof, deb_test = None, None")
assert get(34).startswith("submission = pd.DataFrame(")

# ---------------------------------------------------------------- 1. 셀 0
put(0, "> **재는 일 v15-R5 · v15 커널(v14-H41) 복사본의 LoRA 자리를 Qwen3-8B-Base 앞 18층 + v12-H6 fold 어댑터 5개로 바꿔 "
    "T4 시간을 잽니다. 제출하지 않습니다.**\n>\n"
    "> 만든 스크립트: `analysis_v15/R5_8b_kernel_time/make_r5_kernel.py`. 설계: `analysis_v15/R5_8b_kernel_time/design.md`.\n>\n> ---\n>\n" + get(0))

# ---------------------------------------------------------------- 2. 셀 8
sub(8, '    base_preference=["4b-base", "8b-base", "1.7b-base", "0.6b-base"],\n',
    '    base_preference=["8b-base"],  # v15-R5: Qwen3-8B-Base만 (build_classifier가 hidden 4096, 36층인지 확인)\n')
sub(8, '    lora_pool_mode="full",       # v9:',
    '    lora_pool_mode="sample",     # v15-R5: v12-H6 어댑터가 저장한 값(load_lora가 비교). 이 커널은 Stage 1을 돌리지 않음. v9:')
sub(8, "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n)\n",
    "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n"
    "    # v15-R5: 시간 재기\n"
    "    r5_pred_bs=16,               # 8B 추론 배치 (v15 4B는 32, H3m predict_batch_size 16)\n"
    "    r5_stop_h=2.5,               # 이 시각을 넘길 것 같으면 남은 fold를 건너뜀. 이 실행은 2.5(GPU 승인 3시간), H3m 커널은 8.0\n"
    "    r5_test_rows=[4000, 6000],   # 재실행 예상에 넣을 숨은 test 행 수 (첫 값이 해석용, 나머지는 민감도)\n"
    "    r5_limit_h=8.0,              # 해석 기준: 예상 커널 전체가 이 시간 안인가\n"
    "    r5_longest_bs=[16, 32],      # 가장 긴 배치 탐침의 행 수\n"
    "    r5_nf4=True,                 # 부 측정: nf4 4비트 몸통 (H3m의 정밀도)\n"
    "    r5_nf4_quant=True,           # False면 양자화 없이 부 측정 코드만 돌림 (CPU 점검용)\n"
    "    r5_nf4_rows=480,             # 부 측정에 쓸 행 수 (대리 행에서 고르게)\n"
    ")\n")
sub(8, 'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n',
    'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n'
    '\n# v15-R5: 시간 기록. marks = 노트북 시작부터 구간 끝까지의 초\n'
    'R5 = dict(marks={}, proxy_s={}, folds=[], skipped=[])\n'
    '\n\n'
    'def r5_mark(name):\n'
    '    R5["marks"][name] = round(time.time() - T0, 1)\n'
    '    print(f"[R5] 구간 끝 {name}: {R5[\'marks\'][name]:.0f}초 ({(time.time() - T0) / 60:.1f}분)", flush=True)\n'
    '\n\n'
    'def r5_save():\n'
    '    with open(WORK_DIR / "r5_timing.json", "w", encoding="utf-8") as f:\n'
    '        json.dump(R5, f, ensure_ascii=False, indent=1, default=float)\n')

# ---------------------------------------------------------------- 3. 셀 10
sub(10, '        print(f"H41 대리 {key}: {out.shape} ({time.time() - _t:.0f}초)")\n',
    '        R5["proxy_s"].setdefault(key, []).append(round(time.time() - _t, 2))  # v15-R5\n'
    '        print(f"H41 대리 {key}: {out.shape} ({time.time() - _t:.0f}초)")\n')

# ---------------------------------------------------------------- 4. 셀 16
put(16, get(16).rstrip("\n") + '\nr5_mark("ngram")  # v15-R5\n')

# ---------------------------------------------------------------- 5. 셀 18
sub(18, '    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")\n',
    '    _t0 = time.time()  # v15-R5: 모델 올리기 시간 (M1)\n'
    '    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")\n')
sub(18, '    mc = AutoConfig.from_pretrained(base_dir)\n    keep = min(CFG["keep_layers"], mc.num_hidden_layers)\n',
    '    mc = AutoConfig.from_pretrained(base_dir)\n'
    '    r5_check_backbone(mc)  # v15-R5: 8B인지 확인 (v12-H6과 같은 확인)\n'
    '    n_layers_orig = mc.num_hidden_layers\n'
    '    keep = min(CFG["keep_layers"], mc.num_hidden_layers)\n')
sub(18, '    trunk = AutoModel.from_pretrained(base_dir, config=mc, dtype=weights)\n',
    '    _t1 = time.time()\n'
    '    trunk = AutoModel.from_pretrained(base_dir, config=mc, dtype=weights)\n'
    '    _t2 = time.time()\n')
sub(18, '    model = StyleClassifier(trunk, depths, K, amp).to(device)\n'
        '    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)\n'
        '    print(f"LoRA 층 {n_lora}개, 학습 파라미터 {trainable:,}개, 깊이 {depths}")\n',
    '    model = StyleClassifier(trunk, depths, K, amp).to(device)\n'
    '    r5_sync(device)\n'
    '    _t3 = time.time()\n'
    '    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)\n'
    '    print(f"LoRA 층 {n_lora}개, 학습 파라미터 {trainable:,}개, 깊이 {depths}")\n'
    '    R5["build"] = dict(tok_config_s=_t1 - _t0, read_s=_t2 - _t1, lora_to_device_s=_t3 - _t2, total_s=_t3 - _t0,\n'
    '                       gpu_alloc_gib=torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else None,\n'
    '                       hidden_size=mc.hidden_size, layers_orig=n_layers_orig, keep=keep, n_lora=n_lora, trainable=trainable,\n'
    '                       depths=depths, weights_dtype=str(weights), base_dir=str(base_dir))\n'
    '    print(f"[R5] T2 백본 config: hidden_size {mc.hidden_size} / num_hidden_layers {n_layers_orig} / 남긴 층 {keep} / LoRA 층 {n_lora} / "\n'
    '          f"학습 파라미터 {trainable:,} | 가중치 {weights}")\n'
    '    print(f"[R5] M1 모델 올리기 {_t3 - _t0:.1f}초 (토크나이저·config {_t1 - _t0:.1f} + 몸통 읽기 {_t2 - _t1:.1f} + LoRA·GPU로 {_t3 - _t2:.1f})"\n'
    '          + (f" | GPU 할당 {R5[\'build\'][\'gpu_alloc_gib\']:.2f}GiB" if device.type == "cuda" else ""), flush=True)\n')
sub(18, '    for batch in make_batches(lengths, CFG["batch_size"] * 2, False):\n',
    '    for batch in make_batches(lengths, CFG["r5_pred_bs"], False):  # v15-R5: 배치 16 (v15는 batch_size * 2 = 32)\n')
sub(18, '# v9: v4 가중치(ntl_lora_fold*.pt)와 섞이지 않도록 이름을 바꿈\n'
        'FOLD_FILES = [f"ntl_lora_v9_fold{k}.pt" for k in range(CFG["n_folds"])]\n'
        'FULL_FILE = "ntl_lora_v9_full.pt"\n'
        'STAGE1_FILE = "ntl_lora_v9_stage1.pt"\n'
        'STAGE1_CKPT = "ntl_lora_v9_stage1_ckpt.pt"\n'
        'LORA_OOF_FILE = "ntl_lora_v9_oof.npz"\n',
    '# v15-R5: v12-H6 Stage 2 커널(ntl-v12h6-8b-stage2)이 남긴 8B fold 어댑터와 OOF 조각. 이 커널이 쓰는 OOF 파일은 새 이름\n'
    'FOLD_FILES = [f"ntl_lora_v12h6_8b_fold{k}.pt" for k in range(CFG["n_folds"])]\n'
    'OOF_PIECE_FILES = [f"ntl_lora_v12h6_8b_oof_fold{k}.npz" for k in range(CFG["n_folds"])]\n'
    'FULL_FILE = "ntl_lora_v12h6_8b_full.pt"      # 쓰지 않음 (full 모델은 돌리지 않음)\n'
    'STAGE1_FILE = "ntl_lora_v12h6_8b_stage1.pt"  # 쓰지 않음 (학습하지 않음)\n'
    'STAGE1_CKPT = "ntl_lora_v12h6_8b_stage1_ckpt.pt"\n'
    'LORA_OOF_FILE = "ntl_lora_v15r5_8b_oof.npz"\n')
sub(18, '    ckpt = torch.load(path, map_location="cpu", weights_only=True)\n    saved_echo = ckpt["cfg"].get("echo_input", False)\n',
    '    ckpt = torch.load(path, map_location="cpu", weights_only=True)\n'
    '    assert list(ckpt["labels"]) == LABELS, f"{path}의 라벨 순서가 노트북 LABELS와 다릅니다."  # v15-R5 (C6)\n'
    '    saved_echo = ckpt["cfg"].get("echo_input", False)\n')

OLD_CV = '''def cv_from_saved(model, tok, device, paths):
    """저장된 fold 가중치로 OOF와 테스트 로짓만 계산합니다 (재학습 없음)."""
    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    for k, ((_, b), p) in enumerate(zip(cv_folds, paths)):
        load_lora(model, p)
        oof[b] = predict_logits(model, tok, device, train.text.values[b])
        tests.append(predict_logits(model, tok, device, test.text.values))
        h41_proxy("lora_folds", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41
    H41_LORA_FOLDS[:] = tests  # v14-H41: fold별 test 로짓 (h41_test_logits.npz의 lora_folds)
    return oof, np.mean(tests, axis=0)
'''
NEW_CV = '''def cv_from_saved(model, tok, device, paths):
    """저장된 fold 가중치로 OOF와 테스트 로짓만 계산합니다 (재학습 없음).
    v15-R5: fold마다 시간을 재고(M2a, M2b, M3a) v12-H6 커널이 저장한 조각과 비교합니다(C3, C4).
    fold를 시작하기 전에 '경과 + 앞 fold 평균 시간'이 r5_stop_h를 넘으면 남은 fold를 건너뛰고 그 OOF 행은 저장 조각으로 채웁니다."""
    import hashlib
    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    train_ids = train.id.astype(str).values
    for k, ((_, b), p) in enumerate(zip(cv_folds, paths)):
        piece_path = find_optional(OOF_PIECE_FILES[k])
        piece = np.load(piece_path) if piece_path is not None else None
        if piece is not None:
            assert int(piece["fold"]) == k and (piece["ids"] == train_ids[b]).all(), f"조각 {piece_path}의 행이 fold {k}와 다릅니다."
        el_h = (time.time() - T0) / 3600
        avg_h = float(np.mean([f["fold_s"] for f in R5["folds"]])) / 3600 if R5["folds"] else 0.0
        if el_h + avg_h > CFG["r5_stop_h"]:
            if piece is not None:
                oof[b] = piece["oof"]
            R5["skipped"].append(dict(fold=k, elapsed_h=el_h, avg_fold_h=avg_h, oof_filled=piece is not None))
            print(f"[R5] SKIP fold {k}: 경과 {el_h:.2f}시간 + fold 평균 {avg_h:.2f}시간 > 멈춤 {CFG['r5_stop_h']}시간. "
                  f"OOF 행은 {'저장 조각으로 채움' if piece is not None else '0으로 둠(조각 없음)'}", flush=True)
            r5_save()
            continue
        md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
        r5_sync(device)
        t0 = time.time()
        load_lora(model, p)
        r5_sync(device)
        load_s = time.time() - t0
        oof[b], oof_s = r5_timed_predict(model, tok, device, train.text.values[b])
        tst, test_s = r5_timed_predict(model, tok, device, test.text.values)
        tests.append(tst)
        proxy_s, n_px = None, len(H41_PX.get("lora_folds", []))
        h41_proxy("lora_folds", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41
        if len(H41_PX.get("lora_folds", [])) == n_px + 1:
            proxy_s = R5["proxy_s"]["lora_folds"][-1]
        r5_sync(device)
        rec = dict(fold=k, file=str(p), md5=md5, load_s=load_s, oof_rows=len(b), oof_s=oof_s, test_rows=len(test), test_s=test_s,
                   proxy_rows=len(H41_PROXY) if proxy_s is not None else 0, proxy_s=proxy_s, fold_s=time.time() - t0,
                   oof_ba=float(balanced_accuracy_score(y[b], oof[b].argmax(1))),
                   zero_rows=int((oof[b] == 0).all(1).sum()),  # predict_logits가 비정상 로짓을 0으로 바꾼 행 수
                   piece=str(piece_path) if piece is not None else None, piece_top1=None, piece_maxdiff=None,
                   piece_ba=None, test_top1_same=None, test_maxdiff=None, elapsed_min=(time.time() - T0) / 60)
        if piece is not None:
            rec.update(piece_top1=float((piece["oof"].argmax(1) == oof[b].argmax(1)).mean()),
                       piece_maxdiff=float(np.abs(piece["oof"] - oof[b]).max()),
                       piece_ba=float(balanced_accuracy_score(y[b], piece["oof"].argmax(1))))
            if piece["test"].shape == tst.shape and (piece["test_ids"] == test.id.astype(str).values).all():
                rec.update(test_top1_same=bool((piece["test"].argmax(1) == tst.argmax(1)).all()),
                           test_maxdiff=float(np.abs(piece["test"] - tst).max()))
        R5["folds"].append(rec)
        r5_save()
        print(f"[R5] fold {k}: 어댑터 {Path(p).name} md5 {md5} 읽기 {load_s:.1f}초 | 검증 {len(b)}행 {oof_s:.1f}초 "
              f"({oof_s / len(b):.4f}초/행) | test {len(test)}행 {test_s:.1f}초 | 대리 "
              + (f"{rec['proxy_rows']}행 {proxy_s:.1f}초 ({proxy_s / rec['proxy_rows']:.4f}초/행)" if proxy_s is not None else "없음")
              + f" | fold 합 {rec['fold_s']:.1f}초 | fold BA {rec['oof_ba']:.4f}"
              + (f" (저장 조각 {rec['piece_ba']:.4f}, 1순위 일치 {rec['piece_top1']:.4f}, 로짓 최대 차이 {rec['piece_maxdiff']:.3g}, "
                 f"test 1순위 같음 {rec['test_top1_same']}, test 로짓 최대 차이 "
                 f"{'-' if rec['test_maxdiff'] is None else format(rec['test_maxdiff'], '.3g')})" if piece is not None else " (저장 조각 없음)")
              + f" | {elapsed()}", flush=True)
    assert tests, "끝낸 fold가 없습니다."
    H41_LORA_FOLDS[:] = tests  # v14-H41: fold별 test 로짓 (r5_test_logits.npz의 lora_folds)
    return oof, np.mean(tests, axis=0)
'''
sub(18, OLD_CV, NEW_CV)

R5_HELPERS = '''

# ---- v15-R5: 시간·메모리 재기 도우미 ----
def r5_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def r5_check_backbone(mc):
    """읽은 백본이 Qwen3-8B-Base(hidden 4096, 36층)인지 확인합니다. CPU 점검(작은 가짜 모델)에서만 환경 변수로 끕니다."""
    if os.environ.get("NTL_R5_CPU_CHECK") == "1":
        print(f"CPU 점검: 8B config assert 끔 (hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers})")
        return
    assert mc.hidden_size == 4096 and mc.num_hidden_layers == 36, (
        f"8B가 아닙니다: hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers}")


def r5_timed_predict(model, tok, device, texts):
    """predict_logits와 걸린 초(토크나이즈 포함, GPU 동기화 뒤)."""
    r5_sync(device)
    t = time.time()
    out = predict_logits(model, tok, device, texts)
    r5_sync(device)
    return out, time.time() - t


def r5_token_stats(tok):
    """train·대리 행의 입력 길이(echo 뒤 토큰 수)와 배치 r5_pred_bs로 묶었을 때 패딩 포함 토큰 합."""
    out = {}
    for name, texts in (("train", train.text.values), ("proxy", H41_PROXY.text.values if H41_PROXY is not None else None)):
        if texts is None:
            continue
        ids_list, starts = tokenize_all(tok, texts)
        lengths = np.array([len(s) for s in ids_list])
        padded = sum(int(lengths[b].max()) * len(b) for b in make_batches(lengths, CFG["r5_pred_bs"], False))
        out[name] = dict(rows=len(lengths), mean=float(lengths.mean()), p50=float(np.median(lengths)), p95=float(np.percentile(lengths, 95)),
                         max=int(lengths.max()), sum=int(lengths.sum()), padded_sum=int(padded),
                         copy_at_max_len=int((starts >= CFG["max_len"]).sum()) if CFG["echo_input"] else None)
        print(f"[R5] 입력 길이 {name}: {len(lengths):,}행 | echo 뒤 토큰 평균 {lengths.mean():.1f} / 중앙 {np.median(lengths):.0f} / "
              f"95% {np.percentile(lengths, 95):.0f} / 최대 {lengths.max()} | 패딩 포함 합 {padded:,} (배치 {CFG['r5_pred_bs']})")
    return out


@torch.no_grad()
def r5_longest_probe(model, tok, device, batch_sizes):
    """M2c: 최대 길이(사본당 max_len, echo면 두 사본 + 구분)로 꽉 찬 가짜 배치를 3번 순전파해 최대 메모리와 배치당 초를 잽니다."""
    sep = tok(ECHO_SEP, add_special_tokens=False)["input_ids"] if CFG["echo_input"] else []
    width = CFG["max_len"] * (2 if CFG["echo_input"] else 1) + len(sep)
    start = CFG["max_len"] + len(sep) if CFG["echo_input"] else 0
    fill = tok(" the", add_special_tokens=False)["input_ids"][0]
    model.eval()
    out = []
    for bs in batch_sizes:
        r = dict(bs=bs, tokens=width, oom=False, error=None, s_per_batch=None, peak_alloc_gib=None, peak_reserved_gib=None)
        ids = mask = pool = logits = None
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            ids = torch.full((bs, width), fill, dtype=torch.long, device=device)
            mask, pool = torch.ones_like(ids), torch.zeros_like(ids)
            pool[:, start:] = 1
            ts = []
            for _ in range(3):
                r5_sync(device)
                t = time.time()
                logits = model(ids, mask, pool)
                r5_sync(device)
                ts.append(time.time() - t)
            r["s_per_batch"] = float(np.mean(ts[1:]))
            r["finite"] = bool(torch.isfinite(logits).all())
            if device.type == "cuda":
                r["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
                r["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        except torch.OutOfMemoryError as e:
            r["oom"], r["error"] = True, str(e).splitlines()[0][:200]
        ids = mask = pool = logits = None  # 메모리 부족이 난 경우에도 놓아 줌
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[R5] M2c 가장 긴 배치 {bs}행 x {width}토큰: OOM {r['oom']}"
              + (f" | {r['s_per_batch']:.3f}초/배치 ({r['s_per_batch'] / bs:.4f}초/행)" if r["s_per_batch"] is not None else "")
              + (f" | 최대 할당 {r['peak_alloc_gib']:.2f}GiB / 예약 {r['peak_reserved_gib']:.2f}GiB" if r["peak_alloc_gib"] is not None else ""),
              flush=True)
        out.append(r)
    return out


def r5_nf4_probe(base_dir, device, tok, fold_path, texts, ref):
    """부 측정(design.md 2.1): nf4 4비트 몸통(double quant, 계산 fp16)에 같은 fold 어댑터를 얹어 같은 행을 추론합니다.
    읽기 시간, 행당 초, 메모리, fp16 로짓과의 1순위 일치만 잽니다(이 로짓은 다른 데 쓰지 않음)."""
    import importlib.util
    from transformers import AutoConfig, AutoModel
    r = dict(done=False, reason=None, quant=bool(CFG["r5_nf4_quant"]))
    if CFG["r5_nf4_quant"] and device.type != "cuda":
        r["reason"] = "GPU 아님"
        return r
    if CFG["r5_nf4_quant"] and importlib.util.find_spec("bitsandbytes") is None:
        r["reason"] = "bitsandbytes 없음 (인터넷 없는 커널이라 설치하지 않음)"
        return r
    mc = AutoConfig.from_pretrained(base_dir)
    keep = min(CFG["keep_layers"], mc.num_hidden_layers)
    mc.num_hidden_layers, mc.use_cache = keep, False
    if getattr(mc, "layer_types", None) is not None:
        mc.layer_types = mc.layer_types[:keep]
    kw = dict(config=mc)
    if CFG["r5_nf4_quant"]:
        import bitsandbytes as bnb
        from transformers import BitsAndBytesConfig
        r["bitsandbytes"] = bnb.__version__
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=torch.float16),
                  dtype=torch.float16, device_map={"": 0})
        amp = torch.float16
    else:
        kw.update(dtype=torch.float32)
        amp = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    r5_sync(device)
    t = time.time()
    trunk = AutoModel.from_pretrained(base_dir, **kw)
    trunk.norm = nn.Identity()
    n_lora = add_lora(trunk)
    for m in trunk.modules():  # LoRA A·B는 몸통과 같은 장치에 fp32로 (train_h3.py와 같음). 4비트 몸통은 통째로 .to()하지 않음
        if isinstance(m, LoRALinear):
            m.A.to(device)
            m.B.to(device)
    depths = [d for d in CFG["depths"] if d <= keep]
    nf4 = StyleClassifier(trunk, depths, K, amp)
    if CFG["r5_nf4_quant"]:
        nf4.norms.to(device)
        nf4.head.to(device)
        r["n_linear4bit"] = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    else:
        nf4.to(device)
    r5_sync(device)
    r.update(load_s=time.time() - t, n_lora=n_lora, keep=keep,
             gpu_alloc_gib=torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else None)
    load_lora(nf4, fold_path)
    nf4.eval()
    out, s = r5_timed_predict(nf4, tok, device, texts)
    r.update(rows=len(texts), s=s, s_per_row=s / len(texts), fold_file=Path(fold_path).name,
             zero_rows=int((out == 0).all(1).sum()),
             top1_agree_fp16=float((out.argmax(1) == ref.argmax(1)).mean()), max_abs_diff_fp16=float(np.abs(out - ref).max()),
             peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
             peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else None)
    r["longest"] = r5_longest_probe(nf4, tok, device, CFG["r5_longest_bs"][:1])
    r["done"] = True
    del nf4, trunk
    return r
'''
put(18, get(18).rstrip("\n") + "\n" + R5_HELPERS)

# ---------------------------------------------------------------- 6. 셀 19 (전체를 R5 판으로)
NEW19 = '''holdout_idx = cv_folds[0][1]  # v3(fold 0 홀드아웃)과 비교할 때 씁니다.
lora_oof, lora_test = None, None
base_dir = find_base_model()
device = pick_device()
run_lora = CFG["use_lora"] and base_dir is not None and (device.type == "cuda" or CFG["force_lora"])
print(f"device={device}, base={base_dir}, LoRA 실행={run_lora}")

# v15-R5: 이 커널은 학습하지 않습니다. 8B 베이스와 fold 어댑터 5개가 입력에 없으면 바로 실패합니다.
try:
    assert run_lora, "GPU 또는 Qwen3-8B 베이스 입력이 없습니다."
    saved = [find_optional(f) for f in FOLD_FILES]
    assert all(p is not None for p in saved), f"fold 어댑터가 입력에 없습니다(이 커널은 학습하지 않음): {dict(zip(FOLD_FILES, saved))}"
    import transformers
    R5["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, device=str(device),
                     pred_bs=CFG["r5_pred_bs"], stop_h=CFG["r5_stop_h"], test_rows=len(test),
                     proxy_rows=len(H41_PROXY) if H41_PROXY is not None else 0,
                     rerun="KAGGLE_IS_COMPETITION_RERUN" in os.environ)
    if device.type == "cuda":
        R5["env"].update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                         gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30, n_gpu=torch.cuda.device_count())
        torch.cuda.reset_peak_memory_stats()
    print("[R5] 환경:", R5["env"], flush=True)
    model, tok = build_classifier(base_dir, device)
    R5["tokens"] = r5_token_stats(tok)
    R5["longest"] = r5_longest_probe(model, tok, device, CFG["r5_longest_bs"])
    r5_save()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    r5_mark("lora_ready")
    print("저장된 fold 가중치를 사용합니다:", [str(p) for p in saved])
    lora_oof, lora_test = cv_from_saved(model, tok, device, saved)
    if device.type == "cuda":
        R5["infer_peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
        R5["infer_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        print(f"[R5] M2d fold 추론 구간 GPU 메모리 최대 할당 {R5['infer_peak_alloc_gib']:.2f}GiB / 예약 {R5['infer_peak_reserved_gib']:.2f}GiB")
    print(f"테스트 로짓: fold 모델 {len(R5['folds'])}개 평균 (건너뜀 {len(R5['skipped'])}개)")
    # 부 측정의 fp16 기준: 마지막으로 읽은 fold 모델로 같은 행을 한 번 더 추론
    r5_src = H41_PROXY.text.values if H41_PROXY is not None else train.text.values
    r5_sub = np.unique(np.linspace(0, len(r5_src) - 1, min(CFG["r5_nf4_rows"], len(r5_src))).astype(int))
    r5_sub_texts = r5_src[r5_sub]
    r5_last_fold = R5["folds"][-1]["file"]
    r5_sub_ref, _s = r5_timed_predict(model, tok, device, r5_sub_texts)
    R5["sub"] = dict(src="proxy" if H41_PROXY is not None else "train", rows=len(r5_sub), fold_file=Path(r5_last_fold).name,
                     fp16_s=_s, fp16_s_per_row=_s / len(r5_sub))
    print(f"[R5] 부 측정 기준(fp16): {R5['sub']['src']} {len(r5_sub)}행 {_s:.1f}초 ({_s / len(r5_sub):.4f}초/행), 어댑터 {R5['sub']['fold_file']}")
    _folds = np.stack(H41_LORA_FOLDS)
    np.savez(WORK_DIR / "r5_test_logits.npz", lora_folds=_folds, lora_test=lora_test, fold_ids=np.array([f["fold"] for f in R5["folds"]]),
             ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    print(f"R5 저장: {WORK_DIR / 'r5_test_logits.npz'} lora_folds {_folds.shape} | LoRA test − fold 평균 최대 차이 "
          f"{np.abs(lora_test - _folds.mean(0)).max():.3g} | NaN {int((~np.isfinite(_folds)).sum())}")
    print(f"LoRA OOF BA: {balanced_accuracy_score(y, lora_oof.argmax(1)):.4f} "
          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], lora_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
    R5["oof_ba"] = float(balanced_accuracy_score(y, lora_oof.argmax(1)))
    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    np.savez(WORK_DIR / LORA_OOF_FILE, oof=lora_oof, test=lora_test, y=y, fold=fold_of,
             ids=train.id.astype(str).values.astype("U"), test_ids=test.id.astype(str).values.astype("U"))
    print("저장:", WORK_DIR / LORA_OOF_FILE)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    r5_mark("lora_folds")
    r5_save()
except Exception as e:  # noqa: BLE001
    print(f"== R5 FAIL == {type(e).__name__}: {e}", flush=True)
    raise

# 부 측정: nf4 몸통. 실패해도 주 측정(위)은 이미 r5_timing.json에 있습니다.
R5["nf4"] = dict(done=False, reason="끔 (r5_nf4=False)")
if CFG["r5_nf4"]:
    if (time.time() - T0) / 3600 < CFG["r5_stop_h"] - 0.3:
        try:
            R5["nf4"] = r5_nf4_probe(base_dir, device, tok, r5_last_fold, r5_sub_texts, r5_sub_ref)
        except Exception as e:  # noqa: BLE001
            R5["nf4"] = dict(done=False, reason=f"{type(e).__name__}: {str(e)[:300]}")
    else:
        R5["nf4"] = dict(done=False, reason=f"시간 부족 (경과 {(time.time() - T0) / 3600:.2f}시간 >= 멈춤 {CFG['r5_stop_h']} - 0.3)")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
if R5["nf4"]["done"]:
    print(f"[R5] nf4 부 측정: 읽기 {R5['nf4']['load_s']:.1f}초 | {R5['nf4']['rows']}행 {R5['nf4']['s']:.1f}초 "
          f"({R5['nf4']['s_per_row']:.4f}초/행, fp16 {R5['sub']['fp16_s_per_row']:.4f}초/행의 "
          f"{R5['nf4']['s_per_row'] / R5['sub']['fp16_s_per_row']:.2f}배) | fp16 로짓과 1순위 일치 {R5['nf4']['top1_agree_fp16']:.4f}, "
          f"최대 차이 {R5['nf4']['max_abs_diff_fp16']:.3g} | Linear4bit {R5['nf4'].get('n_linear4bit')} | "
          f"bitsandbytes {R5['nf4'].get('bitsandbytes')}", flush=True)
else:
    print(f"[R5] nf4 부 측정 안 함: {R5['nf4']['reason']}", flush=True)
r5_mark("lora")
r5_save()
'''
put(19, NEW19)

# ---------------------------------------------------------------- 7. 셀 22 끝
OLD22 = '''# v14-H41: 대리 행 로짓 저장 (커밋 실행에서만)
if H41_PROXY is not None:
    try:
        np.savez(WORK_DIR / "h41_proxy_logits.npz", ng=H41_PX["ng"], lora_full=H41_PX["lora_full"],
                 lora_folds=np.stack(H41_PX["lora_folds"]), deb=H41_PX["deb"], ids=H41_PROXY.id.astype(str).values.astype("U"))
        print(f"H41 대리 저장: {WORK_DIR / 'h41_proxy_logits.npz'} | {len(H41_PROXY):,}행, lora_folds "
              f"{np.stack(H41_PX['lora_folds']).shape} | {elapsed()}")
    except Exception as e:  # noqa: BLE001
        print(f"H41 PROXY FAILED (저장): {type(e).__name__}: {e}")
'''
NEW22 = '''# v15-R5: 대리 행 로짓 저장 (커밋 실행에서만). lora_full은 없습니다(full 모델을 돌리지 않음). DeBERTa가 없으면 deb 키도 없습니다.
if H41_PROXY is not None:
    try:
        _px = {k: (np.stack(v) if k == "lora_folds" else v) for k, v in H41_PX.items()}
        np.savez(WORK_DIR / "r5_proxy_logits.npz", ids=H41_PROXY.id.astype(str).values.astype("U"), labels=np.array(LABELS),
                 y=H41_PROXY.model.map(L2I).values, fold_ids=np.array([f["fold"] for f in R5["folds"]]), **_px)
        print(f"R5 대리 저장: {WORK_DIR / 'r5_proxy_logits.npz'} | {len(H41_PROXY):,}행, "
              + ", ".join(f"{k} {v.shape}" for k, v in _px.items()) + f" | {elapsed()}")
    except Exception as e:  # noqa: BLE001
        print(f"H41 PROXY FAILED (저장): {type(e).__name__}: {e}")
r5_mark("deberta")  # v15-R5
'''
sub(22, OLD22, NEW22)

# ---------------------------------------------------------------- 8. 셀 34 끝
END34 = '''

# ---- v15-R5: 시간 표와 재실행 예상 (design.md 3.1절) ----
def r5_summary():
    m, f = R5["marks"], R5["folds"]
    n_px = R5["env"]["proxy_rows"]
    ng_px_s, deb_px_s = sum(R5["proxy_s"].get("ng", [])), sum(R5["proxy_s"].get("deb", []))
    total_s, lora_s, nf4_s = m["end"], m["lora"] - m["ngram"], m["lora"] - m["lora_folds"]
    s_oof = sum(x["oof_s"] for x in f) / sum(x["oof_rows"] for x in f)  # M2a
    px = [x for x in f if x["proxy_s"] is not None]
    s_px = sum(x["proxy_s"] for x in px) / sum(x["proxy_rows"] for x in px) if px else None  # M2b
    s_row = max(v for v in (s_oof, s_px) if v is not None)
    t_load = float(np.mean([x["load_s"] for x in f]))
    t_oof_all = sum(x["oof_s"] for x in f) * CFG["n_folds"] / len(f)  # 건너뛴 fold가 있으면 비례로 늘림
    build_s = R5["build"]["total_s"]
    other_fixed = total_s - lora_s - ng_px_s - deb_px_s
    per_row_other = (ng_px_s + deb_px_s) / n_px if n_px else 0.0
    nf4 = R5["nf4"] if R5["nf4"].get("done") else None
    ratio = nf4["s_per_row"] / R5["sub"]["fp16_s_per_row"] if nf4 else None
    rows = []
    for n in CFG["r5_test_rows"]:
        other = other_fixed + n * per_row_other
        for k in (5, 3, 2, 1):
            r = dict(n=n, k=k, t_h=(other + build_s + t_oof_all + k * (t_load + n * s_row)) / 3600,
                     t_oof_file_h=(other + build_s + k * (t_load + n * s_row)) / 3600, t_nf4_h=None)
            if nf4:
                r["t_nf4_h"] = (other + nf4["load_s"] + ratio * t_oof_all + k * (t_load + n * s_row * ratio)) / 3600
            rows.append(r)
    n0 = CFG["r5_test_rows"][0]
    fit = [r["k"] for r in rows if r["n"] == n0 and r["t_h"] <= CFG["r5_limit_h"]]
    fit_nf4 = [r["k"] for r in rows if r["n"] == n0 and r["t_nf4_h"] is not None and r["t_nf4_h"] <= CFG["r5_limit_h"]]
    return dict(total_s=total_s, ngram_s=m["ngram"], lora_s=lora_s, nf4_s=nf4_s, deberta_s=m["deberta"] - m["lora"],
                after_s=m["end"] - m["deberta"], build_s=build_s, folds_done=len(f), folds_skipped=len(R5["skipped"]),
                fold_sum_s=sum(x["fold_s"] for x in f), s_row_oof=s_oof, s_row_proxy=s_px, s_row=s_row, t_load_s=t_load,
                t_oof_all_s=t_oof_all, proxy_ng_s=ng_px_s, proxy_deb_s=deb_px_s, other_fixed_s=other_fixed,
                per_row_other_s=per_row_other, nf4_ratio=ratio, table=rows, n_interp=n0, limit_h=CFG["r5_limit_h"],
                max_k_fp16=max(fit) if fit else 0, max_k_nf4=(max(fit_nf4) if fit_nf4 else 0) if nf4 else None)


r5_mark("end")
R5["summary"] = S5 = r5_summary()
r5_save()
print(f"[R5] M3b 커널 전체(커밋 실행) {S5['total_s'] / 60:.1f}분 = n-gram까지 {S5['ngram_s'] / 60:.1f} + LoRA 자리 {S5['lora_s'] / 60:.1f}"
      f"(그중 nf4 부 측정 {S5['nf4_s'] / 60:.1f}) + DeBERTa {S5['deberta_s'] / 60:.1f} + 그 뒤 {S5['after_s'] / 60:.1f}")
print(f"[R5] M1 모델 올리기 {S5['build_s']:.1f}초, 어댑터 읽기 fold당 {S5['t_load_s']:.2f}초 | M2a 검증 행 {S5['s_row_oof']:.4f}초/행 | "
      f"M2b 대리 행 " + ("-" if S5["s_row_proxy"] is None else f"{S5['s_row_proxy']:.4f}초/행")
      + f" | M3a fold {S5['folds_done']}개 합 {S5['fold_sum_s'] / 60:.1f}분 (건너뜀 {S5['folds_skipped']}개)")
print(f"[R5] M4 재실행 예상 T(k, N) = 그 밖 {S5['other_fixed_s'] / 60:.1f}분 + N x {S5['per_row_other_s']:.4f}초 + 모델 {S5['build_s']:.0f}초 "
      f"+ OOF {S5['t_oof_all_s'] / 60:.1f}분 + k x (어댑터 {S5['t_load_s']:.1f}초 + N x {S5['s_row']:.4f}초)")
print("[R5]   N     k   T(시간)  OOF를 파일에서 읽는 판  nf4 판" + ("" if S5["nf4_ratio"] is None else f" (행당 초 {S5['nf4_ratio']:.2f}배)"))
for r in S5["table"]:
    print(f"[R5] {r['n']:>5} {r['k']:>3}   {r['t_h']:.2f}     {r['t_oof_file_h']:.2f}                  "
          + ("-" if r["t_nf4_h"] is None else f"{r['t_nf4_h']:.2f}"))
print(f"[R5] 해석 입력: N = {S5['n_interp']}, 한도 {S5['limit_h']}시간 | fp16 판에서 들어가는 가장 큰 fold 수 {S5['max_k_fp16']} | nf4 판 "
      + ("미측정" if S5["max_k_nf4"] is None else str(S5["max_k_nf4"])) + f" | 끝낸 fold {S5['folds_done']} / 건너뜀 {S5['folds_skipped']}")
print("== R5 DONE ==", flush=True)
'''
put(34, get(34).rstrip("\n") + "\n" + END34)

# ---------------------------------------------------------------- 저장과 확인
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
KERNEL.parent.mkdir(parents=True, exist_ok=True)
KERNEL.write_text(text, encoding="utf-8")
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
print("저장:", KERNEL.relative_to(ROOT), md5(KERNEL))
assert SRC.read_bytes() == src_bytes, "v15 커널 노트북이 바뀌었습니다."
print("v15 커널 노트북 md5 (바꾸지 않음):", hashlib.md5(src_bytes).hexdigest())
json.loads(KERNEL.read_text(encoding="utf-8"))

meta = json.load(open(META_SRC, encoding="utf-8"))
meta_src = json.loads(json.dumps(meta))
meta.update(id=KID, title=KID.split("/")[1], code_file=KERNEL.name)
meta["dataset_sources"] = [d for d in meta["dataset_sources"] if d != "blkbeansoymilk/ntl-lora-weights-v9-fullpool"]
meta["kernel_sources"] = [ADAPTER_KERNEL]
meta["model_sources"] = [BASE_MODEL]
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False
own = KID.split("/")[0]
assert all(d.split("/")[0] == own for d in meta["dataset_sources"] + meta["kernel_sources"]), "우리 계정 밖의 dataset·kernel 입력이 있습니다."
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))
diff_keys = sorted(k for k in set(meta) | set(meta_src) if meta.get(k) != meta_src.get(k))
print("v15 커널 메타데이터 대비 바뀐 키:", diff_keys)
assert diff_keys == ["code_file", "dataset_sources", "id", "kernel_sources", "model_sources", "title"], diff_keys

print("\n== v15 커널 노트북 대비 코드 셀 diff")
n, changed = 0, []
for i, (a, b) in enumerate(zip(src["cells"], cells)):
    if b["cell_type"] != "code":
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    if d:
        changed.append(i)
        print(f"-- 셀 {i}")
        print("\n".join(d[2:]))
        n += sum(1 for l in d[2:] if l[:1] in "+-")
md = [i for i, (a, b) in enumerate(zip(src["cells"], cells)) if b["cell_type"] != "code" and a["source"] != b["source"]]
print(f"== 바뀐 코드 셀 {changed}, 코드에서 바뀐 줄 {n}개(+/- 합), 바뀐 마크다운 셀 {md}, 셀 수 {len(src['cells'])} -> {len(cells)}")
assert changed == [8, 10, 16, 18, 19, 22, 34], changed
assert md == [0], md
print("make_r5_kernel 끝")
