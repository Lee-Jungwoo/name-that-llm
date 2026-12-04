"""v15-B3k 커널 만들기: v15 커널(v14-H41) + 8B 예산 A 넷째 분기(두 Stage 2 시드 평균) + 게이트 뒤 H22avg X 슬롯 재분배.

바탕: analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb (v15 커널. 읽기만, 끝에서 md5 확인).
       analysis_v15/R5_8b_kernel_time/kernel/ntl-v15r5-8b-time.ipynb (R5 커널. 읽기만. 8B 부분의 틀을 가져옴: config 확인, fold별 시간, 멈춤 규칙)
바꾸는 것 (design.md 3장):
  셀 0  머리말 (마크다운)
  셀 8  CFG에 b3_* 키, 기록 도우미(B3, b3_mark, b3_save)
  셀 18 predict_logits에 배치 인자 bs (기본값은 v15와 같음)
  셀 24 블렌드에 8B (lora 몫에서 w를 떼어 옴)
  새 셀 X1 (셀 19 뒤)  8B 넷째 분기: fold 어댑터 10개 test 추론
  새 셀 X2 (셀 26 뒤)  X 슬롯 정의: h22lib.py·H22 노트북의 함수를 원문 그대로 + 커널용 함수
  새 셀 X3 (X2 뒤)     X 슬롯 실행: test (필수), 대리 행 (커밋 실행에서만)
  새 셀 X4 (셀 34 뒤)  요약: v15 경로와 비교, 대리 test 경로, 커널 안 OOF 점검, 시간 표, 끝 표시
LoRA 자리 셀(19), n-gram(16), DeBERTa(21·22), 게이트(26), 중심화(30), Sinkhorn(32), 제출(34)은 v15와 한 글자도 같습니다.
상수(w, T_p, OOF 기대값)는 b3k_config.json(select_w.py가 만듦)에서 읽습니다.

사용: .venv/bin/python -I analysis_v15/B3k_kernel/make_b3k_kernel.py > analysis_v15/B3k_kernel/logs/make_b3k_kernel.log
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
R5_NB = ROOT / "analysis_v15/R5_8b_kernel_time/kernel/ntl-v15r5-8b-time.ipynb"
H22_NB = ROOT / "name_that_llm_v14_H22.ipynb"
H22LIB = ROOT / "analysis_v14/H22_pair_xenc/h22lib.py"
KERNEL = HERE / "kernel/ntl-v15-b3k.ipynb"
META = HERE / "kernel/kernel-metadata.json"
KID = "blkbeansoymilk/ntl-v15-b3k"
WEIGHTS_DS = "blkbeansoymilk/ntl-v15-b3k-weights"  # 우리 학습 가중치만: 8B fold 어댑터 10개, H22 교차 인코더 2개, 8B OOF, OOF 짝 점수 표
BASE8 = "qwen-lm/qwen-3/Transformers/8b-base/1"    # Qwen 공식 원본 (expq 허용 목록)
CONF = json.loads((HERE / "b3k_config.json").read_text(encoding="utf-8"))

src_bytes, r5_bytes = SRC.read_bytes(), R5_NB.read_bytes()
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


def new_cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def defs_from(source, names):
    """source(파이썬 글)에서 최상위 함수·클래스 names의 원문을 순서대로 잘라 돌려줍니다(손으로 다시 쓰지 않음)."""
    tree = ast.parse(source)
    found = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    lines = source.splitlines()
    out = []
    for name in names:
        n = found[name]
        start = min([n.lineno] + [d.lineno for d in n.decorator_list]) - 1
        out.append("\n".join(lines[start:n.end_lineno]))
    return "\n\n\n".join(out)


assert len(cells) == 36
assert get(0).startswith("> **v14-H41 · v11 + LoRA test 로짓 출처를")
assert get(8).startswith("import gc, glob, json")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
assert get(22).startswith("deb_oof, deb_test = None, None")
assert get(24).startswith("import itertools")
assert get(26).startswith("from scipy.special import log_softmax, logsumexp")
assert get(30).startswith("def topic_clusters")
assert get(32).startswith("def sinkhorn_balance")
assert get(34).startswith("submission = pd.DataFrame(")
r5_cells = ["".join(c["source"]) for c in json.loads(r5_bytes)["cells"]]
assert "def r5_check_backbone(mc):" in r5_cells[18] and "r5_stop_h" in r5_cells[18]  # 8B 부분의 틀을 가져온 자리

W = CONF["w"]
TF = CONF["T_full"]
EXP = CONF["expect"]

# ---------------------------------------------------------------- 셀 0
put(0, "> **v15-B3k · 묶음 B3 제출 커널: v15 + Qwen3-8B-Base 앞 18층 예산 A LoRA(두 Stage 2 시드 평균)를 넷째 분기로 더하고(몫 "
    f"{W}, lora에서 떼어 옴), 게이트 뒤에 H22 교차 인코더 두 시드 평균으로 X 슬롯 재분배(β 0.5)** · 제출 전\n>\n"
    "> 만든 스크립트: `analysis_v15/B3k_kernel/make_b3k_kernel.py`. 설계: `analysis_v15/B3k_kernel/design.md`. "
    "n-gram, 4B LoRA 자리(fold 5개 평균), DeBERTa, 회사 게이트, G2 중심화, Sinkhorn은 v15 그대로입니다.\n>\n> ---\n>\n" + get(0))

# ---------------------------------------------------------------- 셀 8
sub(8, "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n)\n",
    "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n"
    "    # v15-B3k: 8B 넷째 분기 (analysis_v15/B3k_kernel/design.md)\n"
    f"    b3_w={W},                    # 8B 몫. lora 0.6에서 떼어 옴 (전체 OOF SK 최고, select_w.py)\n"
    '    b3_seeds=[["s42", "ntl_lora_v12h6_8b_fold{k}.pt"], ["s1042", "ntl_lora_v15r3_s1042_fold{k}.pt"]],  # 이 순서로 fold 0 ~ 4\n'
    '    b3_oof_file="ntl_lora_v15r3_savg_oof.npz",  # 두 시드 평균 OOF 로짓 (온도와 OOF 점검에만 씀)\n'
    "    b3_pred_bs=16,               # 8B 추론 배치 (R5와 같음. 4B는 32)\n"
    "    b3_trainable=8241170,        # 8B 앞 18층 LoRA + 머리의 학습 파라미터 수 (v12-H6 로그)\n"
    "    b3_stop_h=8.0,               # fold 시작 전 '경과 + fold 평균 시간'이 이 값을 넘으면 남은 8B fold를 건너뜀\n"
    "    b3_commit_stop_h=3.3,        # 커밋 실행에서만: 이 값을 넘길 것 같으면 남은 대리 계산을 끔 (Kaggle GPU 사용량 묶기)\n"
    "    b3_proxy_rows=None,          # 8B·X 슬롯 대리 계산에 쓸 대리 행 수 (고르게 고름. None이면 전부)\n"
    "    # v15-B3k: 게이트 뒤 X 슬롯 재분배 (v14-H22 방식)\n"
    "    b3_x_beta=0.5,\n"
    f"    b3_x_T=dict(gem={TF['gem']}, glm={TF['glm']}, fg53={TF['fg53']}, fgfl={TF['fgfl']}),  # 전체 OOF로 고른 T_p (select_w.py)\n"
    '    b3_x_seeds=[42, 142], b3_x_file="xenc_seed{seed}.pt",  # 두 시드 모두 순전파하고 s를 평균\n'
    "    b3_x_max_len=640, h22_infer_batch=32,  # h22_infer_batch: h22_score(원문 그대로)가 읽는 이름\n"
    "    b3_x_pair_cap=20000, b3_x_partner_cap=8,  # 필요한 순서쌍이 cap을 넘으면 슬롯마다 짝 상대를 앞 8개로 줄임 (OOF에서는 최대 3개)\n"
    '    b3_x_table="xenc_scores_avg.parquet",     # OOF 짝 점수 표 (커널 안 OOF 점검에만 씀)\n'
    f"    b3_expect=dict(blend={EXP['blend']}, gate={EXP['gate']}, gate_x={EXP['gate_x']}, sk={EXP['sk']}),  # 서버 OOF 기대값 (select_w.py)\n"
    ")\n")
sub(8, 'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n',
    'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n'
    '\n# v15-B3k: 기록. marks = 노트북 시작부터 구간 끝까지의 초. b3k_report.json으로 저장\n'
    'B3 = dict(marks={}, folds=[], skipped=[], notes=[], rerun="KAGGLE_IS_COMPETITION_RERUN" in os.environ)\n'
    '\n\n'
    'def b3_mark(name):\n'
    '    B3["marks"][name] = round(time.time() - T0, 1)\n'
    '    print(f"[B3K] 구간 끝 {name}: {B3[\'marks\'][name]:.0f}초 ({(time.time() - T0) / 60:.1f}분)", flush=True)\n'
    '\n\n'
    'def b3_save():\n'
    '    with open(WORK_DIR / "b3k_report.json", "w", encoding="utf-8") as f:\n'
    '        json.dump(B3, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))\n')

# ---------------------------------------------------------------- 셀 18
sub(18, "def predict_logits(model, tok, device, texts):\n", "def predict_logits(model, tok, device, texts, bs=None):  # v15-B3k: bs (None이면 v15와 같음)\n")
sub(18, '    for batch in make_batches(lengths, CFG["batch_size"] * 2, False):\n',
    '    for batch in make_batches(lengths, bs or CFG["batch_size"] * 2, False):\n')

# ---------------------------------------------------------------- 셀 24
sub(24, '    print("DeBERTa 온도:", T_DEB)\n',
    '    print("DeBERTa 온도:", T_DEB)\n'
    'b8_lp = b8_test_lp = None\n'
    'if b8_oof is not None:  # v15-B3k: 8B 넷째 분기 (온도는 다른 분기와 같은 식)\n'
    '    T_B8 = best_temperature(b8_oof, y)\n'
    '    b8_lp, b8_test_lp = log_softmax_np(b8_oof, T_B8), log_softmax_np(b8_test, T_B8)\n'
    '    oof_lps["b8"], test_lps["b8"] = b8_lp, b8_test_lp\n'
    '    print("8B 온도:", T_B8)\n')
sub(24, 'if "deb" in oof_lps:\n    fixed = CFG["blend3"]\n',
    'if "deb" in oof_lps:\n    fixed = CFG["blend3"]\n'
    '    if "b8" in oof_lps:  # v15-B3k: 8B 몫 w를 lora에서 떼어 옴 (ntl_eval.py --mode add --take lora와 같은 식)\n'
    '        fixed = dict(CFG["blend3"])\n'
    '        fixed["lora"] = round(fixed["lora"] - CFG["b3_w"], 4)\n'
    '        fixed["b8"] = CFG["b3_w"]\n'
    '        assert fixed["lora"] >= 0, fixed\n')
put(24, get(24).rstrip("\n") + '\nB3["weights"] = dict(weights)  # v15-B3k\n')

# ---------------------------------------------------------------- 새 셀 X1: 8B 넷째 분기
X1_MD = """## 4-1b. Qwen3-8B 넷째 분기 (v15-B3k)

Qwen3-8B-Base 앞 18층에 v12-H6(seed 42)과 v15-R3(seed 1042)의 Stage 2 fold 어댑터를 차례로 얹어 test 로짓을 냅니다. 학습은 하지 않습니다.

- test 로짓 = (seed 42 fold 5개 평균 + seed 1042 fold 5개 평균) / 2.
- OOF는 저장된 두 시드 평균 OOF(`ntl_lora_v15r3_savg_oof.npz`)를 읽습니다. 온도와 OOF 점검에만 씁니다.
- fold를 시작하기 전에 "경과 + 앞 fold 평균 시간"이 `b3_stop_h`(8.0시간)를 넘으면 남은 fold를 건너뛰고 적습니다.
- 어댑터의 라벨 순서·구조가 다르면 멈춥니다.
"""
X1 = '''# v15-B3k: 8B 넷째 분기 (fold 어댑터 test 추론만. 틀은 R5 커널의 8B 셀)
b3_mark("lora4")  # 여기까지 = n-gram + 4B LoRA 자리
b8_oof, b8_test = None, None
B3_PX8, B3_PX_ON = {}, H41_PROXY is not None   # 대리 행: 시드 → fold별 로짓 목록
B3_PX_IDX = np.arange(len(H41_PROXY)) if H41_PROXY is not None else np.zeros(0, dtype=int)  # 8B·X 슬롯 대리 계산에 쓰는 대리 행 번호
if B3_PX_ON and CFG["b3_proxy_rows"] and int(CFG["b3_proxy_rows"]) < len(B3_PX_IDX):
    B3_PX_IDX = np.unique(np.round(np.linspace(0, len(H41_PROXY) - 1, int(CFG["b3_proxy_rows"]))).astype(int))  # 고르게
B3_PX_N = len(B3_PX_IDX)


def b3_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def b3_find_base8():
    """Qwen3-8B-Base 폴더 (model_type qwen3이고 경로에 8b-base)."""
    if os.environ.get("NTL_B3_BASE_MODEL"):
        return os.environ["NTL_B3_BASE_MODEL"]
    for cfg_path in sorted(glob.glob(str(INPUT_ROOT / "**/config.json"), recursive=True)):
        try:
            if json.load(open(cfg_path)).get("model_type") == "qwen3" and "8b-base" in str(Path(cfg_path).parent):
                return str(Path(cfg_path).parent)
        except (OSError, ValueError):
            continue
    return None


def b3_load_adapter(model, path):
    """8B fold 어댑터를 얹습니다. 라벨 순서·입력 방식·구조가 노트북 설정과 같고 학습 파라미터 키가 모두 있어야 합니다."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["labels"]) == LABELS, f"{path}의 라벨 순서가 노트북 LABELS와 다릅니다."
    c = ckpt["cfg"]
    for key in ("echo_input", "keep_layers", "depths", "lora_r", "lora_alpha", "max_len"):
        assert c.get(key) == CFG[key], f"{path}의 {key}={c.get(key)!r}가 지금 설정 {CFG[key]!r}와 다릅니다."
    assert c.get("base_preference") == ["8b-base"], f"{path}는 8B 어댑터가 아닙니다: {c.get('base_preference')}"
    want, got = {n for n, p in model.named_parameters() if p.requires_grad}, set(ckpt["state"])
    assert want == got, f"{path}의 학습 파라미터 키가 모델과 다릅니다: 없는 것 {len(want - got)}, 남는 것 {len(got - want)}"
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys


def b3_proxy_room():
    """커밋 실행에서 대리 계산을 더 해도 되는지 (b3_commit_stop_h)."""
    return (time.time() - T0) / 3600 < CFG["b3_commit_stop_h"]


try:
    import hashlib
    from transformers import AutoConfig
    base8 = b3_find_base8()
    assert run_lora and base8 is not None, f"GPU 또는 Qwen3-8B 베이스 입력이 없습니다 (run_lora={run_lora}, base8={base8})."
    _oof_path = find_optional(CFG["b3_oof_file"])
    assert _oof_path is not None, f"{CFG['b3_oof_file']}가 입력에 없습니다."
    _z = np.load(_oof_path)
    assert (_z["ids"] == train.id.astype(str).values).all() and (_z["y"] == y).all(), "8B OOF의 지문 순서가 train과 다릅니다."
    _b8_oof = _z["oof"].astype(np.float32)
    assert _b8_oof.shape == (len(train), K) and np.isfinite(_b8_oof).all()
    b3_paths = {tag: [find_optional(pat.format(k=k)) for k in range(CFG["n_folds"])] for tag, pat in CFG["b3_seeds"]}
    assert all(p is not None for ps in b3_paths.values() for p in ps), f"8B fold 어댑터가 입력에 없습니다: {b3_paths}"
    _mc = AutoConfig.from_pretrained(base8)
    if os.environ.get("NTL_B3_CPU_CHECK") == "1":
        print(f"CPU 점검: 8B config 확인 끔 (hidden_size {_mc.hidden_size}, num_hidden_layers {_mc.num_hidden_layers})")
    else:
        assert _mc.hidden_size == 4096 and _mc.num_hidden_layers == 36, (
            f"8B가 아닙니다: hidden_size {_mc.hidden_size}, num_hidden_layers {_mc.num_hidden_layers}")
    b3_sync(device)
    _t = time.time()
    model, tok8 = build_classifier(base8, device)
    b3_sync(device)
    _trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if os.environ.get("NTL_B3_CPU_CHECK") != "1":
        assert _trainable == CFG["b3_trainable"], f"8B 학습 파라미터 수 {_trainable:,} != {CFG['b3_trainable']:,}"
    B3["build8"] = dict(base=str(base8), total_s=time.time() - _t, hidden_size=_mc.hidden_size, layers_orig=_mc.num_hidden_layers,
                        trainable=_trainable, gpu_alloc_gib=torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else None)
    print(f"[B3K] 8B 모델 올리기 {B3['build8']['total_s']:.1f}초 | hidden {_mc.hidden_size}, 원래 {_mc.num_hidden_layers}층, "
          f"학습 파라미터 {_trainable:,} | {base8} | {elapsed()}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    b3_tests = {tag: [] for tag, _ in CFG["b3_seeds"]}
    for tag, _ in CFG["b3_seeds"]:
        for k, p in enumerate(b3_paths[tag]):
            el_h = (time.time() - T0) / 3600
            avg_h = float(np.mean([f["fold_s"] for f in B3["folds"]])) / 3600 if B3["folds"] else 0.0
            if el_h + avg_h > CFG["b3_stop_h"]:
                B3["skipped"].append(dict(seed=tag, fold=k, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[B3K] SKIP 8B {tag} fold {k}: 경과 {el_h:.2f}시간 + fold 평균 {avg_h:.2f}시간 > 멈춤 {CFG['b3_stop_h']}시간", flush=True)
                b3_save()
                continue
            md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
            b3_sync(device)
            t0 = time.time()
            b3_load_adapter(model, p)
            b3_sync(device)
            load_s = time.time() - t0
            tst = predict_logits(model, tok8, device, test.text.values, CFG["b3_pred_bs"])
            b3_sync(device)
            test_s = time.time() - t0 - load_s
            assert tst.shape == (len(test), K)
            b3_tests[tag].append(tst)
            proxy_s = None
            if B3_PX_ON and not b3_proxy_room():
                B3_PX_ON = False
                B3["notes"].append(f"대리 계산 끔: 8B {tag} fold {k} 앞에서 커밋 멈춤 {CFG['b3_commit_stop_h']}시간을 넘김")
                print(f"[B3K] {B3['notes'][-1]}", flush=True)
            if B3_PX_ON:
                try:
                    _tp = time.time()
                    _px = predict_logits(model, tok8, device, H41_PROXY.text.values[B3_PX_IDX], CFG["b3_pred_bs"])
                    b3_sync(device)
                    assert _px.shape == (B3_PX_N, K)
                    B3_PX8.setdefault(tag, []).append(_px)
                    proxy_s = time.time() - _tp
                except Exception as e:  # noqa: BLE001
                    B3_PX_ON = False
                    B3["notes"].append(f"B3K PROXY FAILED (8B {tag} fold {k}): {type(e).__name__}: {str(e)[:200]}")
                    print(B3["notes"][-1], flush=True)
            rec = dict(seed=tag, fold=k, file=str(p), md5=md5, load_s=load_s, test_rows=len(test), test_s=test_s,
                       proxy_rows=B3_PX_N if proxy_s is not None else 0, proxy_s=proxy_s, fold_s=time.time() - t0,
                       zero_rows=int((tst == 0).all(1).sum()), elapsed_min=(time.time() - T0) / 60)
            B3["folds"].append(rec)
            b3_save()
            print(f"[B3K] 8B {tag} fold {k}: 어댑터 {Path(p).name} md5 {md5} 읽기 {load_s:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
                  f"({test_s / max(len(test), 1):.4f}초/행) | 대리 "
                  + (f"{B3_PX_N}행 {proxy_s:.1f}초 ({proxy_s / B3_PX_N:.4f}초/행)" if proxy_s is not None else "없음")
                  + f" | fold 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    if device.type == "cuda":
        B3["infer8_peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
        B3["infer8_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        print(f"[B3K] 8B 추론 구간 GPU 메모리 최대 할당 {B3['infer8_peak_alloc_gib']:.2f}GiB / 예약 {B3['infer8_peak_reserved_gib']:.2f}GiB")
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _seed_means = [np.mean(v, axis=0) for v in b3_tests.values() if v]
    B3["b8_folds_done"] = {tag: len(v) for tag, v in b3_tests.items()}
    if _seed_means:
        b8_oof, b8_test = _b8_oof, np.mean(_seed_means, axis=0).astype(np.float32)
        np.savez(WORK_DIR / "b3k_test_logits.npz", b8_test=b8_test, ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS),
                 **{f"b8_folds_{tag}": np.stack(v) for tag, v in b3_tests.items() if v})
        print(f"[B3K] 8B test 로짓: 시드 {len(_seed_means)}개 평균, 끝낸 fold {B3['b8_folds_done']}, 건너뜀 {len(B3['skipped'])}개 | "
              f"8B OOF BA {balanced_accuracy_score(y, b8_oof.argmax(1)):.4f} ({_oof_path.name}) | NaN {int((~np.isfinite(b8_test)).sum())} | {elapsed()}")
    else:
        B3["notes"].append("8B fold를 하나도 끝내지 못해 8B 몫을 0으로 되돌립니다(블렌드 = v15).")
        print(f"[B3K] {B3['notes'][-1]}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== B3K FAIL == (8B 분기) {type(e).__name__}: {e}", flush=True)
    raise
b3_mark("b8")
b3_save()
'''

# ---------------------------------------------------------------- 새 셀 X2: X 슬롯 정의
h22lib_src = H22LIB.read_text(encoding="utf-8")
H22LIB_FUNCS = ["ab", "top2", "pair_T", "partner_struct", "zvals", "need_keys", "nested_T", "redistribute_slots"]
h22nb_cell = next("".join(c["source"]) for c in json.load(open(H22_NB, encoding="utf-8"))["cells"]
                  if c["cell_type"] == "code" and "class H22XEnc" in "".join(c["source"]))
H22NB_DEFS = ["h22_tokenize", "h22_trunc", "H22Seqs", "H22XEnc", "h22_score"]
topic_src = defs_from(get(30), ["topic_clusters"])
h22_tree = ast.parse(h22lib_src)
consts = {t.targets[0].id: ast.get_source_segment(h22lib_src, t) for t in h22_tree.body
          if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
X2_MD = """### 5-2. X 슬롯 재분배 (v15-B3k, v14-H22 방식)

게이트 뒤 1·2순위가 헷갈리는 쌍 4개(gemini-3.7·3.8, glm-5.3·flash, fable-5·glm-5.3, fable-5·glm-5.3-flash) 중 하나이고, 같은 주제 묶음에 같은 조건의 다른 지문(짝 상대)이 있는 지문만 바꿉니다.

- 두 지문을 한 입력에 나란히 넣는 DeBERTa 교차 인코더(풀 짝만으로 학습, 시드 둘)로 순서쌍 점수 s(i, j)를 냅니다. 두 시드의 s를 평균합니다.
- c(i, j) = (s(i, j) − s(j, i)) / 2, z = 짝 상대들의 c 평균, d′ = (1 − β)·d + β·z / T (β 0.5). 쌍의 확률 질량은 그대로 둡니다.
- T는 쌍마다 전체 OOF에서 고른 값입니다(`CFG["b3_x_T"]`).
- 아래 함수 가운데 `top2` ~ `redistribute_slots`는 `analysis_v14/H22_pair_xenc/h22lib.py`, `h22_tokenize` ~ `h22_score`는 `name_that_llm_v14_H22.ipynb`, `topic_clusters`는 이 노트북 6장의 원문 그대로입니다.
"""
X2 = ('''# v15-B3k: X 슬롯 재분배 정의 (실행은 다음 셀)
import types
from scipy.special import expit

# ---- analysis_v14/H22_pair_xenc/h22lib.py 원문 그대로 (make_b3k_kernel.py가 잘라 넣음) ----
L = L2I
''' + consts["PAIRS"] + "\n" + consts["NAMES"] + "\n" + consts["BETA"] + "\n" + consts["TGRID"] + "\n" + consts["TGRID22"] + '''


''' + defs_from(h22lib_src, H22LIB_FUNCS) + '''


# ---- name_that_llm_v14_H22.ipynb 원문 그대로 (교차 인코더) ----
H22_NAMES = NAMES


def h22_fail(msg):
    raise RuntimeError(f"H22 교차 인코더: {msg}")


''' + defs_from(h22nb_cell, H22NB_DEFS) + '''


# ---- 이 노트북 6장의 topic_clusters 원문 그대로 (중심화 셀보다 먼저 써야 해서 여기에도 둠) ----
''' + topic_src + '''


# ---- 커널용 ----
def b3_x_plan(G, cl):
    """표본 하나(슬롯 = 행)의 X 슬롯 구조와 순전파할 순서쌍. 돌려주는 값: 구조, A 슬롯 수, 순서쌍 목록 [(i, j, 쌍)], 짝 상대를 줄였는지."""
    st, nA = partner_struct(G, cl, np.arange(len(G)))
    capped = len(need_keys(st)) > CFG["b3_x_pair_cap"]
    if capped:
        st = {n: (sl, sr, [js[:CFG["b3_x_partner_cap"]] for js in ps]) for n, (sl, sr, ps) in st.items()}
    keys = need_keys(st)
    keys |= {(j, i, n) for i, j, n in keys}  # c(i, j)에는 두 순서가 모두 필요
    return st, nA, sorted(keys, key=lambda t: (NAMES.index(t[2]), t[0], t[1])), capped


def b3_x_cdict(pairs, s):
    """순서쌍 점수 s(자기 쌍 머리, pairs와 같은 순서) -> c[쌍][(i, j)] = (s(i, j) − s(j, i)) / 2."""
    key = {(i, j, n): float(v) for (i, j, n), v in zip(pairs, s)}
    c = {n: {} for n in NAMES}
    for (i, j, n), v in key.items():
        c[n][(i, j)] = (v - key[(j, i, n)]) / 2
    return c


def b3_x_apply(G, st, c, T, beta):
    """X 슬롯만 d′ = (1 − β)·d + β·z / T로 (쌍 질량 보존). T = {쌍: 값}. 돌려주는 값: G′, {쌍: (슬롯, z)}."""
    zx = zvals(st, types.SimpleNamespace(c=c))
    return redistribute_slots(G, zx, T, beta), zx


def b3_x_avail(st, cdict):
    """짝 점수 표에 없는 짝 상대를 뺍니다(tools/eval/ntl_eval.py XSlot.struct의 avail 규칙: 있는 것만 평균, 하나도 없는 슬롯은 그대로)."""
    out, stat = {}, dict(x=0, used=0, part=0, none=0, need=0, got=0)
    for n, (slots, srcs, ps) in st.items():
        cp, ks, kr, kp = cdict[n], [], [], []
        for sl, si, js in zip(slots, srcs, ps):
            have = [sj for sj in js if (si, sj) in cp]
            stat["x"] += 1
            stat["need"] += len(js)
            stat["got"] += len(have)
            if len(have) < len(js):
                stat["none" if not have else "part"] += 1
                if not have:
                    continue
            ks.append(sl)
            kr.append(si)
            kp.append(have)
        stat["used"] += len(ks)
        out[n] = (np.array(ks, dtype=int), np.array(kr, dtype=int), kp)
    return out, stat


def b3_x_score_all(jobs):
    """두 시드 교차 인코더로 일마다 순서쌍을 순전파해 자기 쌍 머리 점수의 시드 평균을 job["s"]에 둡니다.
    jobs: 이름 -> dict(texts, pairs, strict). strict가 아닌 일(대리 행)은 실패하면 job["failed"]만 적고 넘어갑니다."""
    model, dtok = build_deberta(deb_dir, device)
    hidden = model.backbone.config.hidden_size
    xenc = H22XEnc(model.backbone, torch.zeros(len(NAMES), hidden), model.amp_dtype).to(device)
    del model
    info = dict(seeds=[], files=[])
    for job in jobs.values():
        job["seqs"] = H22Seqs(h22_tokenize(dtok, job["texts"]), dtok.cls_token_id, dtok.sep_token_id, dtok.pad_token_id, CFG["b3_x_max_len"])
        job["by_seed"] = []
    for seed in CFG["b3_x_seeds"]:
        path = find_optional(CFG["b3_x_file"].format(seed=seed))
        assert path is not None, f"{CFG['b3_x_file'].format(seed=seed)}가 입력에 없습니다."
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["pairs"] == {n: list(PAIRS[n]) for n in NAMES} and ck["seed"] == seed, f"{path}의 쌍·seed가 다릅니다."
        assert ck["cfg"]["h22_max_len"] == CFG["b3_x_max_len"], f"{path}의 최대 길이 {ck['cfg']['h22_max_len']} != {CFG['b3_x_max_len']}"
        xenc.load_state_dict(ck["state"])  # strict
        del ck
        info["seeds"].append(seed)
        info["files"].append(str(path))
        for name, job in jobs.items():
            if job.get("failed"):
                continue
            try:
                xs = np.array([p[0] for p in job["pairs"]], dtype=int)
                ys = np.array([p[1] for p in job["pairs"]], dtype=int)
                pidx = np.array([NAMES.index(p[2]) for p in job["pairs"]], dtype=int)
                _t = time.time()
                s4 = h22_score(xenc, job["seqs"], xs, ys, device) if len(xs) else np.zeros((0, len(NAMES)), dtype=np.float32)
                job["by_seed"].append(s4[np.arange(len(xs)), pidx].astype(np.float64))
                print(f"[B3K] 교차 인코더 seed {seed} / {name}: 순서쌍 {len(xs):,}개 {time.time() - _t:.1f}초 | {elapsed()}", flush=True)
            except Exception as e:  # noqa: BLE001
                if job.get("strict"):
                    raise
                job["failed"] = f"{type(e).__name__}: {str(e)[:200]}"
                print(f"B3K PROXY FAILED (교차 인코더 seed {seed} / {name}): {job['failed']}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    for job in jobs.values():
        if not job.get("failed"):
            assert len(job["by_seed"]) == len(CFG["b3_x_seeds"])
            job["s"] = np.mean(job["by_seed"], axis=0)  # 두 시드 s 평균 (h51_avg.py의 s_avg)
        del job["seqs"]
    del xenc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return info


def b3_gate_path(lps, w):
    """test 경로의 블렌드 → 회사 게이트. 5-1장 셀과 같은 식입니다(특화 분류기는 OOF 전체로 학습, alpha는 CFG 값).
    lps: 분기 이름 -> 온도를 적용한 log 확률. 대리 행과 v15 구성 비교에만 씁니다(제출 경로는 5-1장 셀의 test_lp)."""
    lp = blend(lps, w)
    if not (CFG["use_gate"] and lora_oof is not None):
        return lp
    g_lps = [lps["ng"], lps["lora"]] + ([lps["deb"]] if deb_lp is not None else [])
    for name, cols in FAMILIES.items():
        spec = fit_specialist(cols, np.arange(len(train)), gate_oof_lps).predict_log_proba(gate_features(cols, g_lps))
        lp = apply_gate(lp, cols, spec, CFG["gate_alpha"][name])
    return lp


def b3_x_summary(G, G2, st, nA, pairs, capped):
    return dict(rows=int(len(G)), A={n: int(v) for n, v in nA.items()}, X={n: int(len(st[n][0])) for n in NAMES},
                x_total=int(sum(len(st[n][0]) for n in NAMES)), pairs=len(pairs), capped=bool(capped),
                partners_max=int(max([len(js) for n in NAMES for js in st[n][2]], default=0)),
                changed=int((G.argmax(1) != G2.argmax(1)).sum()))


def b3_oof_check(table_path, sk_fn):
    """커널 안 OOF 점검: B3 구성의 OOF 게이트 뒤(eval_lp) → X 슬롯(OOF 짝 점수 표, nested T, 없는 짝은 있는 것만 평균) → Sinkhorn.
    tools/eval/ntl_eval.py의 '추가 w + X 슬롯' 줄과 같은 계산입니다. 돌려주는 값: 단계별 BA, T, 예측."""
    tab = pd.read_parquet(table_path)
    ids = train.id.astype(str).values
    assert (tab.id_i.values == ids[tab.i.values]).all() and (tab.id_j.values == ids[tab.j.values]).all(), "짝 점수 표의 행 번호가 train 순서와 다릅니다."
    key = {(int(i), int(j), p): float(v) for i, j, p, v in zip(tab.i, tab.j, tab.pair, tab.s)}
    assert all((j, i, p) in key for i, j, p in key), "짝 점수 표에 반대 순서가 없는 순서쌍이 있습니다."
    c = {n: {} for n in NAMES}
    for (i, j, p), v in key.items():
        c[p][(i, j)] = (v - key[(j, i, p)]) / 2
    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    cl = topic_clusters(train.text.tolist(), CFG["cluster_distance"])
    st0, nA = partner_struct(eval_lp, cl, np.arange(len(train)))
    st, stat = b3_x_avail(st0, c)
    zx = zvals(st, types.SimpleNamespace(c=c))
    TN, Tf = nested_T(zx, fold_of, y)
    G2 = redistribute_slots(eval_lp, zx, TN, CFG["b3_x_beta"], fold_of)
    sk = sk_fn(G2).argmax(1)
    return dict(blend=float(balanced_accuracy_score(y, eval_lp_pre.argmax(1))), gate=float(balanced_accuracy_score(y, eval_lp.argmax(1))),
                gate_x=float(balanced_accuracy_score(y, G2.argmax(1))), sk=float(balanced_accuracy_score(y, sk)),
                T_nested={n: [float(v) for v in t] for n, t in TN.items()}, T_full={n: float(v) for n, v in Tf.items()},
                stat=stat, clusters=int(len(np.unique(cl))), pred_sk=sk, pred_gate_x=G2.argmax(1), G2=G2)
''')

# ---------------------------------------------------------------- 새 셀 X3: X 슬롯 실행
X3 = '''# v15-B3k: X 슬롯 재분배 실행 (게이트 뒤, 중심화·Sinkhorn 앞). test는 필수(실패하면 멈춤), 대리 행은 커밋 실행에서만(실패해도 계속)
b3_mark("gate")  # 여기까지 = DeBERTa + 블렌드 + 회사 게이트
test_lp_gate = test_lp   # 게이트 뒤, X 슬롯 전
B3_JOBS, B3_PXP = {}, None
try:
    assert deb_dir is not None and run_deb, "교차 인코더에 쓸 DeBERTa 구조(ntl_deb_base)가 입력에 없습니다."
    assert CFG["use_gate"] and lora_oof is not None and CFG["gate_alpha"], "회사 게이트가 꺼져 있습니다."
    x_T = {n: float(CFG["b3_x_T"][n]) for n in NAMES}
    _t = time.time()
    x_clusters = topic_clusters(test.text.tolist(), CFG["cluster_distance"])
    _st, _nA, _pairs, _cap = b3_x_plan(test_lp_gate, x_clusters)
    B3_JOBS["test"] = dict(texts=test.text.tolist(), pairs=_pairs, strict=True, st=_st, nA=_nA, capped=_cap, G=test_lp_gate, cl=x_clusters)
    print(f"[B3K] X 슬롯 test: 묶음 {len(np.unique(x_clusters))}개 | A {_nA} | X {({n: len(_st[n][0]) for n in NAMES})} | "
          f"순서쌍 {len(_pairs):,}개{' (짝 상대를 줄임)' if _cap else ''} | 묶음 계산 {time.time() - _t:.0f}초 | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== B3K FAIL == (X 슬롯 준비) {type(e).__name__}: {e}", flush=True)
    raise

# 대리 행 (커밋 실행에서만): 분기별 대리 로짓 → 블렌드 → 게이트 → X 슬롯 구조
if B3_PX_ON and H41_PROXY is not None and b3_proxy_room():
    try:
        _n, _ix = B3_PX_N, B3_PX_IDX
        _lps3 = {"ng": log_softmax_np(H41_PX["ng"][_ix], T_NG), "lora": log_softmax_np(np.mean(H41_PX["lora_folds"], axis=0)[_ix], T_LORA),
                 "deb": log_softmax_np(H41_PX["deb"][_ix], T_DEB)}
        _b8 = [np.mean(v, axis=0) for v in B3_PX8.values() if v]
        assert _b8 and b8_oof is not None, "8B 대리 로짓이 없습니다."
        _lps4 = dict(_lps3, b8=log_softmax_np(np.mean(_b8, axis=0), T_B8))
        _chk = float(np.abs(b3_gate_path(test_lps, weights) - test_lp_gate).max())  # b3_gate_path가 5-1장 셀과 같은 값을 내는지
        assert _chk < 1e-9, f"b3_gate_path와 5-1장 셀의 test 게이트 뒤 값이 다릅니다: 최대 차이 {_chk:.3g}"
        B3_PXP = dict(n=_n, idx=_ix, lps3=_lps3, texts=H41_PROXY.text.values[_ix].tolist(), G3=b3_gate_path(_lps3, CFG["blend3"]), G4=b3_gate_path(_lps4, weights),
                      folds8={tag: len(v) for tag, v in B3_PX8.items()}, gate_fn_maxdiff=_chk)
        _t = time.time()
        B3_PXP["cl"] = topic_clusters(B3_PXP["texts"], CFG["cluster_distance"])
        _st, _nA, _pairs, _cap = b3_x_plan(B3_PXP["G4"], B3_PXP["cl"])
        B3_JOBS["proxy"] = dict(texts=B3_PXP["texts"], pairs=_pairs, strict=False, st=_st, nA=_nA, capped=_cap, G=B3_PXP["G4"], cl=B3_PXP["cl"])
        print(f"[B3K] X 슬롯 대리 {_n}행: 묶음 {len(np.unique(B3_PXP['cl']))}개 | A {_nA} | X {({n: len(_st[n][0]) for n in NAMES})} | "
              f"순서쌍 {len(_pairs):,}개 | 8B 대리 fold {B3_PXP['folds8']} | b3_gate_path 점검 최대 차이 {_chk:.2g} | 묶음 계산 {time.time() - _t:.0f}초", flush=True)
    except Exception as e:  # noqa: BLE001
        B3_PXP = None
        B3_JOBS.pop("proxy", None)
        B3["notes"].append(f"B3K PROXY FAILED (X 슬롯 준비): {type(e).__name__}: {str(e)[:200]}")
        print(B3["notes"][-1], flush=True)
else:
    print("[B3K] 대리 행 X 슬롯: 하지 않음 (채점 재실행이거나 대리 계산이 꺼짐)")

try:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _t = time.time()
    B3["xenc"] = b3_x_score_all(B3_JOBS)
    B3["xenc"]["s"] = time.time() - _t
    if device.type == "cuda":
        B3["xenc"]["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
    _job = B3_JOBS["test"]
    _c = b3_x_cdict(_job["pairs"], _job["s"])
    test_lp, _zx = b3_x_apply(test_lp_gate, _job["st"], _c, x_T, CFG["b3_x_beta"])
    assert test_lp.shape == test_lp_gate.shape and np.isfinite(test_lp).all()
    _mass = np.abs(logsumexp(test_lp, axis=1) - logsumexp(test_lp_gate, axis=1)).max()
    assert _mass < 1e-8, f"X 슬롯 재분배 뒤 행의 확률 질량이 달라졌습니다: {_mass:.3g}"
    B3["x_test"] = b3_x_summary(test_lp_gate, test_lp, _job["st"], _job["nA"], _job["pairs"], _job["capped"])
    B3["x_test"]["T"] = x_T
    print(f"[B3K] X 슬롯 test 적용: X {B3['x_test']['x_total']}개 / {len(test)}행 ({B3['x_test']['X']}), 짝 상대 최대 {B3['x_test']['partners_max']}개, "
          f"1순위가 바뀐 지문 {B3['x_test']['changed']}개 | T {x_T}, β {CFG['b3_x_beta']} | 교차 인코더 {B3['xenc']['s']:.0f}초 | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== B3K FAIL == (X 슬롯) {type(e).__name__}: {e}", flush=True)
    raise

if "proxy" in B3_JOBS and not B3_JOBS["proxy"].get("failed"):
    try:
        _job = B3_JOBS["proxy"]
        B3_PXP["G4x"], _ = b3_x_apply(_job["G"], _job["st"], b3_x_cdict(_job["pairs"], _job["s"]), x_T, CFG["b3_x_beta"])
        B3_PXP["x"] = b3_x_summary(_job["G"], B3_PXP["G4x"], _job["st"], _job["nA"], _job["pairs"], _job["capped"])
        B3_PXP["pairs"], B3_PXP["s_by_seed"] = _job["pairs"], np.stack(_job["by_seed"])
        print(f"[B3K] X 슬롯 대리 적용: X {B3_PXP['x']['x_total']}개 / {B3_PXP['n']}행 ({B3_PXP['x']['X']}), 1순위가 바뀐 지문 {B3_PXP['x']['changed']}개")
    except Exception as e:  # noqa: BLE001
        B3_PXP = None
        B3["notes"].append(f"B3K PROXY FAILED (X 슬롯 적용): {type(e).__name__}: {str(e)[:200]}")
        print(B3["notes"][-1], flush=True)
elif B3_PXP is not None:
    B3["notes"].append(f"B3K PROXY FAILED (교차 인코더): {B3_JOBS.get('proxy', {}).get('failed')}")
    B3_PXP = None
b3_mark("xslot")
b3_save()
'''

# ---------------------------------------------------------------- 새 셀 X4: 요약
X4 = '''# v15-B3k: 요약 (제출 파일 저장 뒤. 여기서 나는 오류는 제출 파일에 영향을 주지 않습니다)
b3_mark("submission")


def b3_final_path(G, texts=None, cl=None):
    """게이트 뒤(또는 X 슬롯 뒤) log 확률 → G2 중심화 → (200행 이상이면) Sinkhorn → 1순위. 6·7장 셀과 같은 식."""
    lp = G
    if CFG["use_centering"]:
        cl = topic_clusters(texts, CFG["cluster_distance"]) if cl is None else cl
        lp = center_by_cluster_gamma(lp, cl, GAMMA_FNS[CFG["center_gamma"]])
    if CFG["use_sinkhorn"] and len(lp) >= CFG["sinkhorn_min_rows"]:
        lp = sinkhorn_balance(lp, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])
    return lp.argmax(1)


# 1. 공개 test 행: v15 구성(ng·lora·deb, X 슬롯 없음) 경로와 B3 경로의 1순위 (커밋 실행에서만)
if not B3["rerun"]:
    try:
        _p_b3 = final_lp.argmax(1)
        _chk = b3_final_path(test_lp, cl=clusters)
        assert (_chk == _p_b3).all(), "b3_final_path가 6·7장 셀과 다른 1순위를 냅니다."
        _p_v15 = b3_final_path(b3_gate_path({k: v for k, v in test_lps.items() if k != "b8"}, CFG["blend3"]), cl=clusters)
        _p_noX = b3_final_path(test_lp_gate, cl=clusters)
        B3["test_compare"] = dict(rows=len(test), diff_v15=int((_p_b3 != _p_v15).sum()), diff_noX=int((_p_b3 != _p_noX).sum()),
                                  pred_b3=[LABELS[i] for i in _p_b3[:20]], pred_v15=[LABELS[i] for i in _p_v15[:20]])
        np.savez(WORK_DIR / "b3k_test_compare.npz", ids=test.id.astype(str).values.astype("U"), pred_b3=_p_b3, pred_v15=_p_v15, pred_b3_noX=_p_noX,
                 test_lp_gate=test_lp_gate, test_lp_x=test_lp, labels=np.array(LABELS))
        print(f"[B3K] 공개 test {len(test)}행: B3 경로와 v15 경로의 1순위가 다른 행 {B3['test_compare']['diff_v15']}개, X 슬롯만 뺀 경로와 다른 행 "
              f"{B3['test_compare']['diff_noX']}개 | B3 {B3['test_compare']['pred_b3']} | v15 {B3['test_compare']['pred_v15']}")
    except Exception as e:  # noqa: BLE001
        B3["notes"].append(f"B3K CHECK FAILED (공개 test 비교): {type(e).__name__}: {str(e)[:200]}")
        print(B3["notes"][-1], flush=True)

# 2. 대리 test 경로 (커밋 실행에서만): v15 구성과 B3 구성의 전체 test 경로
if B3_PXP is not None and "G4x" in B3_PXP:
    try:
        _yp = H41_PROXY.model.map(L2I).values[B3_PXP["idx"]]
        _cl = B3_PXP["cl"]
        _preds = dict(v15=b3_final_path(B3_PXP["G3"], cl=_cl), b3_noX=b3_final_path(B3_PXP["G4"], cl=_cl), b3=b3_final_path(B3_PXP["G4x"], cl=_cl),
                      v15_gate=B3_PXP["G3"].argmax(1), b3_gate=B3_PXP["G4"].argmax(1), b3_gate_x=B3_PXP["G4x"].argmax(1))
        _ba = {k: float(balanced_accuracy_score(_yp, v)) for k, v in _preds.items()}
        B3["proxy"] = dict(rows=int(B3_PXP["n"]), ba=_ba, diff_v15=float((_preds["b3"] != _preds["v15"]).mean()),
                           fix=int(((_preds["v15"] != _yp) & (_preds["b3"] == _yp)).sum()), broke=int(((_preds["v15"] == _yp) & (_preds["b3"] != _yp)).sum()),
                           counts_b3=np.bincount(_preds["b3"], minlength=K).tolist(), counts_v15=np.bincount(_preds["v15"], minlength=K).tolist(),
                           x=B3_PXP["x"], folds8=B3_PXP["folds8"], clusters=int(len(np.unique(_cl))), gate_fn_maxdiff=B3_PXP["gate_fn_maxdiff"])
        np.savez(WORK_DIR / "b3k_proxy.npz", ids=H41_PROXY.id.astype(str).values[B3_PXP["idx"]].astype("U"), row=B3_PXP["idx"], y=_yp, clusters=_cl, labels=np.array(LABELS),
                 G3=B3_PXP["G3"], G4=B3_PXP["G4"], G4x=B3_PXP["G4x"], pair_i=np.array([p[0] for p in B3_PXP["pairs"]], dtype=int),
                 pair_j=np.array([p[1] for p in B3_PXP["pairs"]], dtype=int), pair_name=np.array([p[2] for p in B3_PXP["pairs"]]),
                 s_by_seed=B3_PXP["s_by_seed"], **{f"b8_folds_{tag}": np.stack(v) for tag, v in B3_PX8.items() if v},
                 **{f"pred_{k}": v for k, v in _preds.items()})
        print(f"[B3K] 대리 test 경로 {B3_PXP['n']}행: BA v15 {_ba['v15']:.4f} → B3 {_ba['b3']:.4f} (Δ {_ba['b3'] - _ba['v15']:+.4f}, X 슬롯 없이 {_ba['b3_noX']:.4f}) | "
              f"1순위 다른 비율 {B3['proxy']['diff_v15']:.4f} | 고침 {B3['proxy']['fix']} / 망침 {B3['proxy']['broke']} | "
              f"게이트 뒤 BA v15 {_ba['v15_gate']:.4f}, B3 {_ba['b3_gate']:.4f}, X 슬롯 뒤 {_ba['b3_gate_x']:.4f}")
    except Exception as e:  # noqa: BLE001
        B3["notes"].append(f"B3K PROXY FAILED (대리 test 경로): {type(e).__name__}: {str(e)[:200]}")
        print(B3["notes"][-1], flush=True)
else:
    print("[B3K] 대리 test 경로: 없음")

# 3. 커널 안 OOF 점검 (커밋 실행에서만): 서버 기대값(select_w.py)과 비교
if not B3["rerun"] and b8_oof is not None:
    try:
        _tab = find_optional(CFG["b3_x_table"])
        assert _tab is not None, f"{CFG['b3_x_table']}가 입력에 없습니다."
        _r = b3_oof_check(_tab, lambda lp: sinkhorn_balance(lp, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"]))
        _exp = CFG["b3_expect"]
        _d = {k: _r[k] - _exp[k] for k in ("blend", "gate", "gate_x", "sk")}
        B3["oof_check"] = dict({k: _r[k] for k in ("blend", "gate", "gate_x", "sk", "T_nested", "T_full", "stat", "clusters")}, expect=_exp, diff=_d,
                               ok=bool(max(abs(v) for v in _d.values()) <= 0.0005), T_full_same=bool(_r["T_full"] == {n: float(CFG["b3_x_T"][n]) for n in NAMES}))
        np.savez(WORK_DIR / "b3k_oof_check.npz", ids=train.id.astype(str).values.astype("U"), y=y, pred_sk=_r["pred_sk"], pred_gate_x=_r["pred_gate_x"],
                 gate_lp=eval_lp, gate_x_lp=_r["G2"], b8_oof=b8_oof)
        print(f"[B3K] OOF 점검: 블렌드 {_r['blend']:.4f} / 게이트 뒤 {_r['gate']:.4f} / X 슬롯 뒤 {_r['gate_x']:.4f} / SK {_r['sk']:.4f} | 서버 기대 "
              f"{_exp['blend']:.4f} / {_exp['gate']:.4f} / {_exp['gate_x']:.4f} / {_exp['sk']:.4f} | 차이 최대 {max(abs(v) for v in _d.values()):.4f} "
              f"({'맞음' if B3['oof_check']['ok'] else '어긋남'}, 허용 0.0005) | 전체 OOF T {_r['T_full']} (상수와 {'같음' if B3['oof_check']['T_full_same'] else '다름'}) | "
              f"X {_r['stat']['used']} / {_r['stat']['x']}, 순서쌍 {_r['stat']['got']} / {_r['stat']['need']}")
    except Exception as e:  # noqa: BLE001
        B3["notes"].append(f"B3K CHECK FAILED (OOF 점검): {type(e).__name__}: {str(e)[:200]}")
        print(B3["notes"][-1], flush=True)

# 4. 시간 표
try:
    b3_mark("end")
    _m, _f = B3["marks"], B3["folds"]
    _seg = [("n-gram + 4B LoRA 자리", _m["lora4"]), ("8B 분기", _m["b8"] - _m["lora4"]),
            ("DeBERTa·블렌드·게이트", _m["gate"] - _m["b8"]), ("X 슬롯", _m["xslot"] - _m["gate"]),
            ("중심화·Sinkhorn·제출", _m["submission"] - _m["xslot"]), ("요약", _m["end"] - _m["submission"])]
    B3["segments_s"] = {k: round(v, 1) for k, v in _seg}
    _n8 = [f for f in _f if f["test_rows"]]
    B3["b8_test_s_per_row"] = float(sum(f["test_s"] for f in _n8) / max(sum(f["test_rows"] for f in _n8), 1)) if _n8 else None
    _px = [f for f in _f if f["proxy_s"] is not None]
    B3["b8_proxy_s_per_row"] = float(sum(f["proxy_s"] for f in _px) / sum(f["proxy_rows"] for f in _px)) if _px else None
    B3["submission"] = dict(shape=list(submission.shape), columns=list(submission.columns), counts=submission.model.value_counts().to_dict())
    print(f"[B3K] 시간(분): " + " + ".join(f"{k} {v / 60:.1f}" for k, v in _seg) + f" = {_m['end'] / 60:.1f}")
    print(f"[B3K] 8B fold {len(_f)}개 끝냄 / {len(B3['skipped'])}개 건너뜀 | 어댑터 읽기 평균 {np.mean([f['load_s'] for f in _f]) if _f else float('nan'):.1f}초 | "
          f"test 행당 {B3['b8_test_s_per_row']}초 | 대리 행당 {B3['b8_proxy_s_per_row']}초 | 블렌드 가중치 {B3.get('weights')} | 알림 {len(B3['notes'])}개")
except Exception as e:  # noqa: BLE001
    B3["notes"].append(f"B3K CHECK FAILED (시간 표): {type(e).__name__}: {str(e)[:200]}")
    print(B3["notes"][-1], flush=True)
b3_save()
print("== B3K DONE ==", flush=True)
'''

# ---------------------------------------------------------------- 셀 끼워 넣기 (뒤에서부터)
orig_index = list(range(36))
ins = [(35, [new_cell("code", X4)]),                                   # 셀 34(제출) 뒤
       (27, [new_cell("markdown", X2_MD), new_cell("code", X2), new_cell("code", X3)]),  # 셀 26(게이트) 뒤
       (20, [new_cell("markdown", X1_MD), new_cell("code", X1)])]      # 셀 19(4B LoRA) 뒤
for pos, new in ins:
    cells[pos:pos] = new
    orig_index[pos:pos] = [None] * len(new)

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
assert SRC.read_bytes() == src_bytes and R5_NB.read_bytes() == r5_bytes, "원본 노트북이 바뀌었습니다."
print("v15 커널 노트북 md5 (바꾸지 않음):", hashlib.md5(src_bytes).hexdigest())
print("R5 커널 노트북 md5 (바꾸지 않음):", hashlib.md5(r5_bytes).hexdigest())
print("상수 (b3k_config.json): w", W, "| T", TF, "| OOF 기대", EXP)

# 넣은 원문이 원본과 같은지: h22lib 함수, H22 노트북 함수, topic_clusters
x2 = next("".join(c["source"]) for c in cells if "".join(c["source"]).startswith("# v15-B3k: X 슬롯 재분배 정의"))
for name, body in ([(n, defs_from(h22lib_src, [n])) for n in H22LIB_FUNCS] + [(n, defs_from(h22nb_cell, [n])) for n in H22NB_DEFS]
                   + [("topic_clusters", topic_src)]):
    assert body in x2, name
    assert defs_from(x2, [name]) == body, name
print("원문 그대로 넣은 함수:", H22LIB_FUNCS, "(h22lib.py)", H22NB_DEFS, "(name_that_llm_v14_H22.ipynb) topic_clusters (셀 30)")

meta = json.load(open(META_SRC, encoding="utf-8"))
meta_src = json.loads(json.dumps(meta))
meta.update(id=KID, title=KID.split("/")[1], code_file=KERNEL.name)
meta["dataset_sources"] = meta["dataset_sources"] + [WEIGHTS_DS]
meta["model_sources"] = meta["model_sources"] + [BASE8]
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["kernel_sources"] == []
own = KID.split("/")[0]
assert all(d.split("/")[0] == own for d in meta["dataset_sources"]), "우리 계정 밖의 dataset 입력이 있습니다."
assert meta["model_sources"] == ["qwen-lm/qwen-3/Transformers/4b-base/1", BASE8]
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))
diff_keys = sorted(k for k in set(meta) | set(meta_src) if meta.get(k) != meta_src.get(k))
print("v15 커널 메타데이터 대비 바뀐 키:", diff_keys)
assert diff_keys == ["code_file", "dataset_sources", "id", "model_sources", "title"], diff_keys

print("\\n== v15 커널 노트북 대비 코드 셀 diff (새 셀은 줄 수만)")
n, changed, added = 0, [], []
for j, (c, oi) in enumerate(zip(cells, orig_index)):
    if oi is None:
        added.append(j)
        print(f"-- 새 셀 {j} [{c['cell_type']}] {len(c['source'])}줄: {c['source'][0].strip()[:90]}")
        continue
    a = src["cells"][oi]
    if c["cell_type"] != "code":
        if a["source"] != c["source"]:
            changed.append(("md", oi))
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(c["source"]).splitlines(), lineterm="", n=0))
    if d:
        changed.append(("code", oi))
        print(f"-- 셀 {oi} (새 번호 {j})")
        print("\\n".join(d[2:]))
        n += sum(1 for l in d[2:] if l[:1] in "+-")
print(f"== 바뀐 셀 {changed}, 바뀐 코드 줄 {n}개(+/- 합), 새 셀 {added}, 셀 수 {len(src['cells'])} -> {len(cells)}")
assert changed == [("md", 0), ("code", 8), ("code", 18), ("code", 24)], changed
assert len(added) == 6
print("make_b3k_kernel 끝")
