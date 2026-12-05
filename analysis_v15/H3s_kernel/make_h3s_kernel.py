"""v15-H3s 제출 커널 두 판 만들기 (design.md 3장). 바탕은 v15 커널(v14-H41 노트북, 읽기만). 목적: H3m 제출(사용자 결정 U2).

  (a) kernel_a/ntl-v15-h3s-a.ipynb  교체: lora 자리 ← H3m seed 42 fold 5개 nf4-bf16 평균 + 게이트 뒤 clean3 X 슬롯(R8 s42·R11 s142·R12 s242 교차 인코더 s 평균)
  (b) kernel_b/ntl-v15-h3s-b.ipynb  더하기: v15 4B LoRA(fold 평균, 셀 그대로) + H3m seed 42 fold 평균을 넷째 분기 b8로, 몫 0.3 (lora 0.6 → 0.3)
      → S1 msg_cc253b769be4로 (b′)로 바뀜(커밋 실행 취소, push 안 함). 노트북은 기록으로 남김
  (b′) kernel_b2/ntl-v15-h3s-b2.ipynb  판독기 앙상블(E1 (iv-ii)): LoRA 자리 = lsm(0.2 · 4B fold 평균 + 0.8 · H3m 두 시드 fold 10개 평균), 게이트 입력도 섞은 값,
      + clean3 X. 커널 첫 부분에서 nf4 계산 fp16을 검증 행으로 재서 일치 ≥ 98%면 fp16 모델 10개, 아니면 bf16 s42 5개((iv-i), 같은 가중)로 자동 대체

옮겨 온 것 (손으로 다시 쓰지 않음):
  - H3m 판독기 셀: analysis_v15/H3n_kernel/h3k_common.reader_source() (train_h3.py 원문 + Kaggle용 몸통 읽기). 바꾼 곳 두 줄:
      device_map {"": 0} → {"": 그 장치 번호}, GPU 할당 기록을 그 장치 기준으로 (두 번째 T4에 모델을 올리려고)
  - X 슬롯 셀 두 개(정의·실행)와 그 마크다운: analysis_v15/B3k_kernel/kernel/ntl-v15-b3k.ipynb 셀 29·30·31 원문 그대로 (CFG 값만 clean3로)
  - (b)의 블렌드 셀 24: make_b3k_kernel.py의 셀 24 치환 세 개 그대로 (몫 이름 b3_w)
새로 쓴 것: 셀 8의 설정·기록 도우미, 셀 10 끝 nf4 사전 점검(장치마다), H3m 실행 셀(두 GPU 스레드), 끝 요약 셀.
n-gram(16), 4B LoRA(18·19, (b)만), DeBERTa(21·22), 게이트(26), 중심화(30), Sinkhorn(32), 제출(34)은 v15와 같습니다(셀 16·22는 끝에 구간 표시 한 줄).

사용: .venv/bin/python -I analysis_v15/H3s_kernel/make_h3s_kernel.py > analysis_v15/H3s_kernel/logs/make_h3s_kernel.log
"""
import ast
import difflib
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_v15/H3n_kernel"))
import h3k_common as C  # noqa: E402

SRC = ROOT / "analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb"
META_SRC = ROOT / "analysis_v14/H41_test_folds/kernel/kernel-metadata.json"
B3K = ROOT / "analysis_v15/B3k_kernel/kernel/ntl-v15-b3k.ipynb"
CONF = json.loads((HERE / "h3s_config.json").read_text(encoding="utf-8"))
CONF2 = json.loads((HERE / "h3s_b2_config.json").read_text(encoding="utf-8"))  # (b′) 상수 (select_h3s_b2.py)
BASE4 = "qwen-lm/qwen-3/Transformers/4b-base/1"
SEED, OOF_FILE, PAT = 42, "ntl_lora_v15h3m_s42_oof.npz", "ntl_lora_v15h3_fold{k}_s42.pt"
src_bytes, b3k_bytes = SRC.read_bytes(), B3K.read_bytes()
b3k = json.loads(b3k_bytes)
B3K_CELLS = ["".join(c["source"]) for c in b3k["cells"]]
assert B3K_CELLS[29].startswith("### 5-2. X 슬롯 재분배 (v15-B3k") and B3K_CELLS[30].startswith("# v15-B3k: X 슬롯 재분배 정의")
assert B3K_CELLS[31].startswith("# v15-B3k: X 슬롯 재분배 실행")

# ---------------------------------------------------------------- H3m 판독기 원문 (두 줄 바꿈)
READER = C.reader_source()
for old, new in [('                  dtype=amp, device_map={"": 0})\n',
                  '                  dtype=amp, device_map={"": device.index if device.index is not None else 0})  # v15-H3s: 그 장치에 (두 번째 T4)\n'),
                 ('                gpu_alloc_gib=torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else None)\n',
                  '                gpu_alloc_gib=torch.cuda.memory_allocated(device) / 2**30 if device.type == "cuda" else None)  # v15-H3s: 그 장치\n')]:
    assert READER.count(old) == 1, old
    READER = READER.replace(old, new)
READER = READER.replace("# v15-H3k: H3m(Qwen3-8B-Base 앞 18층 L18A) 판독기.", "# v15-H3s(H3k 판독기 셀, device_map만 장치별): H3m(Qwen3-8B-Base 앞 18층 L18A) 판독기.", 1)
assert READER.startswith("# v15-H3s(H3k 판독기 셀")

# ---------------------------------------------------------------- 셀 8에 넣는 설정
EXTRA = {k: v for k, v in C.READER_CFG.items()
         if k not in ("keep_layers", "depths", "lora_r", "lora_alpha", "lora_dropout", "max_len", "echo_input", "lora_pool_mode")}


def cfg_block(variant):
    s = ("    # v15-H3s: H3m L18A 판독기 (analysis_v15/H3s_kernel/design.md). 구조 값은 train_h3.py STRUCTS[\"L18A\"]·CFG와 같음 (공통 키는 v15 값과 같음)\n"
         + "".join(f"    {k}={v!r},\n" for k, v in EXTRA.items())
         + '    h3k_mode="nf4-bf16",         # PC 학습과 같은 bitsandbytes nf4 double quant, 계산 bf16 (R15 Colab T4 일치 0.9963·0.9926)\n'
         f'    h3k_seeds=[[{SEED}, "{PAT}"]],  # H3m seed 42 fold 어댑터\n'
         "    h3k_folds=[0, 1, 2, 3, 4],\n"
         f'    h3k_oof_file="{OOF_FILE}",  # PC가 저장한 seed 42 OOF 로짓 (온도·게이트·OOF 점검에 씀)\n'
         '    h3k_piece="ntl_lora_v15h3_oof_fold{k}_s{seed}.npz",  # fold 조각 (커밋 실행의 검증 행 다시 계산과 비교)\n'
         "    h3k_stop_h=8.0,              # GPU마다: fold 모델 시작 전 '경과 + 그 GPU의 fold 모델 평균 시간'이 넘으면 남은 fold 모델을 건너뜀 (첫 모델은 항상)\n"
         "    h3k_recheck=True,            # 커밋 실행에서만: GPU마다 첫 fold 모델로 그 fold 검증 행을 다시 계산해 PC 조각과 비교 (기록만)\n"
         "    h3s_max_gpus=2,              # fold 모델을 나눠 돌릴 GPU 수 (T4 두 장). fold k는 GPU k % 장수\n"
         "    h3s_devices=None,            # 로컬 점검용 덮어쓰기 (예: [\"cpu\", \"cpu\"])\n")
    if variant == "a":
        A = CONF["a"]
        s += ("    # v15-H3s(a): 게이트 뒤 X 슬롯 재분배 (B3k 셀 원문, 교차 인코더는 clean3 세 시드)\n"
              "    b3_x_beta=0.5,\n"
              f"    b3_x_T={A['T_full']!r},  # H3m seed 42 교체 바탕의 전체 OOF T_p (select_h3s.py)\n"
              '    b3_x_seeds=[42, 142, 242], b3_x_file="xenc_clean_seed{seed}.pt",  # R8·R11·R12 clean 교차 인코더, 세 시드 s 평균\n'
              "    b3_x_max_len=640, h22_infer_batch=32,  # h22_infer_batch: h22_score(원문 그대로)가 읽는 이름\n"
              "    b3_x_pair_cap=20000, b3_x_partner_cap=8,\n"
              '    b3_x_table="xenc_scores_clean_avg3.parquet",  # OOF 짝 점수 표 (커널 안 OOF 점검에만 씀)\n'
              f"    h3s_expect={A['expect']!r},  # 서버 OOF 기대값 (select_h3s.py)\n")
    elif variant == "b2":
        P42, P1042 = PAT, PAT.replace("_s42", "_s1042")
        cf = CONF2["cfgs"]
        cfgs = dict(ii=dict(seeds=[[42, P42], [1042, P1042]], oof_file="ntl_lora_v15h3m_mean2_oof.npz", w8=CONF2["w8"], T_full=cf["ii"]["T_full"], expect=cf["ii"]["expect"],
                            desc="4B 0.2 / H3m 두 시드 fold 10개 평균 0.8 + clean3 X (E1 iv-ii)"),
                    i=dict(seeds=[[42, P42]], oof_file=OOF_FILE, w8=CONF2["w8"], T_full=cf["i"]["T_full"], expect=cf["i"]["expect"],
                           desc="4B 0.2 / H3m seed 42 fold 5개 평균 0.8 + clean3 X (E1 iv-i)"))
        old_seed = f'    h3k_seeds=[[{SEED}, "{PAT}"]],  # H3m seed 42 fold 어댑터\n'
        assert s.count(old_seed) == 1
        s = s.replace(old_seed, f"    h3k_seeds={cfgs['ii']['seeds']!r},  # 실행 셀이 고른 구성으로 바꿈 (h3s_cfgs)\n")
        s += ("    # v15-H3s(b′): LoRA 자리 = 판독기 앙상블 (E1 ntl_eval --readers, 게이트 입력 mix) + 게이트 뒤 clean3 X (B3k 셀 원문)\n"
              f"    h3s_cfgs={cfgs!r},\n"
              "    h3s_fp16_min_agree=0.98,     # nf4 계산 fp16의 검증 행 1순위 일치(GPU마다) 기준. 못 미치면 bf16 구성 i\n"
              "    h3s_budget_h=8.0,            # 고른 구성의 예상 끝 시각(H3m 추론 끝 + 나머지)이 이 안이어야 함\n"
              "    h3s_rest_h=0.25,             # H3m 추론 뒤 남은 구간(블렌드·게이트·교차 인코더·제출) 여유\n"
              f"    h3s_mix_w8={CONF2['w8']},               # H3m 판독기 가중 (실행 셀이 고른 구성 값으로 다시 넣음)\n"
              "    b3_x_beta=0.5,\n"
              f"    b3_x_T={cf['ii']['T_full']!r},  # 실행 셀이 고른 구성의 전체 OOF T_p로 바꿈\n"
              '    b3_x_seeds=[42, 142, 242], b3_x_file="xenc_clean_seed{seed}.pt",  # R8·R11·R12 clean 교차 인코더, 세 시드 s 평균\n'
              "    b3_x_max_len=640, h22_infer_batch=32,\n"
              "    b3_x_pair_cap=20000, b3_x_partner_cap=8,\n"
              '    b3_x_table="xenc_scores_clean_avg3.parquet",\n'
              f"    h3s_expect={cf['ii']['expect']!r},  # 실행 셀이 고른 구성 값으로 바꿈\n")
    else:
        Bx = CONF["b"]
        s += ("    # v15-H3s(b): H3m을 넷째 분기 b8로 (몫은 lora에서 떼어 옴, H3m 서버 add.log nested 몫)\n"
              f"    b3_w={Bx['w']},\n"
              f"    h3s_expect={Bx['expect']!r},  # 서버 OOF 기대값 (select_h3s.py)\n")
    return s


HELPERS = ('\n# v15-H3s: 기록. marks = 노트북 시작부터 구간 끝까지의 초. h3s_report.json으로 저장\n'
           'import threading\n'
           'H3 = dict(marks={}, folds=[], skipped=[], notes=[], rerun="KAGGLE_IS_COMPETITION_RERUN" in os.environ)\n'
           'H3S_LOCK = threading.Lock()\n'
           '\n\n'
           'def h3k_mark(name):\n'
           '    H3["marks"][name] = round(time.time() - T0, 1)\n'
           '    print(f"[H3S] 구간 끝 {name}: {H3[\'marks\'][name]:.0f}초 ({(time.time() - T0) / 60:.1f}분)", flush=True)\n'
           '\n\n'
           'def h3k_save():\n'
           '    with H3S_LOCK:\n'
           '        with open(WORK_DIR / "h3s_report.json", "w", encoding="utf-8") as f:\n'
           '            json.dump(H3, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))\n')
HELPERS_A = ('\n\n# v15-H3s(a): B3k X 슬롯 셀(원문 그대로)이 쓰는 이름. 대리 계산은 하지 않음\n'
             'B3, b3_mark, b3_save, B3_PX_ON = H3, h3k_mark, h3k_save, False\n')

NF4_CHECK = r'''

# ---- v15-H3s: nf4 사전 점검 (n-gram 전에, GPU마다). wheel 설치 → Linear4bit(nf4, double quant, 계산 bf16) 순전파 한 번. 실패하면 멈춤
if str(CFG["h3k_mode"]).startswith("nf4"):
    import torch as _torch
    if _torch.cuda.is_available() and not CFG.get("h3s_devices"):
        try:
            import importlib, importlib.util, subprocess, sys
            if importlib.util.find_spec("bitsandbytes") is None:
                _whl = sorted(glob.glob(str(INPUT_ROOT / "**/bitsandbytes-*.whl"), recursive=True))
                assert _whl, "bitsandbytes wheel이 입력에 없습니다."
                _pr = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", _whl[0]], capture_output=True, text=True)
                print(f"[H3S] pip install {Path(_whl[0]).name}: 종료 코드 {_pr.returncode} {(_pr.stdout + _pr.stderr).strip()[-300:]}", flush=True)
                assert _pr.returncode == 0, "bitsandbytes 설치 실패"
                importlib.invalidate_caches()
            import bitsandbytes as _bnb
            _dt = _torch.bfloat16 if CFG["h3k_mode"] == "nf4-bf16" else _torch.float16
            for _g in range(min(_torch.cuda.device_count(), CFG["h3s_max_gpus"])):
                _t = time.time()
                with _torch.cuda.device(_g):
                    _lin = _bnb.nn.Linear4bit(512, 256, bias=False, compute_dtype=_dt, compress_statistics=True, quant_type="nf4").to(f"cuda:{_g}")
                    _x = _torch.randn(16, 512, device=f"cuda:{_g}", dtype=_dt)
                    with _torch.no_grad(), _torch.autocast("cuda", dtype=_dt):
                        _o = _lin(_x)
                    _torch.cuda.synchronize(_g)
                    assert tuple(_o.shape) == (16, 256) and bool(_torch.isfinite(_o.float()).all()), f"Linear4bit 출력 {tuple(_o.shape)}"
                    _w = _bnb.functional.dequantize_4bit(_lin.weight.data, _lin.weight.quant_state).to(_dt)
                    _md = (_o.float() - (_x @ _w.t()).float()).abs().max().item()
                print(f"[H3S] nf4 사전 점검 통과 cuda:{_g}: bitsandbytes {_bnb.__version__}, torch {_torch.__version__}, {_torch.cuda.get_device_name(_g)} "
                      f"capability {_torch.cuda.get_device_capability(_g)}, 계산 {_dt}, 출력 {_o.dtype}, 풀어 곱한 값과 최대 차이 {_md:.3g}, {time.time() - _t:.1f}초", flush=True)
                del _lin, _x, _o, _w
        except Exception as e:  # noqa: BLE001
            print(f"== H3S FAIL == (nf4 사전 점검) {type(e).__name__}: {e}", flush=True)
            raise
    else:
        print("[H3S] nf4 사전 점검: GPU가 없어 건너뜀")
'''

# ---------------------------------------------------------------- H3m 실행 셀 (두 GPU)
RUN_B2 = r'''# v15-H3s(b′): H3m 판독기 test 추론 (학습 없음. OOF는 PC가 저장한 파일). T4 두 장에 fold 모델을 나눠 동시에 돌립니다(GPU마다 모델 하나, 스레드 하나).
# 1) 계산 dtype 고르기: nf4 계산 fp16으로 GPU마다 첫 모델(GPU 0: s42 fold 0, GPU 1: s1042 fold 0)의 fold 0 검증 행 540개를 계산해 PC 조각과 1순위 일치를 잽니다.
#    모두 ≥ h3s_fp16_min_agree면 fp16, 그리고 시간 예상(검증 행 속도 × 그 GPU의 모델 수 × test 행 + 경과 + 나머지)이 h3s_budget_h 안이면 구성 ii(두 시드 10개),
#    안 되면 fp16 구성 i(s42 5개), 일치가 모자라거나 fp16이 실패하면 bf16(PC 학습 설정) 구성 i. 고른 것을 H3["pick"]과 로그에 적습니다.
# 2) 고른 구성의 OOF·판독기 가중·X 슬롯 T·OOF 기대값을 CFG에 넣고, fold 모델 test 추론. 한 GPU 스레드가 실패하면 남은 모델을 다른 GPU에서 이어 돌립니다.
h3k_mark("h3s_start")
H3K_COMMIT = H41_PROXY_ON        # 커밋 실행(공개 test 3행)에서만 bf16일 때 검증 행 다시 계산
H3K_TESTS = {}                   # (시드, fold) -> test 로짓
H3S_TOK_LOCK = threading.Lock()
if "_h3s_tokenize_all_orig" not in globals() or tokenize_all is not globals().get("_h3s_tokenize_all_wrapped"):
    _h3s_tokenize_all_orig = tokenize_all


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """train_h3.py tokenize_all(원문 그대로)을 잠금 안에서 부릅니다. 두 스레드가 TOK_CACHE(가장 최근 목록 하나)를 함께 쓰기 때문입니다."""
    with H3S_TOK_LOCK:
        return _h3s_tokenize_all_orig(tok, texts, chunk=chunk, tag=tag)


_h3s_tokenize_all_wrapped = tokenize_all


def h3s_devices():
    if CFG.get("h3s_devices"):
        return [torch.device(d) for d in CFG["h3s_devices"]]
    if torch.cuda.is_available():
        return [torch.device(f"cuda:{i}") for i in range(min(torch.cuda.device_count(), CFG["h3s_max_gpus"]))]
    return [torch.device("cpu")]


def h3s_plan(seeds, n_dev):
    """(시드, fold) 일 목록을 fold 0(시드들) → fold 1 … 순서로 만들고 GPU에 차례로 나눔: 일 i → GPU i % 장수."""
    jobs = [(int(s), k) for k in CFG["h3k_folds"] for s, _ in seeds]
    return {g: jobs[g::n_dev] for g in range(n_dev) if jobs[g::n_dev]}


def h3s_build_all(mode_cuda):
    out = {}
    for gi, dev in enumerate(devs):
        mode = mode_cuda if dev.type == "cuda" else "cpu"
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        out[gi] = h3k_build(base_dir8, dev, mode)
        H3.setdefault("build", {})[f"{gi}_{mode}"] = out[gi][2]
    if devs[0].type == "cuda":
        torch.cuda.set_device(devs[0])
    return out


def h3s_free(models):
    for gi in list(models):
        del models[gi]
    gc.collect()
    if torch.cuda.is_available():
        for dev in devs:
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()


def h3s_recheck(gi, dev, model, tok, seed, k):
    """fold k 어댑터(이미 얹힘)로 fold k 검증 행을 계산해 PC 조각과 비교한 기록."""
    rows = np.where(_fold_pc == k)[0]
    re, s = h3k_timed_predict(model, tok, dev, train.text.values[rows], f"re_s{seed}_fold{k}")
    rec = dict(re_rows=int(len(rows)), re_s=s, re_ba=float(balanced_accuracy_score(y[rows], re.argmax(1))))
    pp = find_optional(CFG["h3k_piece"].format(k=k, seed=seed))
    assert pp is not None, f"{CFG['h3k_piece'].format(k=k, seed=seed)}가 입력에 없습니다."
    pc = np.load(pp)
    assert (pc["idx"] == rows).all() and int(pc["seed"]) == seed, "fold 조각의 행이 PC OOF의 fold 행과 다릅니다."
    d = np.abs(re - pc["oof"])
    rec.update(re_top1_agree=float((re.argmax(1) == pc["oof"].argmax(1)).mean()), re_n_diff=int((re.argmax(1) != pc["oof"].argmax(1)).sum()),
               re_maxdiff=float(d.max()), re_meandiff=float(d.mean()), re_ba_pc=float(balanced_accuracy_score(y[rows], pc["oof"].argmax(1))))
    return rec


def h3s_fold_job(gi, dev, model, tok, seed, k, recheck):
    p = h3k_paths[(seed, k)]
    md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
    h3k_sync(dev)
    t0 = time.time()
    h3k_load_adapter(model, p, seed=seed, fold=k)
    h3k_sync(dev)
    load_s = time.time() - t0
    tst, test_s = h3k_timed_predict(model, tok, dev, test.text.values, f"test_s{seed}_fold{k}")
    assert tst.shape == (len(test), K)
    rec = dict(seed=seed, fold=k, gpu=gi, device=str(dev), file=str(p), md5=md5, load_s=load_s, test_rows=len(test), test_s=test_s,
               zero_rows=int(BAD_LOGITS.get(f"test_s{seed}_fold{k}", 0)), re_rows=0, re_s=None)
    if recheck:
        try:
            rec.update(h3s_recheck(gi, dev, model, tok, seed, k))
        except Exception as e:  # noqa: BLE001
            with H3S_LOCK:
                H3["notes"].append(f"H3S CHECK FAILED (검증 행 다시 계산 s{seed} fold {k}, GPU {gi}): {type(e).__name__}: {str(e)[:200]}")
            print(H3["notes"][-1], flush=True)
    h3k_sync(dev)
    rec.update(fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
    print(f"[H3S] GPU {gi} ({dev}) H3m s{seed} fold {k}: {Path(p).name} md5 {md5} 읽기 {load_s:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
          f"({test_s / max(len(test), 1):.4f}초/행)"
          + (f" | 검증 행 {rec['re_rows']}행 {rec['re_s']:.1f}초 BA {rec['re_ba']:.4f} (PC {rec['re_ba_pc']:.4f}, 1순위 일치 {rec['re_top1_agree']:.4f})" if "re_top1_agree" in rec else "")
          + f" | 모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    return tst, rec


def h3s_worker(gi, dev, model, tok, jobs, errs, recheck_first):
    try:
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        for j, (seed, k) in enumerate(jobs):
            el_h = (time.time() - T0) / 3600
            mine = [f["fold_s"] for f in H3["folds"] if f["gpu"] == gi]
            avg_h = float(np.mean(mine)) / 3600 if mine else 0.0
            if j > 0 and el_h + avg_h > CFG["h3k_stop_h"]:
                with H3S_LOCK:
                    H3["skipped"].append(dict(seed=seed, fold=k, gpu=gi, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[H3S] SKIP GPU {gi} s{seed} fold {k}: 경과 {el_h:.2f}시간 + 이 GPU의 모델 평균 {avg_h:.2f}시간 > 멈춤 {CFG['h3k_stop_h']}시간", flush=True)
                continue
            tst, rec = h3s_fold_job(gi, dev, model, tok, seed, k, recheck_first and j == 0)
            with H3S_LOCK:
                H3K_TESTS[(seed, k)] = tst
                H3["folds"].append(rec)
            h3k_save()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errs[gi] = (e, traceback.format_exc()[-1500:])
        print(f"[H3S] GPU {gi} 스레드 예외: {type(e).__name__}: {str(e)[:300]}", flush=True)


def h3s_check_worker(gi, dev, model, tok, seed, k, res):
    try:
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        h3k_load_adapter(model, h3k_paths[(seed, k)], seed=seed, fold=k)
        res[gi] = dict(seed=seed, fold=k, **h3s_recheck(gi, dev, model, tok, seed, k))
    except BaseException as e:  # noqa: BLE001
        res[gi] = dict(seed=seed, fold=k, error=f"{type(e).__name__}: {str(e)[:300]}")


try:
    import transformers
    device = pick_device()
    base_dir8 = h3k_find_base()
    assert base_dir8 is not None and (device.type == "cuda" or CFG["force_lora"]), "GPU 또는 Qwen3-8B 베이스 입력이 없습니다."
    devs = h3s_devices()
    C2 = CFG["h3s_cfgs"]
    h3k_paths = {(int(s), k): find_optional(pat.format(k=k)) for c in C2.values() for s, pat in c["seeds"] for k in CFG["h3k_folds"]}
    assert all(p is not None for p in h3k_paths.values()), f"H3m fold 어댑터가 입력에 없습니다: {h3k_paths}"
    _fold_pc = np.load(find_optional(C2["i"]["oof_file"]))["fold"].astype(int)
    H3["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, devices=[str(d) for d in devs],
                     test_rows=len(test), commit=bool(H3K_COMMIT), slot="lora_mix", n_gpu=torch.cuda.device_count() if torch.cuda.is_available() else 0)
    if torch.cuda.is_available():
        H3["env"].update(gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], capability=list(torch.cuda.get_device_capability(0)))
    print("[H3S] 환경:", H3["env"], flush=True)

    # ---- 1) 계산 dtype과 구성 고르기
    pick, models = None, None
    plan_ii, plan_i = h3s_plan(C2["ii"]["seeds"], len(devs)), h3s_plan(C2["i"]["seeds"], len(devs))
    try:
        models = h3s_build_all("nf4-fp16")
        h3k_mark("h3m_ready_fp16")
        res = {}
        th = [threading.Thread(target=h3s_check_worker, args=(gi, devs[gi], models[gi][0], models[gi][1]) + plan_ii[gi][0] + (res,), name=f"h3s_chk{gi}") for gi in plan_ii]
        for t in th:
            t.start()
        for t in th:
            t.join()
        H3["dtype_check"] = {str(g): v for g, v in res.items()}
        for g, v in sorted(res.items()):
            print(f"[H3S] fp16 검증: GPU {g} s{v['seed']} fold {v['fold']} " + (f"오류 {v['error']}" if "error" in v else
                  f"{v['re_rows']}행 {v['re_s']:.1f}초 ({v['re_s'] / v['re_rows']:.4f}초/행) BA {v['re_ba']:.4f} (PC {v['re_ba_pc']:.4f}) | PC 조각과 1순위 일치 {v['re_top1_agree']:.4f} "
                  f"(다른 행 {v['re_n_diff']}), 로짓 최대 차이 {v['re_maxdiff']:.4g}"), flush=True)
        ok16 = len(res) == len(plan_ii) and all("error" not in v and v["re_top1_agree"] >= CFG["h3s_fp16_min_agree"] for v in res.values())
        r_g = {g: v["re_s"] / v["re_rows"] for g, v in res.items() if "error" not in v}
        el = (time.time() - T0) / 3600
        est = {c: el + max(len(pl[g]) * len(test) * r_g.get(g, float("inf")) for g in pl) / 3600 + CFG["h3s_rest_h"] for c, pl in (("ii", plan_ii), ("i", plan_i))}
        H3["est_h"] = est
        if ok16 and est["ii"] <= CFG["h3s_budget_h"]:
            pick = ("nf4-fp16", "ii")
        elif ok16:   # 두 시드 10개가 예산을 넘으면 fp16 seed 42 5개 (bf16 5개보다 빠름. 넘어도 GPU마다 멈춤 규칙이 지킴)
            pick = ("nf4-fp16", "i")
        print(f"[H3S] fp16 일치 기준 {CFG['h3s_fp16_min_agree']} → {'통과' if ok16 else '못 미침'} | test {len(test)}행 예상 ii {est['ii']:.2f}시간, i {est['i']:.2f}시간 "
              f"(예산 {CFG['h3s_budget_h']}시간)", flush=True)
    except Exception as e:  # noqa: BLE001
        H3["notes"].append(f"H3S fp16 검증 실패 → bf16으로: {type(e).__name__}: {str(e)[:200]}")
        print(f"[H3S] {H3['notes'][-1]}", flush=True)
    if pick is None:
        pick = ("nf4-bf16", "i")
        if models is not None:
            h3s_free(models)
        models = h3s_build_all("nf4-bf16")
    mode, ctag = pick
    cc = C2[ctag]
    CFG.update(h3k_mode=mode, h3k_seeds=cc["seeds"], h3k_oof_file=cc["oof_file"], h3s_mix_w8=cc["w8"], b3_x_T=cc["T_full"], h3s_expect=cc["expect"])
    H3["pick"] = dict(mode=mode, cfg=ctag, desc=cc["desc"])
    print(f"[H3S] 고른 구성: {mode} / {ctag} = {cc['desc']} | X T {cc['T_full']}", flush=True)
    h3k_mark("h3m_ready")

    # ---- 2) OOF와 fold 모델 test 추론
    _oof_path = find_optional(CFG["h3k_oof_file"])
    assert _oof_path is not None, f"{CFG['h3k_oof_file']}가 입력에 없습니다."
    _z = np.load(_oof_path)
    assert (_z["ids"] == train.id.astype(str).values).all() and (_z["y"] == y).all(), "H3m OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in _z["labels"]] == LABELS, "H3m OOF의 라벨 순서가 노트북 LABELS와 다릅니다."
    _h3_oof = _z["oof"].astype(np.float64)  # ntl_eval.py가 판독기 로짓을 float64로 읽으므로 같은 값이 나오게
    assert _h3_oof.shape == (len(train), K) and np.isfinite(_h3_oof).all()
    H3["oof"] = dict(file=_oof_path.name, md5=hashlib.md5(_oof_path.read_bytes()).hexdigest(), ba=float(balanced_accuracy_score(y, _h3_oof.argmax(1))))
    print(f"[H3S] H3m OOF {_oof_path.name} md5 {H3['oof']['md5']} | 단독 OOF BA {H3['oof']['ba']:.4f}", flush=True)
    plan = h3s_plan(CFG["h3k_seeds"], len(devs))
    H3["env"]["plan"] = {g: [f"s{s}_f{k}" for s, k in v] for g, v in plan.items()}
    errs = {}
    rchk = bool(H3K_COMMIT and CFG["h3k_recheck"] and mode == "nf4-bf16")   # fp16이면 위 검증이 같은 일을 했음
    threads = [threading.Thread(target=h3s_worker, args=(gi, devs[gi], models[gi][0], models[gi][1], plan[gi], errs, rchk), name=f"h3s_gpu{gi}") for gi in plan]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errs:
        for gi, (e, tb) in errs.items():
            H3["notes"].append(f"H3S GPU {gi} 스레드 실패: {type(e).__name__}: {str(e)[:200]}")
            print(f"[H3S] GPU {gi} 스레드 추적:\n{tb}", flush=True)
        okg = [gi for gi in plan if gi not in errs]
        left = [j for gi in errs for j in plan[gi] if j not in H3K_TESTS and not any((s_["seed"], s_["fold"]) == j for s_ in H3["skipped"])]
        assert okg, f"모든 GPU 스레드가 실패했습니다: {[repr(v[0])[:200] for v in errs.values()]}"
        g0 = okg[0]
        H3["notes"].append(f"H3S 이어 돌림: 실패한 GPU의 모델 {left}를 GPU {g0}에서 차례로")
        print(f"[H3S] {H3['notes'][-1]}", flush=True)
        if devs[g0].type == "cuda":
            torch.cuda.set_device(devs[g0])
        for (seed, k) in left:
            tst, rec = h3s_fold_job(g0, devs[g0], models[g0][0], models[g0][1], seed, k, False)
            rec["rescued_from"] = [gi for gi in errs if (seed, k) in plan[gi]][0]
            H3K_TESTS[(seed, k)] = tst
            H3["folds"].append(rec)
    for gi, dev in enumerate(devs):
        if dev.type == "cuda":
            H3.setdefault("peak_alloc_gib", {})[str(gi)] = torch.cuda.max_memory_allocated(dev) / 2**30
    h3s_free(models)
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    assert H3K_TESTS, "끝낸 H3m fold 모델이 없습니다."
    _seeds = sorted({s for s, _ in H3K_TESTS})
    h3m_test = np.mean([np.mean([v for (s, _), v in H3K_TESTS.items() if s == sd], axis=0) for sd in _seeds], axis=0).astype(np.float32).astype(np.float64)
    h3m_oof = _h3_oof
    H3["folds_done"] = {str(sd): sorted(k for s, k in H3K_TESTS if s == sd) for sd in _seeds}
    np.savez(WORK_DIR / "h3s_test_logits.npz", h3m_test=h3m_test, h3m_folds=np.stack(list(H3K_TESTS.values())), fold_seed=np.array([s for s, _ in H3K_TESTS]),
             fold_k=np.array([k for _, k in H3K_TESTS]), ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    print(f"[H3S] H3m 판독기 test = 시드별 fold 평균의 평균: 끝낸 모델 {H3['folds_done']}, 건너뜀 {len(H3['skipped'])}개 | NaN {int((~np.isfinite(h3m_test)).sum())} | "
          f"{elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== H3S FAIL == (H3m 추론) {type(e).__name__}: {e}", flush=True)
    raise
h3k_mark("h3m")
h3k_save()
'''


RUN = r'''# v15-H3s: H3m seed 42 fold 모델 test 추론 (학습 없음. OOF는 PC가 저장한 파일). T4 두 장에 fold 모델을 나눠 동시에 돌립니다(GPU마다 모델 하나, 스레드 하나).
# fold k는 GPU k % 장수 (두 장이면 GPU 0: fold 0·2·4, GPU 1: fold 1·3). 한 GPU의 스레드가 실패하면 그 fold 모델을 GPU 0에서 이어서 돌립니다(알림 기록).
h3k_mark("h3s_start")
holdout_idx = cv_folds[0][1]
H3S_SLOT = "__SLOT__"            # a: "lora" 자리 교체 / b: 넷째 분기 "b8"
H3K_COMMIT = H41_PROXY_ON        # 커밋 실행(공개 test 3행)에서만 검증 행 다시 계산
H3K_TESTS = {}                   # fold -> test 로짓
H3S_TOK_LOCK = threading.Lock()
if "_h3s_tokenize_all_orig" not in globals() or tokenize_all is not globals().get("_h3s_tokenize_all_wrapped"):
    _h3s_tokenize_all_orig = tokenize_all


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """train_h3.py tokenize_all(원문 그대로)을 잠금 안에서 부릅니다. 두 스레드가 TOK_CACHE(가장 최근 목록 하나)를 함께 쓰기 때문입니다."""
    with H3S_TOK_LOCK:
        return _h3s_tokenize_all_orig(tok, texts, chunk=chunk, tag=tag)


_h3s_tokenize_all_wrapped = tokenize_all


def h3s_devices():
    if CFG.get("h3s_devices"):
        return [torch.device(d) for d in CFG["h3s_devices"]]
    if torch.cuda.is_available():
        return [torch.device(f"cuda:{i}") for i in range(min(torch.cuda.device_count(), CFG["h3s_max_gpus"]))]
    return [torch.device("cpu")]


def h3s_fold_job(gi, dev, model, tok, k, first):
    """fold k 어댑터를 얹어 test 로짓(그리고 커밋 실행이면 첫 fold 모델에서 검증 행 다시 계산)을 냅니다. 기록 dict를 돌려줍니다."""
    p = h3k_paths[k]
    md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
    h3k_sync(dev)
    t0 = time.time()
    h3k_load_adapter(model, p, seed=SEED_H3M, fold=k)
    h3k_sync(dev)
    load_s = time.time() - t0
    tst, test_s = h3k_timed_predict(model, tok, dev, test.text.values, f"test_s{SEED_H3M}_fold{k}")
    assert tst.shape == (len(test), K)
    rec = dict(seed=SEED_H3M, fold=k, gpu=gi, device=str(dev), file=str(p), md5=md5, load_s=load_s, test_rows=len(test), test_s=test_s,
               zero_rows=int(BAD_LOGITS.get(f"test_s{SEED_H3M}_fold{k}", 0)), re_rows=0, re_s=None)
    if H3K_COMMIT and CFG["h3k_recheck"] and first:
        try:
            _rows = np.where(_fold_pc == k)[0]
            _re, rec["re_s"] = h3k_timed_predict(model, tok, dev, train.text.values[_rows], f"re_s{SEED_H3M}_fold{k}")
            rec.update(re_rows=int(len(_rows)), re_ba=float(balanced_accuracy_score(y[_rows], _re.argmax(1))))
            _pp = find_optional(CFG["h3k_piece"].format(k=k, seed=SEED_H3M))
            if _pp is not None:
                _pc = np.load(_pp)
                assert (_pc["idx"] == _rows).all() and int(_pc["seed"]) == SEED_H3M, "fold 조각의 행이 PC OOF의 fold 행과 다릅니다."
                _d = np.abs(_re - _pc["oof"])
                rec.update(re_top1_agree=float((_re.argmax(1) == _pc["oof"].argmax(1)).mean()), re_n_diff=int((_re.argmax(1) != _pc["oof"].argmax(1)).sum()),
                           re_maxdiff=float(_d.max()), re_meandiff=float(_d.mean()), re_ba_pc=float(balanced_accuracy_score(y[_rows], _pc["oof"].argmax(1))))
                if "test" in _pc.files and _pc["test"].shape == tst.shape and (_pc["test_ids"] == test.id.astype(str).values).all():
                    rec.update(test_top1_same=bool((_pc["test"].argmax(1) == tst.argmax(1)).all()), test_maxdiff=float(np.abs(_pc["test"] - tst).max()))
        except Exception as e:  # noqa: BLE001
            with H3S_LOCK:
                H3["notes"].append(f"H3S CHECK FAILED (검증 행 다시 계산 fold {k}, GPU {gi}): {type(e).__name__}: {str(e)[:200]}")
            print(H3["notes"][-1], flush=True)
    h3k_sync(dev)
    rec.update(fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
    print(f"[H3S] GPU {gi} ({dev}) H3m s{SEED_H3M} fold {k}: 어댑터 {Path(p).name} md5 {md5} 읽기 {load_s:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
          f"({test_s / max(len(test), 1):.4f}초/행) | 검증 행 "
          + (f"{rec['re_rows']}행 {rec['re_s']:.1f}초 ({rec['re_s'] / rec['re_rows']:.4f}초/행) BA {rec['re_ba']:.4f}"
             + (f" (PC {rec['re_ba_pc']:.4f}, 1순위 일치 {rec['re_top1_agree']:.4f}, 다른 행 {rec['re_n_diff']}, 로짓 최대 차이 {rec['re_maxdiff']:.4g})" if "re_top1_agree" in rec else "")
             if rec["re_s"] is not None else "없음")
          + f" | 모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    return tst, rec


def h3s_worker(gi, dev, model, tok, folds, errs):
    try:
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        for j, k in enumerate(folds):
            el_h = (time.time() - T0) / 3600
            mine = [f["fold_s"] for f in H3["folds"] if f["gpu"] == gi]
            avg_h = float(np.mean(mine)) / 3600 if mine else 0.0
            if j > 0 and el_h + avg_h > CFG["h3k_stop_h"]:
                with H3S_LOCK:
                    H3["skipped"].append(dict(seed=SEED_H3M, fold=k, gpu=gi, elapsed_h=el_h, avg_fold_h=avg_h))
                print(f"[H3S] SKIP GPU {gi} fold {k}: 경과 {el_h:.2f}시간 + 이 GPU의 fold 모델 평균 {avg_h:.2f}시간 > 멈춤 {CFG['h3k_stop_h']}시간", flush=True)
                continue
            tst, rec = h3s_fold_job(gi, dev, model, tok, k, j == 0)
            with H3S_LOCK:
                H3K_TESTS[k] = tst
                H3["folds"].append(rec)
            h3k_save()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errs[gi] = (e, traceback.format_exc()[-1500:])
        print(f"[H3S] GPU {gi} 스레드 예외: {type(e).__name__}: {str(e)[:300]}", flush=True)


try:
    import transformers
    device = pick_device()
    base_dir8 = h3k_find_base()
    run_h3m = base_dir8 is not None and (device.type == "cuda" or CFG["force_lora"])
    assert run_h3m, "GPU 또는 Qwen3-8B 베이스 입력이 없습니다."
    SEED_H3M = int(CFG["h3k_seeds"][0][0])
    assert len(CFG["h3k_seeds"]) == 1, CFG["h3k_seeds"]
    _oof_path = find_optional(CFG["h3k_oof_file"])
    assert _oof_path is not None, f"{CFG['h3k_oof_file']}가 입력에 없습니다."
    _z = np.load(_oof_path)
    assert (_z["ids"] == train.id.astype(str).values).all() and (_z["y"] == y).all(), "H3m OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in _z["labels"]] == LABELS, "H3m OOF의 라벨 순서가 노트북 LABELS와 다릅니다."
    _h3_oof = _z["oof"].astype(np.float64)  # ntl_eval.py가 후보 로짓을 float64로 읽으므로 같은 값이 나오게
    assert _h3_oof.shape == (len(train), K) and np.isfinite(_h3_oof).all()
    _fold_pc = _z["fold"].astype(int)
    _fold_nb = np.zeros(len(train), dtype=int)
    for _k, (_, _b) in enumerate(cv_folds):
        _fold_nb[_b] = _k
    H3["oof"] = dict(file=_oof_path.name, md5=hashlib.md5(_oof_path.read_bytes()).hexdigest(), ba=float(balanced_accuracy_score(y, _h3_oof.argmax(1))),
                     fold_same=bool((_fold_pc == _fold_nb).all()), fold_diff_rows=int((_fold_pc != _fold_nb).sum()))
    print(f"[H3S] H3m OOF {_oof_path.name} md5 {H3['oof']['md5']} | 단독 OOF BA {H3['oof']['ba']:.4f} | PC fold = 노트북 cv_folds {H3['oof']['fold_same']} "
          f"(다른 행 {H3['oof']['fold_diff_rows']})", flush=True)
    h3k_paths = {k: find_optional(CFG["h3k_seeds"][0][1].format(k=k)) for k in CFG["h3k_folds"]}
    assert all(p is not None for p in h3k_paths.values()), f"H3m fold 어댑터가 입력에 없습니다: {h3k_paths}"
    devs = h3s_devices()
    plan = {gi: [k for i, k in enumerate(CFG["h3k_folds"]) if i % len(devs) == gi] for gi in range(len(devs))}
    plan = {gi: ks for gi, ks in plan.items() if ks}
    H3["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, devices=[str(d) for d in devs], plan=plan,
                     test_rows=len(test), commit=bool(H3K_COMMIT), slot=H3S_SLOT, n_gpu=torch.cuda.device_count() if torch.cuda.is_available() else 0)
    if torch.cuda.is_available():
        H3["env"].update(gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], capability=list(torch.cuda.get_device_capability(0)))
    print("[H3S] 환경:", H3["env"], flush=True)
    models = {}
    for gi in plan:
        _dev = devs[gi]
        _mode = CFG["h3k_mode"] if _dev.type == "cuda" else "cpu"
        if _dev.type == "cuda":
            torch.cuda.set_device(_dev)
            torch.cuda.reset_peak_memory_stats(_dev)
        models[gi] = h3k_build(base_dir8, _dev, _mode)
        H3.setdefault("build", {})[str(gi)] = models[gi][2]
    if devs[0].type == "cuda":
        torch.cuda.set_device(devs[0])
    h3k_mark("h3m_ready")
    errs = {}
    threads = [threading.Thread(target=h3s_worker, args=(gi, devs[gi], models[gi][0], models[gi][1], plan[gi], errs), name=f"h3s_gpu{gi}") for gi in plan]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errs:
        for gi, (e, tb) in errs.items():
            H3["notes"].append(f"H3S GPU {gi} 스레드 실패: {type(e).__name__}: {str(e)[:200]}")
            print(f"[H3S] GPU {gi} 스레드 추적:\n{tb}", flush=True)
        ok = [gi for gi in plan if gi not in errs]
        left = [k for gi in errs for k in plan[gi] if k not in H3K_TESTS and not any(s["fold"] == k for s in H3["skipped"])]
        assert ok, f"모든 GPU 스레드가 실패했습니다: {[repr(v[0])[:200] for v in errs.values()]}"
        g0 = ok[0]
        H3["notes"].append(f"H3S 이어 돌림: 실패한 GPU의 fold {left}를 GPU {g0}에서 차례로")
        print(f"[H3S] {H3['notes'][-1]}", flush=True)
        if devs[g0].type == "cuda":
            torch.cuda.set_device(devs[g0])
        for k in left:
            tst, rec = h3s_fold_job(g0, devs[g0], models[g0][0], models[g0][1], k, False)
            rec["rescued_from"] = [gi for gi in errs if k in plan[gi]][0]
            H3K_TESTS[k] = tst
            H3["folds"].append(rec)
    for gi in plan:
        if devs[gi].type == "cuda":
            H3.setdefault("peak_alloc_gib", {})[str(gi)] = torch.cuda.max_memory_allocated(devs[gi]) / 2**30
    del models
    gc.collect()
    if torch.cuda.is_available():
        for gi in plan:
            if devs[gi].type == "cuda":
                with torch.cuda.device(devs[gi]):
                    torch.cuda.empty_cache()
        torch.cuda.set_device(device)
    assert H3K_TESTS, "끝낸 H3m fold 모델이 없습니다."
    _done = sorted(H3K_TESTS)
    h3m_test = np.mean([H3K_TESTS[k] for k in _done], axis=0).astype(np.float32).astype(np.float64)
    H3["folds_done"] = _done
    np.savez(WORK_DIR / "h3s_test_logits.npz", h3m_test=h3m_test, h3m_folds=np.stack([H3K_TESTS[k] for k in _done]), fold_k=np.array(_done),
             ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    if H3S_SLOT == "lora":
        lora_oof, lora_test = _h3_oof, h3m_test
        run_lora = True
    else:
        b8_oof, b8_test = _h3_oof, h3m_test
    print(f"[H3S] {H3S_SLOT} 자리 = H3m seed {SEED_H3M} fold 평균: 끝낸 fold {_done}, 건너뜀 {len(H3['skipped'])}개 | NaN {int((~np.isfinite(h3m_test)).sum())} | "
          f"OOF BA {balanced_accuracy_score(y, _h3_oof.argmax(1)):.4f} | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== H3S FAIL == (H3m 추론) {type(e).__name__}: {e}", flush=True)
    raise
h3k_mark("h3m")
h3k_save()
'''

# ---------------------------------------------------------------- 끝 요약 셀
SUMMARY = r'''# v15-H3s: 요약 (제출 파일 저장 뒤. 여기서 나는 오류는 제출 파일에 영향을 주지 않습니다)
h3k_mark("submission")


def h3s_final_path(G, cl=None):
    """게이트(·X 슬롯) 뒤 log 확률 → G2 중심화 → (200행 이상이면) Sinkhorn → 1순위. 6·7장 셀과 같은 식."""
    lp = G
    if CFG["use_centering"]:
        lp = center_by_cluster_gamma(lp, cl, GAMMA_FNS[CFG["center_gamma"]])
    if CFG["use_sinkhorn"] and len(lp) >= CFG["sinkhorn_min_rows"]:
        lp = sinkhorn_balance(lp, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])
    return lp.argmax(1)


def h3s_sk(G):
    return sinkhorn_balance(G, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])


# 1. 공개 test 행: 제출 경로 1순위 = 함수 경로
try:
    _p = h3s_final_path(test_lp, cl=clusters if CFG["use_centering"] else None)
    assert (_p == final_lp.argmax(1)).all(), "h3s_final_path가 6·7장 셀과 다른 1순위를 냅니다."
    H3["test"] = dict(rows=len(test), pred=[LABELS[i] for i in final_lp.argmax(1)[:20]], weights=dict(weights),
                      T={k: float(v) for k, v in dict(ng=T_NG, lora=T_LORA, deb=T_DEB if deb_oof is not None else float("nan"), b8=globals().get("T_B8", float("nan"))).items()})
    np.savez(WORK_DIR / "h3s_test_path.npz", ids=test.id.astype(str).values.astype("U"), test_lp_gate=globals().get("test_lp_gate", test_lp), test_lp=test_lp,
             pred=final_lp.argmax(1), labels=np.array(LABELS), **{f"lp_{k}": v for k, v in test_lps.items()})
    print(f"[H3S] 공개 test {len(test)}행: 1순위 {H3['test']['pred']} | 블렌드 가중치 {H3['test']['weights']} | 온도 {H3['test']['T']}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (공개 test): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)

# 2. 커널 안 OOF 점검: 서버 기대값(select_h3s.py = ntl_eval.py 클래스)과 비교
try:
    _exp = CFG["h3s_expect"]
    _r = dict(blend=float(balanced_accuracy_score(y, eval_lp_pre.argmax(1))), gate=float(balanced_accuracy_score(y, eval_lp.argmax(1))))
    _sk0 = h3s_sk(eval_lp).argmax(1)
    if "gate_x" in _exp:   # (a): 게이트 뒤 → X 슬롯(OOF 짝 점수 표, nested T) → Sinkhorn
        _r["sk_nox"] = float(balanced_accuracy_score(y, _sk0))
        _tp = find_optional(CFG["b3_x_table"])
        assert _tp is not None, f"{CFG['b3_x_table']}가 입력에 없습니다."
        _x = b3_oof_check(_tp, h3s_sk)
        _r.update(gate_x=_x["gate_x"], sk=_x["sk"])
        H3["oof_x"] = dict(T_full=_x["T_full"], T_full_cfg=CFG["b3_x_T"], T_same=bool(all(abs(_x["T_full"][n] - CFG["b3_x_T"][n]) < 1e-9 for n in NAMES)),
                           stat=_x["stat"], clusters=_x["clusters"])
        _pred = _x["pred_sk"]
    else:                  # (b): 게이트 뒤 → Sinkhorn
        _r["sk"] = float(balanced_accuracy_score(y, _sk0))
        _pred = _sk0
    _d = {k: _r[k] - _exp[k] for k in _r}
    H3["oof_check"] = dict(_r, expect={k: _exp[k] for k in _r}, diff=_d, ok=bool(max(abs(v) for v in _d.values()) <= 0.0005))
    np.savez(WORK_DIR / "h3s_oof_check.npz", ids=train.id.astype(str).values.astype("U"), y=y, pred_sk=_pred, gate_lp=eval_lp, blend_lp=eval_lp_pre)
    print(f"[H3S] OOF 점검: " + " / ".join(f"{k} {v:.6f} (기대 {_exp[k]:.6f})" for k, v in _r.items())
          + f" | 차이 최대 {max(abs(v) for v in _d.values()):.6f} ({'맞음' if H3['oof_check']['ok'] else '어긋남'}, 허용 0.0005)"
          + (f" | X 전체 OOF T {H3['oof_x']['T_full']} = 설정 {H3['oof_x']['T_same']}" if "oof_x" in H3 else ""))
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (OOF 점검): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)

# 3. 검증 행 다시 계산(GPU마다 첫 fold 모델)과 숨은 test 시간 예상, 시간 표
try:
    h3k_mark("end")
    _m, _f = H3["marks"], H3["folds"]
    _re = [f for f in _f if "re_top1_agree" in f]
    if _re:
        _n = sum(f["re_rows"] for f in _re)
        H3["recheck"] = dict(models=len(_re), rows=int(_n), top1_agree=float(sum(f["re_top1_agree"] * f["re_rows"] for f in _re) / _n),
                             n_diff=int(sum(f["re_n_diff"] for f in _re)), maxdiff=float(max(f["re_maxdiff"] for f in _re)),
                             by_gpu={str(f["gpu"]): dict(fold=f["fold"], agree=f["re_top1_agree"], s_per_row=f["re_s"] / f["re_rows"]) for f in _re})
        print(f"[H3S] 검증 행 다시 계산: fold 모델 {len(_re)}개 {_n:,}행, PC 조각과 1순위 일치 {H3['recheck']['top1_agree']:.4f} (다른 행 {H3['recheck']['n_diff']}), "
              f"로짓 최대 차이 {H3['recheck']['maxdiff']:.4g} | GPU별 {H3['recheck']['by_gpu']}")
        _plan = H3["env"]["plan"]
        _r_g = {int(g): v["s_per_row"] for g, v in H3["recheck"]["by_gpu"].items()}
        if set(_r_g) == {int(g) for g in _plan}:
            H3["rerun_est_h"] = {str(N): float(max(len(_plan[g]) * N * _r_g[int(g)] for g in _plan) / 3600) for N in (4000, 6000)}
            print(f"[H3S] 숨은 test H3m 추론 예상(GPU별 검증 행 속도 × fold 수, 동시): " + ", ".join(f"{N}행 {v:.2f}시간" for N, v in H3["rerun_est_h"].items()))
    _seg = [(k, _m[k] - _p) for _p, k in zip([0.0] + [_m[x] for x in list(_m)[:-1]], list(_m))]
    H3["segments_s"] = {k: round(v, 1) for k, v in _seg}
    H3["submission"] = dict(shape=list(submission.shape), columns=list(submission.columns), counts=submission.model.value_counts().to_dict())
    print("[H3S] 시간(분, 구간 끝 이름): " + " + ".join(f"{k} {v / 60:.1f}" for k, v in _seg) + f" = {_m['end'] / 60:.1f}")
    print(f"[H3S] H3m fold 모델 {len(_f)}개 끝냄 / {len(H3['skipped'])}개 건너뜀 | 어댑터 읽기 평균 {np.mean([f['load_s'] for f in _f]) if _f else float('nan'):.1f}초 | "
          f"알림 {len(H3['notes'])}개 {H3['notes']}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3S CHECK FAILED (시간 표): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
h3k_save()
print("== H3S DONE ==", flush=True)
'''


def build(variant):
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

    assert len(cells) == 36 and get(0).startswith("> **v14-H41 · v11 + LoRA test 로짓 출처를") and get(8).startswith("import gc, glob, json")
    assert get(10).startswith("COMP = locate_competition_dir()") and get(16).startswith("FUNCTION_WORDS = set(") and get(18).startswith("import torch")
    assert get(19).startswith("holdout_idx = cv_folds[0][1]") and get(22).startswith("deb_oof, deb_test = None, None") and get(26).startswith("from scipy.special import log_softmax")
    assert get(34).startswith("submission = pd.DataFrame(")
    if variant == "a":
        head = ("> **v15-H3s(a) · H3m 교체 제출 커널: v15의 lora 자리(Qwen3-4B fold 평균)를 H3m(Qwen3-8B-Base 앞 18층 L18A, 풀 전체 Stage 1, 우리가 PC에서 학습) "
                "seed 42 fold 5개 평균으로 바꾸고(bitsandbytes nf4, 계산 bf16 = PC 학습 설정, T4 두 장에 fold를 나눠 동시에), 게이트 뒤에 clean3 교차 인코더(세 시드 s 평균)로 "
                f"X 슬롯을 재분배합니다(β 0.5, T {CONF['a']['T_full']}). 블렌드 0.2 / 0.6 / 0.2, 회사 게이트, G2 중심화, Sinkhorn은 v15 그대로입니다.**\n>\n")
    elif variant == "b2":
        head = ("> **v15-H3s(b′) · H3m 판독기 앙상블 제출 커널 (E1 (iv-ii)): v15의 LoRA 자리를 4B fold 평균(v15 셀 그대로)과 H3m(Qwen3-8B-Base 앞 18층 L18A, 우리가 PC에서 학습) "
                "두 시드 fold 10개 평균의 log 확률 가중 평균(0.2 / 0.8, 다시 정규화, 게이트 입력도 섞은 값)으로 바꾸고, 게이트 뒤에 clean3 교차 인코더로 X 슬롯을 재분배합니다. "
                "H3m은 bitsandbytes nf4이고, 커널 첫 부분에서 계산 fp16을 검증 행으로 재서 일치 98% 이상이면 fp16 모델 10개, 아니면 bf16 seed 42 모델 5개(E1 (iv-i))로 자동 대체합니다. "
                "T4 두 장에 모델을 나눠 동시에 돌립니다. 블렌드 0.2 / 0.6 / 0.2, 회사 게이트, G2 중심화, Sinkhorn은 v15 그대로입니다.**\n>\n")
    else:
        head = ("> **v15-H3s(b) · H3m 더하기 제출 커널: v15 그대로(4B LoRA fold 평균 포함)에 H3m(Qwen3-8B-Base 앞 18층 L18A, 우리가 PC에서 학습) seed 42 fold 5개 평균을 "
                f"넷째 분기로 더합니다(몫 {CONF['b']['w']}, lora 0.6에서 떼어 옴 = ng 0.2 / lora 0.3 / H3m 0.3 / deb 0.2. bitsandbytes nf4, 계산 bf16, T4 두 장에 fold를 나눠 동시에). "
                "회사 게이트(입력은 v15 세 분기), G2 중심화, Sinkhorn은 v15 그대로입니다.**\n>\n")
    put(0, head + "> 만든 스크립트: `analysis_v15/H3s_kernel/make_h3s_kernel.py`. 설계: `analysis_v15/H3s_kernel/design.md`.\n>\n> ---\n>\n" + get(0))
    # 셀 8
    sub(8, "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n)\n",
        "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n" + cfg_block(variant) + ")\n")
    sub(8, 'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n',
        'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n' + HELPERS + (HELPERS_A if variant in ("a", "b2") else ""))
    # 셀 10 끝, 16 끝, 22 끝
    put(10, get(10).rstrip("\n") + "\n" + NF4_CHECK)
    put(16, get(16).rstrip("\n") + '\nh3k_mark("ngram")  # v15-H3s\n')
    put(22, get(22).rstrip("\n") + '\nh3k_mark("deberta")  # v15-H3s\n')
    run = RUN_B2 if variant == "b2" else RUN.replace("__SLOT__", "lora" if variant == "a" else "b8")
    if variant == "a":
        put(18, READER)
        put(19, run)
        inserts = {26: [new_cell("markdown", B3K_CELLS[29]), new_cell("code", B3K_CELLS[30]), new_cell("code", B3K_CELLS[31])]}
    elif variant == "b2":
        # 셀 24: LoRA 자리 = 판독기 앙상블 (tools/eval/ntl_eval.py --readers config()와 같은 식: lsm(Σ w_i · lsm(raw_i, T_i)), 게이트 입력도 이 값)
        sub(24, '    oof_lps["lora"], test_lps["lora"] = lora_lp, lora_test_lp\n    print("LoRA 온도:", T_LORA)\n',
            '    oof_lps["lora"], test_lps["lora"] = lora_lp, lora_test_lp\n    print("LoRA 온도:", T_LORA)\n'
            '    # v15-H3s(b′): LoRA 자리 = 4B·H3m 판독기 log 확률(각자 OOF 온도)의 가중 평균을 다시 정규화 (E1 ntl_eval --readers, 게이트 입력 mix)\n'
            '    T_H3M = best_temperature(h3m_oof, y)\n'
            '    _w8 = CFG["h3s_mix_w8"]\n'
            '    lora_lp = log_softmax_np((1 - _w8) * lora_lp + _w8 * log_softmax_np(h3m_oof, T_H3M))\n'
            '    lora_test_lp = log_softmax_np((1 - _w8) * lora_test_lp + _w8 * log_softmax_np(h3m_test, T_H3M))\n'
            '    oof_lps["lora"], test_lps["lora"] = lora_lp, lora_test_lp\n'
            '    H3["mix"] = dict(w8=_w8, T_4B=float(T_LORA), T_H3M=float(T_H3M))\n'
            '    print(f"LoRA 자리 = 판독기 앙상블 4B {1 - _w8:.1f} / H3m {_w8:.1f} (H3m 온도 {T_H3M}, 구성 {H3.get(\'pick\')})")\n')
        put(24, get(24).rstrip("\n") + '\nH3["weights"] = dict(weights)  # v15-H3s\n')
        md = ("## 4-2b. H3m 판독기 (v15-H3s(b′))\n\nQwen3-8B-Base 앞 18층(L18A)에 H3m fold 어댑터를 얹어 test 로짓을 내고 시드별 fold 평균의 평균을 냅니다. OOF는 PC가 저장한 OOF입니다. "
              "계산 dtype(fp16 / bf16)과 구성(두 시드 10개 / seed 42 5개)은 이 셀 첫 부분의 검증 행 일치와 시간 예상으로 고릅니다. "
              "판독기 함수 이름(predict_logits 등)이 4B 셀과 같아서, 4B LoRA·DeBERTa 셀이 모두 끝난 뒤 여기서 정의합니다. 4B와 섞는 것은 5장 블렌드 셀입니다.\n")
        inserts = {22: [new_cell("markdown", md), new_cell("code", READER), new_cell("code", run)],
                   26: [new_cell("markdown", B3K_CELLS[29]), new_cell("code", B3K_CELLS[30]), new_cell("code", B3K_CELLS[31])]}
    else:
        # 셀 24: make_b3k_kernel.py의 치환 그대로 (몫 이름 b3_w), 기록만 H3으로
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
        put(24, get(24).rstrip("\n") + '\nH3["weights"] = dict(weights)  # v15-H3s\n')
        md = ("## 4-2b. H3m 넷째 분기 (v15-H3s(b))\n\nQwen3-8B-Base 앞 18층(L18A)에 H3m seed 42 fold 어댑터 5개를 얹어 test 로짓을 내고 평균합니다. OOF는 PC가 저장한 seed 42 OOF입니다. "
              "판독기 함수 이름(predict_logits 등)이 4B 셀과 같아서, 4B LoRA·DeBERTa 셀이 모두 끝난 뒤 여기서 정의합니다.\n")
        inserts = {22: [new_cell("markdown", md), new_cell("code", READER), new_cell("code", run)]}
    inserts[34] = [new_cell("code", SUMMARY)]
    for at in sorted(inserts, reverse=True):
        for j, c in enumerate(inserts[at]):
            cells.insert(at + 1 + j, c)
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
            c["outputs"], c["execution_count"] = [], None
    kdir = HERE / f"kernel_{variant}"
    kdir.mkdir(parents=True, exist_ok=True)
    kid = f"{C.OWN}/ntl-v15-h3s-{variant}"
    path = kdir / f"ntl-v15-h3s-{variant}.ipynb"
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n######## ({variant}) 저장: {path.relative_to(ROOT)} md5 {C.md5(path)} | 셀 {len(cells)}개")
    # 메타데이터
    meta_src = json.load(open(META_SRC, encoding="utf-8"))
    meta = json.loads(json.dumps(meta_src))
    meta.update(id=kid, title=kid.split("/")[1], code_file=path.name)
    ds = [f"{C.OWN}/ntl-open-pool-20261118"] + ([f"{C.OWN}/ntl-lora-weights-v9-fullpool"] if variant in ("b", "b2") else []) + [f"{C.OWN}/ntl-deberta-v11h4", f"{C.OWN}/ntl-v15-h3k-weights"] \
        + ([f"{C.OWN}/ntl-v15-h3s-xenc"] if variant in ("a", "b2") else [])
    meta["dataset_sources"] = ds
    meta["kernel_sources"] = []
    meta["model_sources"] = ([BASE4] if variant in ("b", "b2") else []) + [C.BASE_MODEL]
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["competition_sources"] == ["name-that-llm"]
    assert all(d.split("/")[0] == C.OWN for d in meta["dataset_sources"]), "우리 계정 밖의 dataset 입력이 있습니다."
    assert all(m.startswith("qwen-lm/qwen-3/Transformers/") for m in meta["model_sources"]), "Qwen 공식 원본 밖의 model 입력이 있습니다."
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print("v15 커널 메타데이터 대비 바뀐 키:", sorted(k for k in set(meta) | set(meta_src) if meta.get(k) != meta_src.get(k)))
    # v15 대비 셀 목록
    added = {id(c) for at in inserts for c in inserts[at]}
    rest = [c for c in cells if id(c) not in added]
    assert len(rest) == 36
    changed, md_changed = [], []
    for i, (a, b) in enumerate(zip(src["cells"], rest)):
        if a["source"] != b["source"]:
            (changed if b["cell_type"] == "code" else md_changed).append(i)
            if i not in (18, 19):
                d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
                print(f"-- v15 셀 {i} diff\n" + "\n".join(d[2:]))
    new_at = sorted(i for i, c in enumerate(cells) if id(c) in added)
    print(f"== ({variant}) v15 대비 바뀐 코드 셀 {changed}, 마크다운 {md_changed}, 새 셀 위치(새 번호) {new_at}")
    want = [8, 10, 16, 18, 19, 22] if variant == "a" else [8, 10, 16, 22, 24]
    assert changed == want and md_changed == [0], (changed, md_changed)
    same = [i for i in ((24, 26, 30, 32, 34) if variant == "a" else (18, 19, 21, 26, 30, 32, 34)) if src["cells"][i]["source"] == rest[i]["source"]]
    assert len(same) == (5 if variant == "a" else 7), same
    print(f"v15와 한 글자도 같은 셀: {same}")
    if variant in ("a", "b2"):
        for j, c in enumerate(inserts[26]):
            assert "".join(c["source"]) == B3K_CELLS[29 + j]
        print("X 슬롯 셀 세 개 = B3k 노트북 셀 29·30·31 원문")
    return path


paths = [build("a"), build("b"), build("b2")]
assert SRC.read_bytes() == src_bytes and B3K.read_bytes() == b3k_bytes, "원본 노트북이 바뀌었습니다."
print("\nv15 커널 노트북 md5 (바꾸지 않음):", hashlib.md5(src_bytes).hexdigest(), "| B3k 노트북 md5:", hashlib.md5(b3k_bytes).hexdigest(), "| train_h3.py md5", C.md5(C.TRAIN_H3))
print("make_h3s_kernel 끝")
