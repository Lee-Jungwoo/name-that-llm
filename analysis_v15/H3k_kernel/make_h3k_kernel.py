"""v15-H3k 제출 커널 만들기: v15 커널의 lora 자리(Qwen3-4B fold 평균)를 H3m(Qwen3-8B-Base 앞 18층 L18A) fold 평균으로 바꿉니다 (design.md 4 ~ 6장).

바탕: analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb (v15 커널, 읽기만. 끝에서 md5 확인). B3k 커널(analysis_v15/B3k_kernel)의
시간 멈춤·대리 경로·끝 요약 틀을 옮겼습니다(B3k 노트북도 읽기만).
바꾸는 것:
  셀 0   머리말
  셀 8   CFG(8B만, H3k 설정 키), 기록 도우미(H3, h3k_mark, h3k_save)
  셀 10  대리 행을 대리 표본(h3k_proxy_saved.npz의 ids 순서: H41 2,700행 + R7 새 행)으로
  셀 16  끝에 구간 표시
  셀 18  통째로 H3m 판독기 정의 (h3k_common.reader_source: train_h3.py 원문 + Kaggle용 몸통 읽기)
  셀 19  통째로 H3k 실행 (PC OOF 읽기, fold 모델마다 test·대리·검증 행 다시 계산, 시간 멈춤)
  셀 22  끝의 대리 로짓 저장을 H3k 이름으로
  새 셀  셀 34 뒤 끝 요약 (대리 test 경로, 커널 안 OOF 점검, 시간 표, 끝 표시)
블렌드(24), 회사 게이트(26), 중심화(30), Sinkhorn(32), 제출(34), n-gram(16 본문), DeBERTa(21·22 본문)는 v15와 같습니다.

사용: .venv/bin/python -I analysis_v15/H3k_kernel/make_h3k_kernel.py > analysis_v15/H3k_kernel/logs/make_h3k_kernel.log
  -> analysis_v15/H3k_kernel/kernel/ntl-v15-h3k.ipynb, kernel/kernel-metadata.json   (설정은 h3k_config.json)
"""
import ast
import difflib
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import h3k_common as C  # noqa: E402

SRC = ROOT / "analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb"
META_SRC = ROOT / "analysis_v14/H41_test_folds/kernel/kernel-metadata.json"
B3K = ROOT / "analysis_v15/B3k_kernel/kernel/ntl-v15-b3k.ipynb"
KERNEL = HERE / "kernel/ntl-v15-h3k.ipynb"
META = HERE / "kernel/kernel-metadata.json"
KID = f"{C.OWN}/ntl-v15-h3k"
CONF = json.loads((HERE / "h3k_config.json").read_text(encoding="utf-8"))
assert CONF["mode"] in ("fp16", "nf4-fp16", "nf4-bf16"), CONF["mode"]
assert CONF["proxy_set"] in ("B", "B1", "H41"), CONF["proxy_set"]

src_bytes, b3k_bytes = SRC.read_bytes(), B3K.read_bytes()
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

# ---------------------------------------------------------------- 셀 0
put(0, "> **v15-H3k · H3m 제출 커널: v15의 lora 자리(Qwen3-4B fold 평균)를 Qwen3-8B-Base 앞 18층 L18A(H3m, 풀 전체 Stage 1, 우리가 PC에서 학습) "
    f"fold 평균으로 바꿉니다. 추론 방식 `{CONF['mode']}`, 시드 {[s for s, _ in CONF['seeds']]}. 블렌드 0.2 / 0.6 / 0.2, 회사 게이트, G2 중심화, Sinkhorn은 v15 그대로입니다.**\n>\n"
    "> 만든 스크립트: `analysis_v15/H3k_kernel/make_h3k_kernel.py`. 설계: `analysis_v15/H3k_kernel/design.md`.\n>\n> ---\n>\n" + get(0))

# ---------------------------------------------------------------- 셀 8
sub(8, '    base_preference=["4b-base", "8b-base", "1.7b-base", "0.6b-base"],\n',
    '    base_preference=["8b-base"],  # v15-H3k: Qwen3-8B-Base만\n')
_extra = {k: v for k, v in C.READER_CFG.items()
          if k not in ("keep_layers", "depths", "lora_r", "lora_alpha", "lora_dropout", "max_len", "echo_input", "lora_pool_mode")}
sub(8, "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n)\n",
    "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n"
    "    # v15-H3k: lora 자리 = H3m L18A (analysis_v15/H3k_kernel/design.md). 구조 값은 train_h3.py STRUCTS[\"L18A\"]·CFG와 같음\n"
    + "".join(f"    {k}={v!r},\n" for k, v in _extra.items())
    + f"    h3k_mode={CONF['mode']!r},          # 추론 방식 (design.md 3장 규칙으로 고름): fp16 / nf4-fp16 / nf4-bf16\n"
    f"    h3k_seeds={CONF['seeds']!r},  # [Stage 2 시드, fold 어댑터 파일 이름]\n"
    f"    h3k_folds={CONF['folds']!r},  # 시드마다 쓰는 fold (시간 규칙으로 줄일 때만 바뀜)\n"
    f"    h3k_oof_file={CONF['oof_file']!r},  # PC가 저장한 OOF 로짓 (온도·게이트·OOF 점검에 씀. 커널에서 다시 계산하지 않음)\n"
    '    h3k_piece="ntl_lora_v15h3_oof_fold{k}_s{seed}.npz",  # 시드별 fold 조각 (커밋 실행의 검증 행 다시 계산과 비교)\n'
    "    h3k_stop_h=8.0,              # fold 모델 시작 전 '경과 + fold 모델 평균 시간'이 이 값을 넘으면 남은 fold 모델을 건너뜀 (첫 모델은 항상 돌림)\n"
    f"    h3k_commit_stop_h={CONF['commit_stop_h']!r},       # 커밋 실행에서만: 넘길 것 같으면 남은 대리 계산과 검증 행 다시 계산을 끔 (Kaggle GPU 사용량 묶기)\n"
    f"    h3k_proxy_set={CONF['proxy_set']!r},           # 대리 표본: B = H41 2,700행 + R7 새 행 전부, B1 = H41 + 새 행 단 1, H41 = H41 2,700행\n"
    '    h3k_px_saved="h3k_proxy_saved.npz",  # 대리 행의 v15 분기 저장 로짓 (우리 커널 R7·B3k 출력)\n'
    "    h3k_recheck=True,            # 커밋 실행에서만: fold k 모델로 fold k 검증 행을 다시 계산해 PC OOF와 비교 (기록만)\n"
    f"    h3k_expect={CONF['expect']!r},  # 서버 OOF 기대값 (ntl_eval.py 교체 lora, local_check.py)\n"
    ")\n")
sub(8, 'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n',
    'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n'
    '\n# v15-H3k: 기록. marks = 노트북 시작부터 구간 끝까지의 초. h3k_report.json으로 저장\n'
    'H3 = dict(marks={}, folds=[], skipped=[], notes=[], rerun="KAGGLE_IS_COMPETITION_RERUN" in os.environ)\n'
    '\n\n'
    'def h3k_mark(name):\n'
    '    H3["marks"][name] = round(time.time() - T0, 1)\n'
    '    print(f"[H3K] 구간 끝 {name}: {H3[\'marks\'][name]:.0f}초 ({(time.time() - T0) / 60:.1f}분)", flush=True)\n'
    '\n\n'
    'def h3k_save():\n'
    '    with open(WORK_DIR / "h3k_report.json", "w", encoding="utf-8") as f:\n'
    '        json.dump(H3, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))\n')

# ---------------------------------------------------------------- 셀 10: 대리 표본
OLD10 = '''        _h41_path = find_optional("h41_proxy.parquet")
        if _h41_path is None:
            print("H41 대리: 입력에 h41_proxy.parquet이 없어 대리 계산을 건너뜁니다.")
        else:
            H41_PROXY = pd.read_parquet(_h41_path)
            H41_PROXY["text"] = H41_PROXY["text"].fillna("").astype(str)
            print(f"H41 대리: {_h41_path}, {len(H41_PROXY):,}행, 라벨 {H41_PROXY.model.nunique()}개")
'''
NEW10 = '''        # v15-H3k: 대리 표본 = 저장 로짓 파일(h3k_proxy_saved.npz)의 행 가운데 h3k_proxy_set이 고른 것. 본문은 h41_proxy.parquet + r7_proxy.parquet에서 id로 찾음
        _sv_path = find_optional(CFG["h3k_px_saved"])
        _h41_path, _r7_path = find_optional("h41_proxy.parquet"), find_optional("r7_proxy.parquet")
        if _sv_path is None or _h41_path is None:
            print("H3K 대리: 입력에 저장 로짓 또는 h41_proxy.parquet이 없어 대리 계산을 건너뜁니다.")
        else:
            _sv = np.load(_sv_path)
            _keep = dict(B=np.ones(len(_sv["ids"]), dtype=bool), B1=(_sv["part"] == 0) | (_sv["tier"] == 1), H41=_sv["part"] == 0)[CFG["h3k_proxy_set"]]
            _frames = [pd.read_parquet(_h41_path)[["id", "text", "model"]]] + ([pd.read_parquet(_r7_path)[["id", "text", "model"]]] if _r7_path is not None else [])
            _all = pd.concat(_frames, ignore_index=True)
            _all["id"] = _all["id"].astype(str)
            assert _all.id.is_unique, "대리 행 id가 겹칩니다."
            H41_PROXY = _all.set_index("id").loc[_sv["ids"][_keep]].reset_index()
            H41_PROXY["text"] = H41_PROXY["text"].fillna("").astype(str)
            assert (H41_PROXY.model.map(L2I).values == _sv["y"][_keep]).all(), "대리 행 라벨이 저장 로짓 파일과 다릅니다."
            H3K_SAVED = {k: (_sv[k][:, _keep] if k == "lora4_folds" else _sv[k][_keep]) for k in ("ids", "y", "part", "tier", "ng", "deb", "lora4_folds", "G3")}
            H3K_SAVED.update(lora4_oof=_sv["lora4_oof"], oof_ids=_sv["oof_ids"], set=CFG["h3k_proxy_set"], rows_all=int(len(_keep)))
            for _k in ("clusters", "pred_v15"):  # 표본 전체(B) 또는 H41 행만일 때는 R7·B3k 커널이 저장한 묶음과 v15 경로 1순위를 그대로 씀
                _name = {"B": f"{_k}_B", "H41": f"{_k}_H41"}.get(CFG["h3k_proxy_set"])
                H3K_SAVED[_k] = _sv[_name] if _name in _sv.files else None
            print(f"H3K 대리: {_sv_path.name} {len(_keep):,}행 중 표본 {CFG['h3k_proxy_set']} {len(H41_PROXY):,}행 (H41 {int((H3K_SAVED['part'] == 0).sum()):,} + 새 행 "
                  f"{int((H3K_SAVED['part'] == 1).sum()):,}), 라벨 {H41_PROXY.model.nunique()}개 | 저장 묶음 {'있음' if H3K_SAVED['clusters'] is not None else '없음'}")
'''
sub(10, OLD10, NEW10)
sub(10, "H41_PROXY, H41_PX, H41_LORA_FOLDS = None, {}, []\n", "H41_PROXY, H41_PX, H41_LORA_FOLDS = None, {}, []\nH3K_SAVED = None  # v15-H3k: 대리 행의 저장 로짓\n")

# ---------------------------------------------------------------- 셀 16 끝
put(16, get(16).rstrip("\n") + '\nh3k_mark("ngram")  # v15-H3k\n')

# ---------------------------------------------------------------- 셀 18: 판독기 정의
put(18, C.reader_source())

# ---------------------------------------------------------------- 셀 19: 실행
NEW19 = '''# v15-H3k: lora 자리 = H3m fold 모델 평균 (학습 없음. OOF는 PC가 저장한 파일)
holdout_idx = cv_folds[0][1]  # v3(fold 0 홀드아웃)과 비교할 때 씁니다.
lora_oof, lora_test = None, None
device = pick_device()
base_dir = h3k_find_base()
run_lora = CFG["use_lora"] and base_dir is not None and (device.type == "cuda" or CFG["force_lora"])
print(f"device={device}, base={base_dir}, LoRA 실행={run_lora}")
H3K_COMMIT = H41_PROXY_ON          # 커밋 실행(공개 test 3행)에서만 대리 계산·검증 행 다시 계산
H3K_TESTS, H3K_PX = {}, {}         # (시드, fold) -> test 로짓 / 대리 행 로짓
H3K_PX_ON = H41_PROXY is not None


def h3k_seed_mean(d):
    """(시드, fold) -> 로짓 dict를 시드마다 fold 평균한 뒤 시드 평균합니다 (h3m2_mean.py의 test와 같은 식)."""
    seeds = sorted({s for s, _ in d})
    return np.mean([np.mean([v for (s, _), v in d.items() if s == sd], axis=0) for sd in seeds], axis=0).astype(np.float32)


try:
    import transformers
    assert run_lora, "GPU 또는 Qwen3-8B 베이스 입력이 없습니다."
    h3k_mode = CFG["h3k_mode"] if device.type == "cuda" else "cpu"
    _oof_path = find_optional(CFG["h3k_oof_file"])
    assert _oof_path is not None, f"{CFG['h3k_oof_file']}가 입력에 없습니다."
    _z = np.load(_oof_path)
    assert (_z["ids"] == train.id.astype(str).values).all() and (_z["y"] == y).all(), "H3m OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in _z["labels"]] == LABELS, "H3m OOF의 라벨 순서가 노트북 LABELS와 다릅니다."
    # float64로 둡니다: tools/eval/ntl_eval.py가 후보 로짓을 float64로 읽어 log-softmax를 계산하므로 같은 값이 나오게(게이트 특화 분류기는 입력의 1e-7 차이에도 흔들림)
    _h3_oof = _z["oof"].astype(np.float64)
    assert _h3_oof.shape == (len(train), K) and np.isfinite(_h3_oof).all()
    _fold_pc = _z["fold"].astype(int)
    _fold_nb = np.zeros(len(train), dtype=int)
    for _k, (_, _b) in enumerate(cv_folds):
        _fold_nb[_b] = _k
    H3["oof"] = dict(file=_oof_path.name, md5=hashlib.md5(_oof_path.read_bytes()).hexdigest(), ba=float(balanced_accuracy_score(y, _h3_oof.argmax(1))),
                     fold_same=bool((_fold_pc == _fold_nb).all()), fold_diff_rows=int((_fold_pc != _fold_nb).sum()))
    print(f"[H3K] H3m OOF {_oof_path.name} md5 {H3['oof']['md5']} | 단독 OOF BA {H3['oof']['ba']:.4f} | PC fold = 노트북 cv_folds {H3['oof']['fold_same']} "
          f"(다른 행 {H3['oof']['fold_diff_rows']})", flush=True)
    h3k_paths = {(seed, k): find_optional(pat.format(k=k)) for seed, pat in CFG["h3k_seeds"] for k in CFG["h3k_folds"]}
    assert all(p is not None for p in h3k_paths.values()), f"H3m fold 어댑터가 입력에 없습니다: {h3k_paths}"
    H3["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, device=str(device), mode=h3k_mode,
                     test_rows=len(test), proxy_rows=len(H41_PROXY) if H41_PROXY is not None else 0, commit=bool(H3K_COMMIT))
    if device.type == "cuda":
        H3["env"].update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                         gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30, n_gpu=torch.cuda.device_count())
    print("[H3K] 환경:", H3["env"], flush=True)
    model, tok, _info = h3k_build(base_dir, device, h3k_mode)
    H3["build"] = _info
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    h3k_mark("lora_ready")
    _order = [(seed, k) for k in CFG["h3k_folds"] for seed, _ in CFG["h3k_seeds"]]  # fold 0(시드들) → fold 1(시드들) → …
    for _i, (seed, k) in enumerate(_order):
        el_h = (time.time() - T0) / 3600
        avg_h = float(np.mean([f["fold_s"] for f in H3["folds"]])) / 3600 if H3["folds"] else 0.0
        if _i > 0 and el_h + avg_h > CFG["h3k_stop_h"]:
            H3["skipped"].append(dict(seed=seed, fold=k, elapsed_h=el_h, avg_fold_h=avg_h))
            print(f"[H3K] SKIP H3m s{seed} fold {k}: 경과 {el_h:.2f}시간 + fold 모델 평균 {avg_h:.2f}시간 > 멈춤 {CFG['h3k_stop_h']}시간", flush=True)
            h3k_save()
            continue
        p = h3k_paths[(seed, k)]
        md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
        h3k_sync(device)
        t0 = time.time()
        h3k_load_adapter(model, p, seed=seed, fold=k)
        h3k_sync(device)
        load_s = time.time() - t0
        tst, test_s = h3k_timed_predict(model, tok, device, test.text.values, f"test_s{seed}_fold{k}")
        assert tst.shape == (len(test), K)
        H3K_TESTS[(seed, k)] = tst
        rec = dict(seed=seed, fold=k, file=str(p), md5=md5, load_s=load_s, test_rows=len(test), test_s=test_s,
                   zero_rows=int(BAD_LOGITS.get(f"test_s{seed}_fold{k}", 0)), proxy_rows=0, proxy_s=None, re_rows=0, re_s=None)
        # 대리 행 (커밋 실행에서만, 실패해도 제출 경로는 그대로)
        _px_est = max([f["proxy_s"] for f in H3["folds"] if f["proxy_s"]], default=0.0)
        if H3K_PX_ON and (time.time() - T0 + _px_est) / 3600 > CFG["h3k_commit_stop_h"]:
            H3K_PX_ON = False
            H3["notes"].append(f"대리 계산 끔: H3m s{seed} fold {k}에서 커밋 멈춤 {CFG['h3k_commit_stop_h']}시간을 넘길 것 같음")
            print(f"[H3K] {H3['notes'][-1]}", flush=True)
        if H3K_PX_ON:
            try:
                _px, rec["proxy_s"] = h3k_timed_predict(model, tok, device, H41_PROXY.text.values, f"proxy_s{seed}_fold{k}")
                assert _px.shape == (len(H41_PROXY), K)
                H3K_PX[(seed, k)] = _px
                rec["proxy_rows"] = len(H41_PROXY)
            except Exception as e:  # noqa: BLE001
                H3K_PX_ON = False
                H3["notes"].append(f"H3K PROXY FAILED (H3m s{seed} fold {k}): {type(e).__name__}: {str(e)[:200]}")
                print(H3["notes"][-1], flush=True)
        # fold k 검증 행 다시 계산 (커밋 실행에서만, 기록만): PC가 저장한 그 시드의 fold 조각과 비교
        if H3K_COMMIT and CFG["h3k_recheck"] and (time.time() - T0) / 3600 < CFG["h3k_commit_stop_h"]:
            try:
                _rows = np.where(_fold_pc == k)[0]
                _re, rec["re_s"] = h3k_timed_predict(model, tok, device, train.text.values[_rows], f"re_s{seed}_fold{k}")
                rec.update(re_rows=int(len(_rows)), re_ba=float(balanced_accuracy_score(y[_rows], _re.argmax(1))))
                _pp = find_optional(CFG["h3k_piece"].format(k=k, seed=seed))
                if _pp is not None:
                    _pc = np.load(_pp)
                    assert (_pc["idx"] == _rows).all() and int(_pc["seed"]) == seed, "fold 조각의 행이 PC OOF의 fold 행과 다릅니다."
                    _d = np.abs(_re - _pc["oof"])
                    rec.update(re_top1_agree=float((_re.argmax(1) == _pc["oof"].argmax(1)).mean()), re_n_diff=int((_re.argmax(1) != _pc["oof"].argmax(1)).sum()),
                               re_maxdiff=float(_d.max()), re_meandiff=float(_d.mean()), re_ba_pc=float(balanced_accuracy_score(y[_rows], _pc["oof"].argmax(1))))
                    if "test" in _pc.files and _pc["test"].shape == tst.shape and (_pc["test_ids"] == test.id.astype(str).values).all():
                        rec.update(test_top1_same=bool((_pc["test"].argmax(1) == tst.argmax(1)).all()), test_maxdiff=float(np.abs(_pc["test"] - tst).max()))
            except Exception as e:  # noqa: BLE001
                H3["notes"].append(f"H3K CHECK FAILED (검증 행 다시 계산 s{seed} fold {k}): {type(e).__name__}: {str(e)[:200]}")
                print(H3["notes"][-1], flush=True)
        h3k_sync(device)
        rec.update(fold_s=time.time() - t0, elapsed_min=(time.time() - T0) / 60)
        H3["folds"].append(rec)
        h3k_save()
        print(f"[H3K] H3m s{seed} fold {k}: 어댑터 {Path(p).name} md5 {md5} 읽기 {load_s:.1f}초 | test {len(test)}행 {test_s:.1f}초 "
              f"({test_s / max(len(test), 1):.4f}초/행) | 대리 "
              + (f"{rec['proxy_rows']}행 {rec['proxy_s']:.1f}초 ({rec['proxy_s'] / rec['proxy_rows']:.4f}초/행)" if rec["proxy_s"] is not None else "없음")
              + " | 검증 행 "
              + (f"{rec['re_rows']}행 {rec['re_s']:.1f}초 ({rec['re_s'] / rec['re_rows']:.4f}초/행) BA {rec['re_ba']:.4f}"
                 + (f" (PC {rec['re_ba_pc']:.4f}, 1순위 일치 {rec['re_top1_agree']:.4f}, 로짓 최대 차이 {rec['re_maxdiff']:.4g})" if "re_top1_agree" in rec else "")
                 if rec["re_s"] is not None else "없음")
              + f" | 모델 합 {rec['fold_s']:.1f}초 | {elapsed()}", flush=True)
    if device.type == "cuda":
        H3["infer_peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
        H3["infer_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        print(f"[H3K] 추론 구간 GPU 메모리 최대 할당 {H3['infer_peak_alloc_gib']:.2f}GiB / 예약 {H3['infer_peak_reserved_gib']:.2f}GiB")
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    assert H3K_TESTS, "끝낸 H3m fold 모델이 없습니다."
    lora_oof, lora_test = _h3_oof, h3k_seed_mean(H3K_TESTS).astype(np.float64)
    H3["folds_done"] = {str(seed): sorted(k for s, k in H3K_TESTS if s == seed) for seed, _ in CFG["h3k_seeds"]}
    np.savez(WORK_DIR / "h3k_test_logits.npz", lora_test=lora_test, lora_folds=np.stack(list(H3K_TESTS.values())),
             fold_seed=np.array([s for s, _ in H3K_TESTS]), fold_k=np.array([k for _, k in H3K_TESTS]),
             ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS))
    print(f"[H3K] lora 자리 test 로짓: 끝낸 fold 모델 {H3['folds_done']}, 건너뜀 {len(H3['skipped'])}개 | NaN {int((~np.isfinite(lora_test)).sum())} | "
          f"LoRA OOF BA: {balanced_accuracy_score(y, lora_oof.argmax(1)):.4f} (fold 0: {balanced_accuracy_score(y[holdout_idx], lora_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
except Exception as e:  # noqa: BLE001
    print(f"== H3K FAIL == (lora 자리) {type(e).__name__}: {e}", flush=True)
    raise
h3k_mark("lora")
h3k_save()
'''
put(19, NEW19)

# ---------------------------------------------------------------- 셀 22 끝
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
NEW22 = '''# v15-H3k: 대리 행 로짓 저장 (커밋 실행에서만). h3m_folds는 끝낸 (시드, fold) 순서
if H41_PROXY is not None:
    try:
        _px = {k: v for k, v in H41_PX.items() if k in ("ng", "deb")}
        if H3K_PX:
            _px.update(h3m_folds=np.stack(list(H3K_PX.values())), h3m_seed=np.array([s for s, _ in H3K_PX]), h3m_k=np.array([k for _, k in H3K_PX]))
        np.savez(WORK_DIR / "h3k_proxy_logits.npz", ids=H41_PROXY.id.astype(str).values.astype("U"), y=H41_PROXY.model.map(L2I).values,
                 labels=np.array(LABELS), **_px)
        print(f"H3K 대리 저장: {WORK_DIR / 'h3k_proxy_logits.npz'} | {len(H41_PROXY):,}행, "
              + ", ".join(f"{k} {v.shape}" for k, v in _px.items()) + f" | {elapsed()}")
    except Exception as e:  # noqa: BLE001
        H3["notes"].append(f"H3K PROXY FAILED (저장): {type(e).__name__}: {e}")
        print(H3["notes"][-1])
h3k_mark("deberta")  # v15-H3k
'''
sub(22, OLD22, NEW22)

# ---------------------------------------------------------------- 새 셀: 끝 요약
SUMMARY = '''# v15-H3k: 요약 (제출 파일 저장 뒤. 여기서 나는 오류는 제출 파일에 영향을 주지 않습니다)
h3k_mark("submission")


def h3k_gate_path(lps, w, g_oof_lps):
    """test 경로의 블렌드 → 회사 게이트. 5-1장 셀과 같은 식입니다(특화 분류기는 g_oof_lps = [n-gram, lora, DeBERTa] OOF 전체로 학습, alpha는 CFG 값).
    lps: 분기 이름 -> 온도를 적용한 log 확률. 대리 행의 두 경로 비교에만 씁니다(제출 경로는 5-1장 셀의 test_lp)."""
    lp = blend(lps, w)
    if not (CFG["use_gate"] and lora_oof is not None):
        return lp
    g_lps = [lps["ng"], lps["lora"]] + ([lps["deb"]] if "deb" in lps else [])
    for name, cols in FAMILIES.items():
        spec = fit_specialist(cols, np.arange(len(train)), g_oof_lps).predict_log_proba(gate_features(cols, g_lps))
        lp = apply_gate(lp, cols, spec, CFG["gate_alpha"][name])
    return lp


def h3k_final_path(G, texts=None, cl=None):
    """게이트 뒤 log 확률 → G2 중심화 → (200행 이상이면) Sinkhorn → 1순위. 6·7장 셀과 같은 식."""
    lp = G
    if CFG["use_centering"]:
        cl = topic_clusters(texts, CFG["cluster_distance"]) if cl is None else cl
        lp = center_by_cluster_gamma(lp, cl, GAMMA_FNS[CFG["center_gamma"]])
    if CFG["use_sinkhorn"] and len(lp) >= CFG["sinkhorn_min_rows"]:
        lp = sinkhorn_balance(lp, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"])
    return lp.argmax(1)


def h3k_proxy_eval(S, ng_px, deb_px, h3m_px, texts=None):
    """대리 행의 두 test 경로. v15 경로: lora = 저장된 4B fold 평균(온도·게이트 특화 분류기는 v15 OOF [n-gram, 4B, DeBERTa]), 가중치 CFG blend3.
    H3m 경로: lora = H3m fold 평균(제출 경로와 같은 온도·게이트). n-gram·DeBERTa 대리 로짓과 묶음은 두 경로가 같은 것을 씁니다."""
    assert (S["oof_ids"] == train.id.astype(str).values).all(), "저장된 4B OOF의 지문 순서가 train과 다릅니다."
    l4_oof = S["lora4_oof"].astype(np.float32)
    t_l4 = best_temperature(l4_oof, y)
    g_oof_v15 = [ng_oof_lp, log_softmax_np(l4_oof, t_l4)] + ([deb_lp] if deb_lp is not None else [])
    l4_px = S["lora4_folds"].mean(0)
    lp = dict(ng=log_softmax_np(ng_px, T_NG), deb=log_softmax_np(deb_px, T_DEB))
    G_v15 = h3k_gate_path(dict(lp, lora=log_softmax_np(l4_px, t_l4)), CFG["blend3"], g_oof_v15)
    G_h3m = h3k_gate_path(dict(lp, lora=log_softmax_np(h3m_px.astype(np.float64), T_LORA)), weights, gate_oof_lps)  # 제출 경로의 lora_test와 같은 dtype
    cl = S["clusters"] if S["clusters"] is not None else topic_clusters(list(texts), CFG["cluster_distance"])
    preds = dict(v15=h3k_final_path(G_v15, cl=cl), h3m=h3k_final_path(G_h3m, cl=cl), v15_gate=G_v15.argmax(1), h3m_gate=G_h3m.argmax(1),
                 l4=l4_px.argmax(1), h3m_alone=h3m_px.argmax(1))
    return dict(G_v15=G_v15, G_h3m=G_h3m, clusters=cl, preds=preds, T_L4=float(t_l4), h3m_px=h3m_px)


def h3k_oof_check():
    """커널 안 OOF 점검: 블렌드 → 회사 게이트(5-1장 셀의 eval_lp) → Sinkhorn(OOF 전체). tools/eval/ntl_eval.py의 교체 lora 줄과 같은 계산."""
    sk = sinkhorn_balance(eval_lp, CFG["sinkhorn_rho"], CFG["sinkhorn_iters"], CFG["sinkhorn_damping"]).argmax(1)
    return dict(blend=float(balanced_accuracy_score(y, eval_lp_pre.argmax(1))), gate=float(balanced_accuracy_score(y, eval_lp.argmax(1))),
                sk=float(balanced_accuracy_score(y, sk)), pred_sk=sk)


# 1. 공개 test 행: 제출 경로 1순위와 함수 경로의 일치 (게이트 함수가 5-1장 셀과 같은 값을 내는지)
try:
    _chk = h3k_gate_path(test_lps, weights, gate_oof_lps)
    H3["gate_fn_maxdiff"] = float(np.abs(_chk - test_lp).max())
    _p = h3k_final_path(test_lp, cl=clusters if CFG["use_centering"] else None)
    assert (_p == final_lp.argmax(1)).all(), "h3k_final_path가 6·7장 셀과 다른 1순위를 냅니다."
    H3["test"] = dict(rows=len(test), pred=[LABELS[i] for i in final_lp.argmax(1)[:20]], weights=dict(weights),
                      T=dict(ng=float(T_NG), lora=float(T_LORA), deb=float(T_DEB) if deb_oof is not None else None))
    np.savez(WORK_DIR / "h3k_test_path.npz", ids=test.id.astype(str).values.astype("U"), test_lp_gate=test_lp, pred=final_lp.argmax(1), labels=np.array(LABELS),
             **{f"lp_{k}": v for k, v in test_lps.items()})
    print(f"[H3K] 공개 test {len(test)}행: 1순위 {H3['test']['pred']} | 블렌드 가중치 {H3['test']['weights']} | 온도 {H3['test']['T']} | "
          f"게이트 함수와 5-1장 셀의 최대 차이 {H3['gate_fn_maxdiff']:.3g}")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3K CHECK FAILED (공개 test): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)

# 2. 대리 test 경로 (커밋 실행에서만): v15 경로(lora = 저장된 4B fold 평균)와 H3m 경로(lora = H3m fold 평균)
_want = {(seed, k) for seed, _ in CFG["h3k_seeds"] for k in CFG["h3k_folds"]}
if H41_PROXY is not None and H3K_SAVED is not None and set(H3K_PX) == _want and "ng" in H41_PX and "deb" in H41_PX:
    try:
        S = H3K_SAVED
        _yp = S["y"]
        _r = h3k_proxy_eval(S, H41_PX["ng"], H41_PX["deb"], h3k_seed_mean(H3K_PX), H41_PROXY.text.tolist())
        _preds, G_v15, G_h3m = _r["preds"], _r["G_v15"], _r["G_h3m"]
        _ba = {k: float(balanced_accuracy_score(_yp, v)) for k, v in _preds.items()}
        _wire = dict(ng_maxdiff=float(np.abs(H41_PX["ng"] - S["ng"]).max()), deb_maxdiff=float(np.abs(H41_PX["deb"] - S["deb"]).max()),
                     ng_top1_diff=int((H41_PX["ng"].argmax(1) != S["ng"].argmax(1)).sum()), deb_top1_diff=int((H41_PX["deb"].argmax(1) != S["deb"].argmax(1)).sum()),
                     G3_maxdiff=float(np.abs(G_v15 - S["G3"]).max()), G3_top1_diff=int((G_v15.argmax(1) != S["G3"].argmax(1)).sum()),
                     pred_v15_diff=int((_preds["v15"] != S["pred_v15"]).sum()) if S["pred_v15"] is not None else None,
                     clusters_saved=S["clusters"] is not None, T_L4=_r["T_L4"])
        H3["proxy"] = dict(set=S["set"], rows=int(len(_yp)), rows_h41=int((S["part"] == 0).sum()), rows_new=int((S["part"] == 1).sum()), ba=_ba,
                           diff=float((_preds["h3m"] != _preds["v15"]).mean()),
                           fix=int(((_preds["v15"] != _yp) & (_preds["h3m"] == _yp)).sum()), broke=int(((_preds["v15"] == _yp) & (_preds["h3m"] != _yp)).sum()),
                           counts_h3m=np.bincount(_preds["h3m"], minlength=K).tolist(), counts_v15=np.bincount(_preds["v15"], minlength=K).tolist(),
                           clusters=int(len(np.unique(_r["clusters"]))), wire=_wire, folds=len(H3K_PX))
        np.savez(WORK_DIR / "h3k_proxy.npz", ids=S["ids"].astype("U"), y=_yp, part=S["part"], tier=S["tier"], clusters=_r["clusters"], labels=np.array(LABELS),
                 G_v15=G_v15, G_h3m=G_h3m, h3m_px=_r["h3m_px"], **{f"pred_{k}": v for k, v in _preds.items()})
        print(f"[H3K] 대리 test 경로 표본 {S['set']} {len(_yp):,}행: BA v15 {_ba['v15']:.4f} → H3m {_ba['h3m']:.4f} (Δ {_ba['h3m'] - _ba['v15']:+.4f}) | "
              f"1순위 다른 비율 {H3['proxy']['diff']:.4f} | 고침 {H3['proxy']['fix']} / 망침 {H3['proxy']['broke']} | 게이트 뒤 BA v15 {_ba['v15_gate']:.4f}, "
              f"H3m {_ba['h3m_gate']:.4f} | 단독 4B fold 평균 {_ba['l4']:.4f}, H3m fold 평균 {_ba['h3m_alone']:.4f} | 배선 {_wire} | {elapsed()}")
    except Exception as e:  # noqa: BLE001
        H3["notes"].append(f"H3K PROXY FAILED (대리 test 경로): {type(e).__name__}: {str(e)[:200]}")
        print(H3["notes"][-1], flush=True)
else:
    print(f"[H3K] 대리 test 경로: 없음 (대리 행 {'있음' if H41_PROXY is not None else '없음'}, H3m 대리 로짓 {len(H3K_PX)} / {len(_want)})")

# 3. 커널 안 OOF 점검: 서버 기대값(ntl_eval.py 교체 lora)과 비교
try:
    _r = h3k_oof_check()
    _exp = CFG["h3k_expect"]
    _d = {k: _r[k] - _exp[k] for k in ("blend", "gate", "sk")}
    H3["oof_check"] = dict({k: _r[k] for k in ("blend", "gate", "sk")}, expect=_exp, diff=_d, ok=bool(max(abs(v) for v in _d.values()) <= 0.0005))
    np.savez(WORK_DIR / "h3k_oof_check.npz", ids=train.id.astype(str).values.astype("U"), y=y, pred_sk=_r["pred_sk"], gate_lp=eval_lp, blend_lp=eval_lp_pre)
    print(f"[H3K] OOF 점검: 블렌드 {_r['blend']:.6f} / 게이트 뒤 {_r['gate']:.6f} / SK {_r['sk']:.6f} | 서버 기대 {_exp['blend']:.6f} / {_exp['gate']:.6f} / "
          f"{_exp['sk']:.6f} | 차이 최대 {max(abs(v) for v in _d.values()):.6f} ({'맞음' if H3['oof_check']['ok'] else '어긋남'}, 허용 0.0005)")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3K CHECK FAILED (OOF 점검): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)

# 4. 검증 행 다시 계산 요약과 시간 표
try:
    h3k_mark("end")
    _m, _f = H3["marks"], H3["folds"]
    _re = [f for f in _f if "re_top1_agree" in f]
    if _re:
        _n = sum(f["re_rows"] for f in _re)
        H3["recheck"] = dict(models=len(_re), rows=int(_n), top1_agree=float(sum(f["re_top1_agree"] * f["re_rows"] for f in _re) / _n),
                             n_diff=int(sum(f["re_n_diff"] for f in _re)), maxdiff=float(max(f["re_maxdiff"] for f in _re)),
                             s_per_row=float(sum(f["re_s"] for f in _re) / _n))
        print(f"[H3K] 검증 행 다시 계산: fold 모델 {len(_re)}개 {_n:,}행, PC 조각과 1순위 일치 {H3['recheck']['top1_agree']:.4f} (다른 행 {H3['recheck']['n_diff']}), "
              f"로짓 최대 차이 {H3['recheck']['maxdiff']:.4g}, {H3['recheck']['s_per_row']:.4f}초/행")
    _seg = [("n-gram", _m["ngram"]), ("lora 자리(H3m)", _m["lora"] - _m["ngram"]), ("DeBERTa", _m["deberta"] - _m["lora"]),
            ("블렌드·게이트·중심화·Sinkhorn·제출", _m["submission"] - _m["deberta"]), ("요약", _m["end"] - _m["submission"])]
    H3["segments_s"] = {k: round(v, 1) for k, v in _seg}
    _px = [f for f in _f if f["proxy_s"] is not None]
    H3["proxy_s_per_row"] = float(sum(f["proxy_s"] for f in _px) / sum(f["proxy_rows"] for f in _px)) if _px else None
    H3["test_s_per_row"] = float(sum(f["test_s"] for f in _f) / max(sum(f["test_rows"] for f in _f), 1)) if _f else None
    H3["submission"] = dict(shape=list(submission.shape), columns=list(submission.columns), counts=submission.model.value_counts().to_dict())
    print("[H3K] 시간(분): " + " + ".join(f"{k} {v / 60:.1f}" for k, v in _seg) + f" = {_m['end'] / 60:.1f}")
    print(f"[H3K] H3m fold 모델 {len(_f)}개 끝냄 / {len(H3['skipped'])}개 건너뜀 | 어댑터 읽기 평균 {np.mean([f['load_s'] for f in _f]) if _f else float('nan'):.1f}초 | "
          f"test 행당 {H3['test_s_per_row']}초 | 대리 행당 {H3['proxy_s_per_row']}초 | 알림 {len(H3['notes'])}개")
except Exception as e:  # noqa: BLE001
    H3["notes"].append(f"H3K CHECK FAILED (시간 표): {type(e).__name__}: {str(e)[:200]}")
    print(H3["notes"][-1], flush=True)
h3k_save()
print("== H3K DONE ==", flush=True)
'''
cells.insert(35, dict(cell_type="code", metadata={}, source=SUMMARY.splitlines(keepends=True), outputs=[], execution_count=None))

# ---------------------------------------------------------------- 저장과 확인
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
KERNEL.parent.mkdir(parents=True, exist_ok=True)
KERNEL.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("저장:", KERNEL.relative_to(ROOT), C.md5(KERNEL), "| 설정", json.dumps(CONF, ensure_ascii=False))
assert SRC.read_bytes() == src_bytes and B3K.read_bytes() == b3k_bytes, "원본 노트북이 바뀌었습니다."
print("v15 커널 노트북 md5 (바꾸지 않음):", hashlib.md5(src_bytes).hexdigest(), "| B3k 노트북 md5 (바꾸지 않음):", hashlib.md5(b3k_bytes).hexdigest(),
      "| train_h3.py md5", C.md5(C.TRAIN_H3))

meta_src = json.load(open(META_SRC, encoding="utf-8"))
meta = json.loads(json.dumps(meta_src))
meta.update(id=KID, title=KID.split("/")[1], code_file=KERNEL.name)
meta["dataset_sources"] = [f"{C.OWN}/ntl-open-pool-20261118", f"{C.OWN}/ntl-deberta-v11h4", f"{C.OWN}/ntl-h41-proxy",
                           f"{C.OWN}/ntl-v15-r7-proxy-data", f"{C.OWN}/ntl-v15-h3k-weights", f"{C.OWN}/ntl-v15-h3k-proxy"]
meta["kernel_sources"] = []
meta["model_sources"] = [C.BASE_MODEL]
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False
assert all(d.split("/")[0] == C.OWN for d in meta["dataset_sources"]), "우리 계정 밖의 dataset 입력이 있습니다."
assert meta["competition_sources"] == ["name-that-llm"]
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))
diff_keys = sorted(k for k in set(meta) | set(meta_src) if meta.get(k) != meta_src.get(k))
print("v15 커널 메타데이터 대비 바뀐 키:", diff_keys)
assert diff_keys == ["code_file", "dataset_sources", "id", "model_sources", "title"], diff_keys

print("\n== v15 커널 노트북 대비 코드 셀 diff (셀 18·19는 통째로 바뀌어 줄 수만)")
n, changed = 0, []
new_cells = cells[:35] + cells[36:]  # 새 셀(35)을 빼고 v15와 같은 자리끼리
for i, (a, b) in enumerate(zip(src["cells"], new_cells)):
    if b["cell_type"] != "code":
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    if d:
        changed.append(i)
        k = sum(1 for l in d[2:] if l[:1] in "+-")
        n += k
        print(f"-- 셀 {i}" + (f" (통째로, +/- {k}줄)" if i in (18, 19) else ""))
        if i not in (18, 19):
            print("\n".join(d[2:]))
md = [i for i, (a, b) in enumerate(zip(src["cells"], new_cells)) if b["cell_type"] != "code" and a["source"] != b["source"]]
print(f"== 바뀐 코드 셀 {changed}, 코드에서 바뀐 줄 {n}개(+/- 합), 바뀐 마크다운 셀 {md}, 셀 수 {len(src['cells'])} -> {len(cells)} (새 셀 35 = 끝 요약)")
assert changed == [8, 10, 16, 18, 19, 22], changed
assert md == [0], md
for i in (24, 26, 30, 32, 34):
    assert src["cells"][i]["source"] == new_cells[i]["source"], i
print("블렌드(24)·게이트(26)·중심화(30)·Sinkhorn(32)·제출(34) 셀은 v15와 같음")
print("make_h3k_kernel 끝")
