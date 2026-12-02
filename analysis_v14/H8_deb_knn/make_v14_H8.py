"""name_that_llm_v11_H4.ipynb -> name_that_llm_v14_H8.ipynb (실험 14-H8: DeBERTa Stage 1b 임베딩·머리 로짓 계산, 학습 없음).

설계: analysis_v14/H8_deb_knn/design.md 3.2~3.4절. 원본 v11-H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a)은 읽기만 합니다.
바뀌는 것:
- 데이터 셀(셀 6~14)과 DeBERTa 정의 셀(셀 21: DebertaClassifier, build_deberta, deb_tokenize, deb_collate, deb_stage1_pool, load_deb,
  deb_predict)은 그대로 씁니다. 셀 10에는 풀 행 번호(parquet_row) 한 줄만 더합니다(pool_meta.npz의 row).
- 학습은 모두 끕니다: use_lora=False(셀 19는 건너뜀, 셀 18의 make_batches·device만 씀), n-gram 셀(16)은 sample_pool까지만,
  DeBERTa 학습 셀(22)은 H8 임베딩 셀 두 개(정의 + 실행)로 바꿉니다. 블렌드·게이트·Sinkhorn·제출 셀(23~35)은 뺍니다.
- H8 셀: Stage 1b 가중치(ntl_deb_v11h4_stage1.pt, md5 7e8c71a2…)를 load_deb로 읽고, eval·no_grad·fp16 autocast로
  train 2,699행과 색인 풀 230,950행의 평균 풀링 벡터 z와 머리 로짓을 계산합니다(길이 정렬 배치). 풀은 20,000행 조각 저장·이어 하기,
  시간 멈춤(처음 10,000행 행/초로 예상 풀 시간 > h8_pool_max_h, NTL_STOP_AT), 점검 E1~E6, 끝 표시 "== H8 EMB DONE ==",
  실패 표시 "== H8 FAIL ==".
사용: .venv/bin/python analysis_v14/H8_deb_knn/make_v14_H8.py            # name_that_llm_v14_H8.ipynb를 새로 만들고 원본과의 코드 diff 출력
      .venv/bin/python analysis_v14/H8_deb_knn/make_v14_H8.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
"""
import ast, difflib, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT = sys.argv[1] if len(sys.argv) > 1 else "실행 전"
SRC = ROOT / "name_that_llm_v11_H4.ipynb"
SRC_MD5 = "aeb225d1d56138d4ad50e2893922c05a"
got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"{SRC.name} md5 {got} (기대 {SRC_MD5})"

nb = json.load(open(SRC, encoding="utf-8"))
cells = nb["cells"]
ORIG = [("".join(c["source"]) if c["cell_type"] == "code" else None) for c in cells]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


assert get(0).startswith("> **v11-H4")
assert get(6).startswith("# Colab 전용 준비")
assert get(8).startswith("import gc, glob, json")
assert get(10).startswith("COMP = locate_competition_dir()")
assert get(16).startswith("FUNCTION_WORDS = set(")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
assert get(20).startswith("## 4-2. DeBERTa 분류기")
assert get(21).startswith("# v11-H4: 파일 이름을 deb_file_tag로")
assert get(22).startswith("deb_oof, deb_test = None, None")
assert get(23).startswith("## 5. 블렌딩")

# ---------------------------------------------------------------- 0. 머리말
put(0, f"""> **v14-H8 · DeBERTa Stage 1b 임베딩·머리 로짓 계산용 (학습 없음)** · {RESULT}
>
> 이 노트북은 실험 14-H8의 **임베딩 계산용**입니다. 학습은 하지 않습니다. v11-H4 DeBERTa의 Stage 1b 가중치(`ntl_deb_v11h4_stage1.pt`, Open Pool만 학습, train은 보지 않음)로 train 2,699행과 색인 풀 230,950행의 **평균 풀링 벡터 z**와 **머리 로짓**을 한 번 계산합니다. kNN 검색과 블렌드는 서버(`analysis_v14/H8_deb_knn/knn.py`, `h8_eval.py`)에서 합니다. 설계는 `analysis_v14/H8_deb_knn/design.md`, 노트북을 만든 스크립트는 `analysis_v14/H8_deb_knn/make_v14_H8.py`입니다.
""")

# ---------------------------------------------------------------- 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v14-H8: DeBERTa Stage 1b 임베딩 계산)\n\n"
    "> v14-H8 변경점: 학습 셀을 모두 끄고, \"4-2. DeBERTa 분류기\" 뒤에 Stage 1b 가중치로 임베딩과 머리 로짓을 계산하는 셀을 넣었습니다"
    "(아래 \"v14-H8\" 절 참고). 블렌드·제출 셀은 뺐습니다.\n>\n")

# ---------------------------------------------------------------- 6. Colab 준비 셀
sub(6, "# Colab 전용 준비: DeBERTa 받기, 고정판 Open Pool 확인, 경로 지정 (Kaggle에서는 건너뜀)",
    "# Colab 전용 준비: DeBERTa 구조·토크나이저 확인, 고정판 Open Pool 확인, 경로 지정 (Kaggle에서는 건너뜀)")
sub(6, '''    from huggingface_hub import snapshot_download
    snapshot_download("microsoft/deberta-v3-large", local_dir="/content/models/deberta-v3-large",
                      allow_patterns=["config.json", "spm.model", "tokenizer_config.json", "pytorch_model.bin"])
''', '''    # v14-H8: 사전학습 가중치는 받지 않습니다. v11 데이터셋의 ntl_deb_base(config·토크나이저)와 Stage 1b 가중치를 올려 둡니다.
    for _f in ("/content/data/ntl_deb_base/config.json", "/content/data/ntl_deb_base/tokenizer.json",
               "/content/data/deb-init/ntl_deb_v11h4_stage1.pt"):
        assert os.path.exists(_f), f"{_f}를 올려 두세요 (analysis_v14/H8_deb_knn/colab/bootstrap.sh)."
''')
sub(6, '        NTL_DEB_MODEL="/content/models/deberta-v3-large",\n',
    '        NTL_DEB_MODEL="/content/data/ntl_deb_base",  # v14-H8: 구조·토크나이저만 (가중치는 Stage 1b 파일)\n')
sub(6, '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    # v14-H8: 이어 할 풀 조각(part_XX.npz, part_XX.partial.npz)이 있으면 알려 줍니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/part_*.npz"))
    print("v14-H8: /content/out에 있는 풀 조각(있으면 건너뛰거나 이어 함):", _have or "없음")
''')

# ---------------------------------------------------------------- 8. CFG
sub(8, "    use_lora=True,\n", "    use_lora=False,              # v14-H8: 학습 없음 (LoRA 셀은 make_batches·device 정의만 씀)\n")
sub(8, '    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True\n',
    '    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True\n'
    '    # v14-H8 (설계 3.2~3.4절): Stage 1b 가중치로 임베딩·머리 로짓만 계산 (학습 없음)\n'
    '    h8_weights="ntl_deb_v11h4_stage1.pt",  # 입력 폴더(INPUT_ROOT) 아래나 WORK_DIR에서 찾음\n'
    '    h8_weights_md5="7e8c71a25a23d3d0ec04957bab563d6c",  # E1. None이면 확인하지 않음(CPU 점검용)\n'
    '    h8_batch=64,                 # 순전파 배치(길이 정렬). OOM이면 절반으로 줄여 다시 함 (최소 8)\n'
    '    h8_part_rows=20000,          # 풀 조각 크기 (part_XX.npz)\n'
    '    h8_unit_rows=10000,          # 길이 정렬 단위 (조각 안에서 이 행 수마다 따로 정렬)\n'
    '    h8_rate_rows=10000,          # 처음 이만큼(이번 실행)으로 행/초를 재서 예상 풀 시간을 계산\n'
    '    h8_pool_max_h=2.3,           # 예상 풀 시간이 이보다 길면 조각을 저장하고 멈춤 ("== H8 FAIL ==")\n'
    '    h8_expect=dict(pool_rows=230950, n_labels=18, dropped=86, train_ba=0.5706, train_ba_tol=0.003),  # E2·E3. None이면 확인 안 함\n'
    '    h8_e5_rows=64, h8_e5_batch=8, h8_e5_tol=0.02,  # E5: 풀 앞 64행을 배치 8로 다시 계산한 z와의 최대 절대 차이\n'
    '    h8_limit_pool=None, h8_limit_train=None,  # CPU 점검용: 풀·train 앞 N행만\n'
    '    h8_stop_after_units=None,    # CPU 점검용: 이번 실행에서 이 단위 수를 마치면 NTL_STOP_AT에 걸린 것처럼 멈춤\n')

# ---------------------------------------------------------------- 10. 풀 행 번호
sub(10, '''    pool = pd.read_parquet(pool_path, columns=pool_cols)  # v9: prompt_group은 LoRA Stage 1에서만 씀
''', '''    pool = pd.read_parquet(pool_path, columns=pool_cols)  # v9: prompt_group은 LoRA Stage 1에서만 씀
    pool["parquet_row"] = np.arange(len(pool))  # v14-H8: ntl_open_pool.parquet 행 번호 (pool_meta.npz의 row)
''')

# ---------------------------------------------------------------- 16. n-gram: sample_pool까지만
s16 = get(16).split("class MultiViewVectorizer")[0].rstrip() + "\n\n# v14-H8: n-gram 학습은 하지 않습니다(위 정의만 남김).\n"
assert "def sample_pool" in s16
put(16, s16)

# ---------------------------------------------------------------- 20. 설명
sub(20, "## 4-2. DeBERTa 분류기 (v7, 세 번째 분기)\n", """## 4-2. DeBERTa 분류기 (v7, 세 번째 분기)

### v14-H8: Stage 1b 임베딩과 머리 로짓 (학습 없음)

이 노트북은 아래 정의 셀의 `DebertaClassifier`·`build_deberta`·`deb_tokenize`·`deb_collate`·`deb_stage1_pool`·`load_deb`를 그대로 쓰고, 학습 대신 **순전파 한 번**만 합니다.

| 항목 | 값 |
|---|---|
| 가중치 | `ntl_deb_v11h4_stage1.pt` (v11-H4 Stage 1b, Open Pool 230,950행 2 epoch, train은 보지 않음, md5 `7e8c71a2…`) |
| 구조·토크나이저 | v11 데이터셋의 `ntl_deb_base` (사전학습 가중치 없이 구조만 만들고 Stage 1b 가중치를 strict로 읽음) |
| 계산 | eval 모드, `torch.no_grad()`, fp16 autocast(T4). 길이 정렬 배치 64 |
| z | 마지막 층 평균 풀링(패딩 제외) = 머리(Dropout → Linear) 입력. 머리 입력을 forward hook으로 받으므로 로짓은 `deb_predict`와 같은 계산입니다 |
| 대상 | train 2,699행, 색인 풀 = `deb_stage1_pool()` 230,950행(train 프롬프트 id와 같은 86행 제외) |
| 산출 | `pool_emb.npy`(fp16), `pool_logits.npy`(fp16), `pool_meta.npz`(`y`, `row`, `prompt_group`, `text_md5`), `train_emb.npy`, `train_logits.npy`, `train_ids.npy`, `emb_times.json` |

- **이어 하기**: 풀은 20,000행 조각(`part_XX.npz`)마다 저장합니다. 멈추면 끝난 단위까지 `part_XX.partial.npz`로 남기고, 다시 실행하면 거기서 이어 합니다.
- **시간 멈춤**: 이번 실행에서 처음 10,000행으로 잰 행/초로 예상 풀 시간이 2.3시간을 넘으면 조각을 저장하고 멈춥니다. `NTL_STOP_AT`에 닿아도 같습니다.
- **점검**: E1 가중치 md5·cfg, E2 풀 행 수·라벨 수, E3 train 머리 BA(0.5706 ± 0.003), E4 NaN/inf, E5 배치 크기 8로 다시 계산한 z 차이, E6 512토큰 넘어 잘린 비율.
- 끝나면 `== H8 EMB DONE ==`, 실패하면 `== H8 FAIL ==`을 출력합니다.
""")

# ---------------------------------------------------------------- 22. H8 셀 (정의 + 실행)
H8_DEF = r'''# v14-H8: Stage 1b 가중치로 임베딩 z(평균 풀링)와 머리 로짓을 계산합니다(학습 없음). 설계 analysis_v14/H8_deb_knn/design.md 3.2~3.4절
import hashlib
H8_TIMES_FILE = "emb_times.json"
H8_TIMES = {"stages_min": {}, "checks": {}}


def h8_fail(msg):
    """실패 표시 줄을 찍고 멈춥니다(papermill이 실행을 멈추고, 체인은 끝 표시 줄이 없으므로 실패로 봅니다)."""
    print(f"== H8 FAIL == {msg}", flush=True)
    raise SystemExit(msg)


try:  # 셀에서 예외가 나면 실패 표시 줄을 먼저 찍습니다(Jupyter 커널에서만).
    get_ipython().set_custom_exc((Exception,), lambda shell, etype, value, tb, tb_offset=None: (
        print(f"== H8 FAIL == {etype.__name__}: {value}", flush=True), shell.showtraceback((etype, value, tb), tb_offset=tb_offset)))
except NameError:
    pass


def h8_md5(path):
    m = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            m.update(blk)
    return m.hexdigest()


def h8_save_times():
    with open(WORK_DIR / H8_TIMES_FILE, "w") as f:
        json.dump(H8_TIMES, f, ensure_ascii=False, indent=1, default=float)


class H8Stop(Exception):
    """NTL_STOP_AT(또는 점검용 h8_stop_after_units)에 닿음."""


@torch.no_grad()
def h8_forward(model, tok, device, ids_list, batch_size, stop_at=float("inf")):
    """길이 정렬 배치(make_batches(lengths, B, False))로 z(머리 입력 = 평균 풀링 벡터, fp32)와 머리 로짓(fp32)을 돌려줍니다.
    로짓은 model(ids, mask) 그대로이므로 deb_predict와 같은 계산입니다(eval이라 dropout은 항등). OOM이면 배치를 절반으로 줄여 다시 합니다."""
    model.eval()
    assert not model.training
    lengths = np.array([len(s) for s in ids_list])
    Z = np.zeros((len(ids_list), model.head.in_features), dtype=np.float32)
    L = np.zeros((len(ids_list), K), dtype=np.float32)
    cap = {}
    hook = model.head.register_forward_hook(lambda m, inp, out: cap.__setitem__("z", inp[0]))
    try:
        while True:
            try:
                for batch in make_batches(lengths, batch_size, False):
                    if time.time() > stop_at:
                        raise H8Stop("NTL_STOP_AT")
                    ids, mask = deb_collate(ids_list, batch, tok.pad_token_id, device)
                    L[batch] = model(ids, mask).float().cpu().numpy()
                    Z[batch] = cap["z"].float().cpu().numpy()
                return Z, L, batch_size
            except torch.cuda.OutOfMemoryError:
                if batch_size <= 8:
                    raise
                cap.clear()
                torch.cuda.empty_cache()
                batch_size //= 2
                print(f"OOM: 배치를 {batch_size}로 줄여 다시 계산합니다.", flush=True)
                CFG["h8_batch"] = batch_size
    finally:
        hook.remove()


def h8_pool_parts(model, tok, device, texts):
    """풀을 h8_part_rows행 조각으로 나눠 계산·저장합니다. 끝난 조각(part_XX.npz)은 건너뛰고, 멈춘 조각(part_XX.partial.npz)은 이어 합니다.
    조각 안에서는 h8_unit_rows행마다 따로 길이 정렬합니다. 돌려주는 값: 이번 실행의 계산 행 수, 초, 처음 h8_rate_rows행으로 잰 행/초."""
    n, P, U = len(texts), CFG["h8_part_rows"], CFG["h8_unit_rows"]
    assert P % U == 0, (P, U)
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))
    n_parts = math.ceil(n / P)
    todo = 0
    for p in range(n_parts):
        lo, hi = p * P, min(n, (p + 1) * P)
        if (WORK_DIR / f"part_{p:02d}.npz").exists():
            continue
        pp = WORK_DIR / f"part_{p:02d}.partial.npz"
        todo += hi - (int(np.load(pp)["done"]) if pp.exists() else lo)
    print(f"풀 {n:,}행, 조각 {n_parts}개 ({P:,}행), 이번 실행에서 계산할 행 {todo:,}개 | 배치 {CFG['h8_batch']} | NTL_STOP_AT "
          f"{time.strftime('%H:%M:%S', time.localtime(stop_at)) if stop_at < float('inf') else '없음'}", flush=True)
    rows_run, secs_run, toks_run, rate, units_run = 0, 0.0, 0, None, 0
    for p in range(n_parts):
        lo, hi = p * P, min(n, (p + 1) * P)
        f, fp = WORK_DIR / f"part_{p:02d}.npz", WORK_DIR / f"part_{p:02d}.partial.npz"
        if f.exists():
            z = np.load(f)
            assert int(z["lo"]) == lo and int(z["hi"]) == hi and len(z["emb"]) == hi - lo, f"{f.name}의 범위가 지금 설정과 다릅니다."
            print(f"조각 {p:02d}: 저장된 것 사용 ({lo:,}~{hi:,})", flush=True)
            continue
        embs, logs, ntr, done = [], [], 0, lo
        if fp.exists():
            z = np.load(fp)
            assert int(z["lo"]) == lo and int(z["hi"]) == hi, f"{fp.name}의 범위가 지금 설정과 다릅니다."
            done = int(z["done"])
            embs, logs, ntr = [z["emb"]], [z["logits"]], int(z["n_trunc"])
            print(f"조각 {p:02d}: {fp.name}에서 이어 함 ({lo:,}~{done:,} 끝남)", flush=True)

        def save_partial():
            np.savez(str(fp) + ".tmp.npz", lo=lo, hi=hi, done=done, emb=np.concatenate(embs) if embs else np.zeros((0, model.head.in_features), np.float16),
                     logits=np.concatenate(logs) if logs else np.zeros((0, K), np.float32), n_trunc=ntr)
            os.replace(str(fp) + ".tmp.npz", fp)

        for u in range(done, hi, U):
            ue = min(hi, u + U)
            t = time.time()
            ids_u = deb_tokenize(tok, texts[u:ue])
            try:
                if CFG["h8_stop_after_units"] is not None and units_run >= CFG["h8_stop_after_units"]:
                    raise H8Stop("h8_stop_after_units (점검용)")
                Z, Lg, _ = h8_forward(model, tok, device, ids_u, CFG["h8_batch"], stop_at)
            except H8Stop as e:
                save_partial()
                H8_TIMES["pool_rows_this_run"], H8_TIMES["pool_secs_this_run"] = rows_run, secs_run
                h8_save_times()
                h8_fail(f"{e}에 닿아 멈춤: 조각 {p:02d}를 {done:,}행까지 저장했습니다({fp.name}). 다시 실행하면 이어 합니다.")
            embs.append(Z.astype(np.float16))
            logs.append(Lg)
            ntr += int(sum(len(s) >= CFG["deb_max_len"] for s in ids_u))
            done = ue
            dt = time.time() - t
            rows_run += ue - u
            secs_run += dt
            toks_run += int(sum(len(s) for s in ids_u))
            units_run += 1
            print(f"  풀 {u:,}~{ue:,}: {dt:.1f}초 ({(ue - u) / dt:.1f}행/초) | 이번 실행 {rows_run:,}/{todo:,}행 | {elapsed()}", flush=True)
            if rate is None and rows_run >= min(CFG["h8_rate_rows"], todo):
                rate = rows_run / secs_run
                est_h = todo / rate / 3600
                H8_TIMES["rate_first_rows"] = {"rows": rows_run, "secs": secs_run, "rows_per_s": rate, "tokens_per_s": toks_run / secs_run,
                                               "est_pool_h": est_h}
                print(f"시간 점검: 처음 {rows_run:,}행 {secs_run:.1f}초 -> {rate:.1f}행/초, 예상 풀 시간 {est_h:.2f}시간 "
                      f"(기준 {CFG['h8_pool_max_h']}시간)", flush=True)
                if est_h > CFG["h8_pool_max_h"]:
                    save_partial()
                    h8_save_times()
                    h8_fail(f"시간 멈춤: 예상 풀 시간 {est_h:.2f}시간 > {CFG['h8_pool_max_h']}시간. 조각 {p:02d}를 {done:,}행까지 저장했습니다.")
        np.savez(str(f) + ".tmp.npz", lo=lo, hi=hi, emb=np.concatenate(embs), logits=np.concatenate(logs), n_trunc=ntr)
        os.replace(str(f) + ".tmp.npz", f)
        fp.unlink(missing_ok=True)
        print(f"조각 {p:02d} 저장 ({lo:,}~{hi:,}) | {elapsed()}", flush=True)
    return rows_run, secs_run, rate
'''

H8_RUN = r'''# v14-H8 실행: E1(가중치) -> train(E3) -> 풀 조각(시간 멈춤) -> E5 -> 모으기(E4, E6) -> 끝 표시
_t = time.time()
run_h8 = device.type == "cuda" or CFG["force_lora"]
if not run_h8:
    h8_fail("GPU가 없습니다(CPU 점검은 force_lora=True).")
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
    print("GPU:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0), "| torch", torch.__version__,
          "| transformers", __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"])
H8_TIMES.update(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None, torch=torch.__version__,
                transformers=__import__("transformers").__version__)
deb_dir = find_deberta()
print(f"DeBERTa 구조 폴더: {deb_dir}")
model, dtok = build_deberta(deb_dir, device)

# E1: 가중치 md5와 cfg
w_path = find_optional(CFG["h8_weights"])
if w_path is None and (WORK_DIR / CFG["h8_weights"]).exists():
    w_path = WORK_DIR / CFG["h8_weights"]
if w_path is None:
    h8_fail(f"가중치 {CFG['h8_weights']}를 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다.")
w_md5 = h8_md5(w_path)
w_cfg = torch.load(w_path, map_location="cpu", weights_only=True)["cfg"]
e1 = dict(md5=w_md5, deb_pooling=w_cfg.get("deb_pooling"), deb_pool_mode=w_cfg.get("deb_pool_mode"),
          deb_drop_train_prompt_ids=w_cfg.get("deb_drop_train_prompt_ids"), deb_stage1_epochs_total=w_cfg.get("deb_stage1_epochs_total"))
e1_ok = (CFG["h8_weights_md5"] is None or w_md5 == CFG["h8_weights_md5"]) and e1["deb_pooling"] == "mean" and e1["deb_pool_mode"] == "full"
print(f"E1 가중치 {w_path} | md5 {w_md5} (기대 {CFG['h8_weights_md5']}) | cfg {e1} -> {'맞음' if e1_ok else '어긋남'}", flush=True)
H8_TIMES["checks"]["E1"] = dict(e1, ok=bool(e1_ok))
if not e1_ok:
    h8_fail("E1 어긋남: 가중치 md5 또는 cfg가 다릅니다.")
load_deb(model, w_path)  # strict (구조·라벨·풀링·풀 모드 확인)
model.eval()
del w_cfg
gc.collect()
H8_TIMES["stages_min"]["load"] = (time.time() - _t) / 60
print(f"가중치 읽기 끝 | {elapsed()}", flush=True)

# train: 2,699행 (E3)
_t = time.time()
n_tr = len(train) if CFG["h8_limit_train"] is None else CFG["h8_limit_train"]
tr_ids = deb_tokenize(dtok, train.text.values[:n_tr])
tr_emb, tr_log, _b = h8_forward(model, dtok, device, tr_ids, CFG["h8_batch"])
tr_ba = balanced_accuracy_score(y[:n_tr], tr_log.argmax(1))
ex = CFG["h8_expect"]
e3_ok = ex is None or abs(tr_ba - ex["train_ba"]) <= ex["train_ba_tol"]
e6_tr = float(np.mean([len(s) >= CFG["deb_max_len"] for s in tr_ids]))
print(f"E3 train {n_tr:,}행 머리 로짓 BA {tr_ba:.4f} (기대 {ex and ex['train_ba']} ± {ex and ex['train_ba_tol']}) -> "
      f"{'맞음' if e3_ok else '어긋남'} | 배치 {_b} | {time.time() - _t:.1f}초", flush=True)
H8_TIMES["checks"]["E3"] = dict(train_ba=tr_ba, ok=bool(e3_ok))
if not np.isfinite(tr_emb).all() or not np.isfinite(tr_log).all():
    h8_fail("E4 어긋남: train 임베딩·로짓에 NaN/inf가 있습니다.")
np.save(WORK_DIR / "train_emb.npy", tr_emb)
np.save(WORK_DIR / "train_logits.npy", tr_log)
np.save(WORK_DIR / "train_ids.npy", train.id.astype(str).values[:n_tr].astype("U"))
H8_TIMES["stages_min"]["train"] = (time.time() - _t) / 60
H8_TIMES["train_rows"] = n_tr
h8_save_times()
if not e3_ok:
    h8_fail(f"E3 어긋남: train 머리 BA {tr_ba:.4f}. 토크나이저·가중치를 확인해야 합니다(풀은 계산하지 않음).")

# 색인 풀 (E2)
_t = time.time()
dp, _ = deb_stage1_pool()
n_drop = len(pool) - len(dp)
n_lab = int(dp.model.nunique())
e2_ok = ex is None or (len(dp) == ex["pool_rows"] and n_lab == ex["n_labels"] and n_drop == ex["dropped"])
_e2x = "확인 안 함" if ex is None else f"{ex['pool_rows']:,}, {ex['n_labels']}, {ex['dropped']}"
print(f"E2 색인 풀 {len(dp):,}행, 라벨 {n_lab}개, 뺀 train 프롬프트 행 {n_drop} (기대 {_e2x}) -> {'맞음' if e2_ok else '어긋남'}", flush=True)
H8_TIMES["checks"]["E2"] = dict(pool_rows=len(dp), n_labels=n_lab, dropped=n_drop, ok=bool(e2_ok))
if not e2_ok:
    h8_fail("E2 어긋남: 색인 풀 행 수·라벨 수가 설계와 다릅니다.")
if CFG["h8_limit_pool"] is not None:
    dp = dp.iloc[:CFG["h8_limit_pool"]].reset_index(drop=True)
    print(f"점검용: 풀 앞 {len(dp):,}행만 씁니다.")
pool_texts = dp.text.tolist()
rows_run, secs_run, rate = h8_pool_parts(model, dtok, device, pool_texts)
H8_TIMES["stages_min"]["pool"] = (time.time() - _t) / 60
H8_TIMES.update(pool_rows_this_run=rows_run, pool_secs_this_run=secs_run, pool_rows_per_s=rows_run / secs_run if secs_run else None,
                batch=CFG["h8_batch"])
print(f"풀 계산 끝: 이번 실행 {rows_run:,}행 {secs_run / 60:.1f}분" + (f" ({rows_run / secs_run:.1f}행/초)" if secs_run else "") + f" | {elapsed()}", flush=True)

# 모으기 (E4, E6)
_t = time.time()
n_parts = math.ceil(len(dp) / CFG["h8_part_rows"])
parts = [np.load(WORK_DIR / f"part_{p:02d}.npz") for p in range(n_parts)]
pool_emb = np.concatenate([z["emb"] for z in parts]).astype(np.float16)
pool_log = np.concatenate([z["logits"] for z in parts]).astype(np.float32)
n_trunc_pool = int(sum(int(z["n_trunc"]) for z in parts))
assert len(pool_emb) == len(dp) == len(pool_log)

# E5: 풀 앞 64행을 배치 8로 다시 계산
m = min(CFG["h8_e5_rows"], len(dp))
z8, l8, _ = h8_forward(model, dtok, device, deb_tokenize(dtok, pool_texts[:m]), CFG["h8_e5_batch"])
e5 = float(np.abs(z8 - pool_emb[:m].astype(np.float32)).max())
e5_l = float(np.abs(l8 - pool_log[:m]).max())
print(f"E5 풀 앞 {m}행 배치 {CFG['h8_e5_batch']}로 다시 계산: z 최대 절대 차이 {e5:.5f} (허용 < {CFG['h8_e5_tol']}, 저장 z는 fp16), "
      f"로짓 최대 절대 차이 {e5_l:.5f}, |z| 최대 {np.abs(z8).max():.2f} -> {'맞음' if e5 < CFG['h8_e5_tol'] else '어긋남'}", flush=True)
H8_TIMES["checks"]["E5"] = dict(z_max_abs=e5, logit_max_abs=e5_l, ok=bool(e5 < CFG["h8_e5_tol"]))

bad_e = int((~np.isfinite(pool_emb)).any(1).sum()) + int((~np.isfinite(tr_emb)).any(1).sum())
bad_l = int((~np.isfinite(pool_log)).any(1).sum()) + int((~np.isfinite(tr_log)).any(1).sum())
print(f"E4 NaN/inf 행: 임베딩 {bad_e}개, 로짓 {bad_l}개 -> {'맞음' if bad_e + bad_l == 0 else '어긋남'}", flush=True)
H8_TIMES["checks"]["E4"] = dict(bad_emb_rows=bad_e, bad_logit_rows=bad_l, ok=bad_e + bad_l == 0)
e6_pool = n_trunc_pool / len(dp)
print(f"E6 {CFG['deb_max_len']}토큰에 닿아 잘린 비율: train {e6_tr:.4%}, 풀 {e6_pool:.4%} ({n_trunc_pool:,}행) (기록만)", flush=True)
H8_TIMES["checks"]["E6"] = dict(train=e6_tr, pool=e6_pool, pool_rows=n_trunc_pool)
pool_ba = balanced_accuracy_score(dp.model.map(L2I).values, pool_log.argmax(1))
print(f"참고: 풀 머리 로짓 BA {pool_ba:.4f} (풀은 Stage 1b 학습 데이터)", flush=True)
H8_TIMES["pool_head_ba"] = pool_ba

np.save(WORK_DIR / "pool_emb.npy", pool_emb)
np.save(WORK_DIR / "pool_logits.npy", pool_log.astype(np.float16))
np.savez(WORK_DIR / "pool_meta.npz", y=dp.model.map(L2I).values.astype(np.int16), row=dp.parquet_row.values.astype(np.int64),
         prompt_group=dp.prompt_group.fillna("").astype(str).values.astype("U") if "prompt_group" in dp.columns else np.array([""] * len(dp)),
         text_md5=np.array([hashlib.md5(t.encode("utf-8")).hexdigest() for t in pool_texts]).astype("U32"))
H8_TIMES["stages_min"]["assemble"] = (time.time() - _t) / 60
H8_TIMES["md5"] = {f: h8_md5(WORK_DIR / f) for f in ("pool_emb.npy", "pool_logits.npy", "pool_meta.npz", "train_emb.npy", "train_logits.npy")}
if device.type == "cuda":
    H8_TIMES["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(f"GPU 메모리 최대 {H8_TIMES['gpu_peak_gib']:.2f}GiB")
H8_TIMES["total_min"] = (time.time() - T0) / 60
h8_save_times()
print("산출:", {k: v for k, v in H8_TIMES["md5"].items()}, flush=True)
if bad_e + bad_l:
    h8_fail("E4 어긋남: NaN/inf가 있습니다(파일은 저장함).")
print("== H8 EMB DONE ==", elapsed(), flush=True)
'''

new_cells = [(i, c) for i, c in enumerate(cells[:22])] + [(None, code_cell(H8_DEF)), (None, code_cell(H8_RUN))]
dropped = [i for i in range(22, len(cells)) if cells[i]["cell_type"] == "code"]

# ---------------------------------------------------------------- 저장과 diff
for _, c in new_cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
nb["cells"] = [c for _, c in new_cells]
dst = ROOT / "name_that_llm_v14_H8.ipynb"
with open(dst, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("원본:", SRC.name, "md5", got)
print("저장:", dst.name, "md5", hashlib.md5(dst.read_bytes()).hexdigest(), "| 셀", len(nb["cells"]))
print("\n==== 원본(name_that_llm_v11_H4.ipynb)과의 코드 셀 줄 단위 diff ====")
n_add = n_del = 0
for i, c in new_cells:
    if c["cell_type"] != "code":
        continue
    new = "".join(c["source"])
    old = ORIG[i] if i is not None else ""
    if new == old:
        continue
    a, b = (f"v11_H4 cell {i}", f"v14_H8 cell {i}") if i is not None else ("(없음)", "v14_H8 새 셀")
    for line in difflib.unified_diff(old.splitlines(), new.splitlines(), a, b, lineterm="", n=1):
        print(line)
        if line.startswith("+") and not line.startswith("+++"):
            n_add += 1
        elif line.startswith("-") and not line.startswith("---"):
            n_del += 1
for i in dropped:
    n = len(ORIG[i].splitlines())
    n_del += n
    print(f"--- v11_H4 cell {i} 뺌 ({n}줄): {ORIG[i].splitlines()[0][:90]}")
print(f"==== diff 끝: 코드 줄 +{n_add} / -{n_del} ====")
