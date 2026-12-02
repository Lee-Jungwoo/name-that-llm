"""name_that_llm_v11_H4.ipynb -> name_that_llm_v14_H9.ipynb (실험 14-H9: 어려운 쌍 DeBERTa 이진 전문가 학습).

설계: analysis_v14/H9_pair_expert/design.md 3.1·3.3·4.1~4.3절. 원본 v11-H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a)은 읽기만 합니다.
틀은 analysis_v14/H8_deb_knn/make_v14_H8.py(같은 Stage 1b 가중치, 학습 셀 끄기)를 따랐습니다.
바뀌는 것:
- 데이터 셀(셀 6~14)과 DeBERTa 정의 셀(셀 21: DebertaClassifier, build_deberta, deb_tokenize, deb_collate, load_deb, deb_state)은 그대로 씁니다.
- 학습은 모두 끕니다: use_lora=False(셀 19는 device만 정함), n-gram 셀(16)은 sample_pool까지만, DeBERTa 학습 셀(22)은 H9 셀 두 개(정의 + 실행)로
  바꿉니다. 블렌드·게이트·Sinkhorn·제출 셀(23~35)은 뺍니다. Open Pool은 쓰지 않습니다(학습 데이터는 S5 짝 파일).
- CFG: deb_grad_ckpt=True(설계 3.1절), h9_* 설정. 쌍 목록은 CFG h9_pairs 또는 환경 변수 NTL_H9_PAIRS(예 "gem", "glm,fg53,fgfl").
- H9 셀: Stage 1b 가중치(ntl_deb_v11h4_stage1.pt, md5 7e8c71a2…)를 strict로 읽고(T2), 쌍마다 머리를 2칸(18칸 머리 a·b행 복사, T3)으로 바꿔
  E1(짝 파일, 1 epoch) -> E2 fold 0~4 + 전체(train 쌍 지문, 2 epoch) -> E2s fold 0~4(seed +100)를 학습하고
  z = 로짓(a) − 로짓(b)를 S1H·E1·E2(OOF)·E2s(OOF)로 2,699행에 계산합니다. 배치 = 같은 프롬프트 짝 8개 × 2(마이크로 배치 짝 4개 × 누적 2).
  시간 멈춤(E1 처음 50스텝(앞 5스텝 제외) s/스텝 > 7.0, NTL_STOP_AT), 점검 T1~T6, 끝 표시 "== H9 TRAIN DONE ==", 실패 표시 "== H9 FAIL ==".
사용: .venv/bin/python analysis_v14/H9_pair_expert/make_v14_H9.py            # name_that_llm_v14_H9.ipynb를 새로 만들고 원본과의 코드 diff 출력
      .venv/bin/python analysis_v14/H9_pair_expert/make_v14_H9.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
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
put(0, f"""> **v14-H9 · 어려운 쌍 DeBERTa 이진 전문가 학습용** · {RESULT}
>
> 이 노트북은 실험 14-H9의 **쌍 전문가 학습용**입니다. v11-H4 DeBERTa의 Stage 1b 가중치(`ntl_deb_v11h4_stage1.pt`, Open Pool만 학습, train은 보지 않음)에서 시작해, 어려운 쌍(gem = gemini-3.7·3.8, glm = glm-5.3·flash, fg53 = fable-5·glm-5.3, fgfl = fable-5·glm-5.3-flash)마다 **2칸 머리 이진 전문가**를 학습하고 z = 로짓(a) − 로짓(b)를 train 2,699행에 계산합니다. 블렌드·재분배·평가는 서버(`analysis_v14/H9_pair_expert/h9_eval.py`)에서 합니다. 설계는 `analysis_v14/H9_pair_expert/design.md`, 노트북을 만든 스크립트는 `analysis_v14/H9_pair_expert/make_v14_H9.py`입니다.
""")

# ---------------------------------------------------------------- 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v14-H9: 어려운 쌍 DeBERTa 이진 전문가)\n\n"
    "> v14-H9 변경점: 학습 셀을 모두 끄고, \"4-2. DeBERTa 분류기\" 뒤에 Stage 1b 가중치에서 쌍 전문가를 학습하는 셀을 넣었습니다"
    "(아래 \"v14-H9\" 절 참고). 블렌드·제출 셀은 뺐습니다.\n>\n")

# ---------------------------------------------------------------- 6. Colab 준비 셀
sub(6, "# Colab 전용 준비: DeBERTa 받기, 고정판 Open Pool 확인, 경로 지정 (Kaggle에서는 건너뜀)",
    "# Colab 전용 준비: DeBERTa 구조·토크나이저·Stage 1b 가중치·짝 파일 확인, 경로 지정 (Kaggle에서는 건너뜀)")
sub(6, '''    from huggingface_hub import snapshot_download
    snapshot_download("microsoft/deberta-v3-large", local_dir="/content/models/deberta-v3-large",
                      allow_patterns=["config.json", "spm.model", "tokenizer_config.json", "pytorch_model.bin"])
''', '''    # v14-H9: 사전학습 가중치는 받지 않습니다. v11 데이터셋의 ntl_deb_base(config·토크나이저)와 Stage 1b 가중치를 올려 둡니다.
    for _f in ("/content/data/ntl_deb_base/config.json", "/content/data/ntl_deb_base/tokenizer.json",
               "/content/data/deb-init/ntl_deb_v11h4_stage1.pt"):
        assert os.path.exists(_f), f"{_f}를 올려 두세요 (analysis_v14/H9_pair_expert/colab/bootstrap.sh)."
''')
sub(6, '''    # v10: Open Pool은 v9와 같은 고정판(11/25 갱신 전, 231,036행)만 씁니다. 받지 않고, 올려 둔 파일의 md5를 확인합니다.
    pool_file = "/content/data/open-pool/ntl_open_pool.parquet"
    POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"
    assert os.path.exists(pool_file), f"고정판 Open Pool을 {pool_file}에 올려 두세요 (Kaggle 비공개 데이터셋 ntl-open-pool-20261118과 같은 파일)."
    with open(pool_file, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    assert md5 == POOL_MD5, f"Open Pool md5 {md5}가 고정판({POOL_MD5})과 다릅니다."
    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB, md5 {md5} (고정판)")
''', '''    # v14-H9: Open Pool은 쓰지 않습니다. 학습 데이터는 S5 짝 파일(data/aug_pairs/matched_v14/*.parquet)이고 /content/data/aug_pairs에 올립니다.
    import glob as _glob
    print("v14-H9: 짝 파일:", sorted(os.path.basename(p) for p in _glob.glob("/content/data/aug_pairs/*.parquet")) or "없음")
''')
sub(6, '        NTL_DEB_MODEL="/content/models/deberta-v3-large",\n',
    '        NTL_DEB_MODEL="/content/data/ntl_deb_base",  # v14-H9: 구조·토크나이저만 (가중치는 Stage 1b 파일)\n')
sub(6, '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    # v14-H9: 이어 할 파일(끝난 쌍의 OOF, E1 가중치, 부분 파일)이 있으면 알려 줍니다.
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_pairexp_*") + _glob.glob("/content/out/pairexp_*")
                   + _glob.glob("/content/out/h9_*_partial.npz"))
    print("v14-H9: /content/out에 있는 파일(있으면 건너뛰거나 이어 함):", _have or "없음")
''')

# ---------------------------------------------------------------- 8. CFG
sub(8, "    use_lora=True,\n", "    use_lora=False,              # v14-H9: LoRA 학습 없음 (LoRA 셀은 make_batches·device 정의만 씀)\n")
sub(8, "    deb_grad_ckpt=False,         # 메모리가 모자라면 True (대신 느려짐)\n",
    "    deb_grad_ckpt=True,          # v14-H9: 설계 3.1절 (마이크로 배치 8 × 누적 2, v11 DeBERTa Colab 실행과 같은 메모리)\n")
sub(8, '    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True\n',
    '    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True\n'
    '    # v14-H9 (설계 3.1·3.3·4.1~4.3절): 쌍 이진 전문가. 쌍 목록은 환경 변수 NTL_H9_PAIRS가 있으면 그것을 씀\n'
    '    h9_pairs="gem",              # 쉼표로 구분: gem, glm, fg53, fgfl (P0 = gem, 본 학습 = glm,fg53,fgfl)\n'
    '    h9_weights="ntl_deb_v11h4_stage1.pt",  # 시작 가중치(Stage 1b). 입력 폴더(INPUT_ROOT) 아래나 WORK_DIR에서 찾음\n'
    '    h9_weights_md5="7e8c71a25a23d3d0ec04957bab563d6c",  # T2. None이면 확인하지 않음(CPU 점검용)\n'
    '    h9_lr=1e-5, h9_warmup=0.1, h9_label_smoothing=0.05,  # v11 Stage 2 설정 (머리 lr = × deb_head_lr_mult 20, AdamW wd 0.01, clip 1.0)\n'
    '    h9_e1_epochs=1, h9_e2_epochs=2,\n'
    '    h9_units_per_micro=4, h9_accum=2,  # 마이크로 배치 = 짝 4개(8지문), 누적 2 -> 실효 짝 8개 × 2 = 16지문\n'
    '    h9_seed=42, h9_e2s_offset=100,  # 배치 순서 seed: E1 42, E2 42 + epoch, E2s 142 + epoch\n'
    '    h9_infer_batch=32,           # z 계산 배치(길이 정렬)\n'
    '    h9_probe=(5, 55), h9_max_s_per_step=7.0,  # 시간 멈춤: E1 스텝 5~55(50스텝) s/스텝이 이보다 크면 멈춤\n'
    '    h9_curve_points=10,          # E1 곡선: train 쌍 지문(약 300행) 쌍 정확도·손실을 잴 횟수 (기록만)\n'
    '    h9_expect=dict(train_ba=0.5706, train_ba_tol=0.003, e1_rows=dict(gem=12332, glm=11660, fg53=6714, fgfl=9134)),  # T2·T4. None이면 확인 안 함\n'
    '    h9_t3_rows=64, h9_t3_tol=0.05,  # T3: 학습 전 2칸 z vs 18칸 로짓 a − b (train 앞 64행)\n'
    '    h9_t6_max=0.01,              # T6: 비정상 손실로 건너뛴 마이크로 배치 비율 상한\n'
    '    h9_limit_pairs=None,         # CPU 점검용: E1 짝을 앞(prompt_canon 순) N개만\n'
    '    h9_folds=None, h9_e2s_folds=None,  # CPU 점검용: E2·E2s fold 목록 (None이면 0~4)\n'
    '    h9_skip_full=False,          # CPU 점검용: E2 전체 학습을 건너뜀\n'
    '    h9_stop_after_runs=None,     # CPU 점검용: 이번 실행에서 E2·E2s 학습을 이만큼 마치면 NTL_STOP_AT에 걸린 것처럼 멈춤\n')

# ---------------------------------------------------------------- 16. n-gram: sample_pool까지만
s16 = get(16).split("class MultiViewVectorizer")[0].rstrip() + "\n\n# v14-H9: n-gram 학습은 하지 않습니다(위 정의만 남김).\n"
assert "def sample_pool" in s16
put(16, s16)

# ---------------------------------------------------------------- 20. 설명
sub(20, "## 4-2. DeBERTa 분류기 (v7, 세 번째 분기)\n", """## 4-2. DeBERTa 분류기 (v7, 세 번째 분기)

### v14-H9: 어려운 쌍 이진 전문가

이 노트북은 아래 정의 셀의 `DebertaClassifier`·`build_deberta`·`deb_tokenize`·`deb_collate`·`load_deb`·`deb_state`를 그대로 쓰고, 머리만 2칸으로 바꿔 쌍마다 이진 전문가를 학습합니다.

| 항목 | 값 |
|---|---|
| 시작 가중치 | `ntl_deb_v11h4_stage1.pt` (v11-H4 Stage 1b, Open Pool만 학습, train은 보지 않음, md5 `7e8c71a2…`) |
| 머리 | 2칸. 초기값 = Stage 1b 18칸 머리의 a행·b행 복사 (학습 전 z = 18칸 로짓 a − b) |
| 손실·최적화 | 2칸 CE(label smoothing 0.05), AdamW wd 0.01, 본체 lr 1e-5 / 머리 2e-4, warmup 10% + cosine, clip 1.0, fp16 autocast + GradScaler |
| 배치 | 같은 프롬프트 짝 8개 × 2지문 = 16 (마이크로 배치 짝 4개 × 누적 2), gradient checkpointing |
| E1 | S5 짝 파일(glm-5.3 `low` 행과 그 짝, train과 같은 지문과 그 짝 제외), 1 epoch, 프롬프트 순서 seed 42 |
| E2 | E1에서 시작, train 중 정답이 쌍 안이고 fold ≠ k인 지문(짝 단위), 2 epoch, seed 42 + epoch. fold 5개 + 전체 |
| E2s | E2와 같고 seed 142 + epoch (학습 잡음 대조) |
| 산출 | `ntl_pairexp_v14h9_<쌍>_oof.npz` (`z` E2 OOF, `zs` E2s OOF, `z_e1`, `z_s1h`, `ids`, `y`, `fold`, `pair`), `pairexp_<쌍>_e1.pt`·`pairexp_<쌍>_full.pt`(fp16), `curve_<쌍>.csv`, `times.json` |

- **이어 하기**: 끝난 쌍(OOF 파일이 있음)은 건너뜁니다. E1 가중치가 있으면 E1을 다시 학습하지 않고, 부분 파일(`h9_<쌍>_partial.npz`)의 끝난 E2·E2s fold도 건너뜁니다.
- **시간 멈춤**: E1 처음 50스텝(앞 5스텝 제외)의 s/스텝이 7.0을 넘거나 `NTL_STOP_AT`에 닿으면 멈춥니다.
- **점검**: T1 fold(실행 사본이 찍음), T2 가중치 md5·strict 로드·train 18칸 BA(0.5706 ± 0.003), T3 머리 복사, T4 E1 행 수·짝 구조, T5 E2 fold 분리, T6 건너뛴 스텝 1% 미만.
- 끝나면 `== H9 TRAIN DONE ==`, 실패하면 `== H9 FAIL ==`을 출력합니다.
""")

# ---------------------------------------------------------------- 22. H9 셀 (정의 + 실행)
H9_DEF = r'''# v14-H9: 어려운 쌍 이진 전문가 정의. 설계 analysis_v14/H9_pair_expert/design.md 3.1·3.3·4.1~4.3절
import hashlib, zlib
import pyarrow.parquet as pq
H9_RUNS_DONE = [0]  # 이번 실행에서 마친 E2·E2s 학습 수 (점검용 h9_stop_after_runs)
H9_TIMES_FILE = "times.json"
H9_TIMES = {"pairs": {}, "checks": {}}
# 짧은 이름: (a, b, 짝 파일, glm-5.3 gen_reasoning "low" 행과 그 짝을 뺄지). z = 로짓(a) − 로짓(b)
H9_PAIRS = {
    "gem": ("gemini-3.7-flash", "gemini-3.8-flash", "pair_gemini37_38_matched_clean.parquet", False),
    "glm": ("glm-5.3", "glm-5.3-flash", "pair_glm53_flash_matched_clean.parquet", True),
    "fg53": ("claude-fable-5", "glm-5.3", "pair_fable_glm53_matched_clean.parquet", True),
    "fgfl": ("claude-fable-5", "glm-5.3-flash", "pair_fable_glm53flash_matched_clean.parquet", False),
}


def h9_fail(msg):
    """실패 표시 줄을 찍고 멈춥니다(papermill이 실행을 멈추고, 체인은 끝 표시 줄이 없으므로 실패로 봅니다)."""
    print(f"== H9 FAIL == {msg}", flush=True)
    raise SystemExit(msg)


try:  # 셀에서 예외가 나면 실패 표시 줄을 먼저 찍습니다(Jupyter 커널에서만).
    get_ipython().set_custom_exc((Exception,), lambda shell, etype, value, tb, tb_offset=None: (
        print(f"== H9 FAIL == {etype.__name__}: {value}", flush=True), shell.showtraceback((etype, value, tb), tb_offset=tb_offset)))
except NameError:
    pass


def h9_md5(path):
    m = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            m.update(blk)
    return m.hexdigest()


def h9_save_times():
    with open(WORK_DIR / H9_TIMES_FILE, "w") as f:
        json.dump(H9_TIMES, f, ensure_ascii=False, indent=1, default=float)


class H9Stop(Exception):
    """NTL_STOP_AT에 닿음, 또는 시간 멈춤(E1 s/스텝)."""


def h9_norm(s):
    """설계 3.3절 누수 점검의 정규화: 소문자, 공백 하나로."""
    return " ".join(str(s).lower().split())


def h9_norm_w(s):
    """참고: 노트북 셀 10(풀 누수 제외)의 정규화(소문자, 글자·숫자 아닌 것을 공백 하나로)."""
    return re.sub(r"\W+", " ", str(s).lower()).strip()


def h9_units(keys, labels):
    """같은 키(프롬프트)의 행을 한 단위로 묶습니다. 단위 안은 a(라벨 0) 먼저. 키 정렬 순서. 짝이 없는 키는 1행 단위."""
    keys = np.asarray(keys).astype(str)
    order = np.lexsort((labels, keys))
    units, cur, last = [], [], None
    for i in order:
        if cur and keys[i] != last:
            units.append(np.array(cur))
            cur = []
        cur.append(int(i))
        last = keys[i]
    if cur:
        units.append(np.array(cur))
    ok = all(len(u) == 1 or (len(u) == 2 and sorted(labels[u].tolist()) == [0, 1] and keys[u[0]] == keys[u[1]]) for u in units)
    return units, ok


def h9_pool_pairs(name):
    """설계 3.3절: 짝 파일 읽기·정제. 돌려주는 값: 지문 목록, 라벨(0 = a, 1 = b), 짝 단위, 정보."""
    a, b, fname, drop_low = H9_PAIRS[name]
    path = find_optional(fname)
    if path is None:
        h9_fail(f"짝 파일 {fname}를 {INPUT_ROOT} 아래에서 찾지 못했습니다.")
    cols = [c for c in ("prompt_canon", "model", "text", "gen_reasoning") if c in pq.ParquetFile(path).schema_arrow.names]
    df = pd.read_parquet(path, columns=cols)
    df["text"] = df.text.astype(str)
    df["model"] = df.model.astype(str)
    df["prompt_canon"] = df.prompt_canon.astype(str)
    n0 = len(df)
    assert set(df.model) == {a, b}, (fname, set(df.model))
    g = df.groupby("prompt_canon").model
    assert (g.size() == 2).all() and (g.nunique() == 2).all(), f"{fname}: 프롬프트마다 두 라벨이 하나씩 있어야 합니다."
    bad = set()
    n_low = 0
    if drop_low:
        low = (df.model == "glm-5.3") & (df.get("gen_reasoning", pd.Series("", index=df.index)).astype(str) == "low")
        n_low = int(low.sum())
        bad |= set(df.prompt_canon[low])
    leak = df.text.map(h9_norm).isin(set(train.text.map(h9_norm)))
    leak_w = int(df.text.map(h9_norm_w).isin(set(train.text.map(h9_norm_w))).sum())
    bad |= set(df.prompt_canon[leak])
    df = df[~df.prompt_canon.isin(bad)].reset_index(drop=True)
    n_clean = len(df)
    if CFG["h9_limit_pairs"] is not None:
        keep = sorted(df.prompt_canon.unique())[:CFG["h9_limit_pairs"]]
        df = df[df.prompt_canon.isin(set(keep))].reset_index(drop=True)
        print(f"점검용: E1 짝을 앞 {len(keep)}개만 씁니다.")
    labels = (df.model == b).values.astype(np.int64)
    units, ok = h9_units(df.prompt_canon.values, labels)
    info = dict(file=str(path), rows_file=n0, pairs_file=n0 // 2, drop_low_rows=n_low, leak_rows=int(leak.sum()), leak_rows_wnorm=leak_w,
                dropped_pairs=len(bad), rows_clean=n_clean, rows=len(df), pairs=len(units), pair_structure_ok=bool(ok),
                label_counts=[int((labels == 0).sum()), int((labels == 1).sum())])
    return df.text.tolist(), labels, units, info


def h9_set_head(model, weight, bias):
    """머리를 새 Linear로 바꿉니다(가중치·bias 복사)."""
    h = nn.Linear(weight.shape[1], weight.shape[0])
    with torch.no_grad():
        h.weight.copy_(weight)
        h.bias.copy_(bias)
    model.head = h.to(next(model.parameters()).device)


@torch.no_grad()
def h9_predict(model, device, ids_list, pad_id):
    """길이 정렬 배치로 머리 로짓(fp32)을 돌려줍니다. deb_predict와 같은 계산이고 머리 칸 수만 model.head를 따릅니다."""
    model.eval()
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(ids_list), model.head.out_features), dtype=np.float32)
    for batch in make_batches(lengths, CFG["h9_infer_batch"], False):
        ids, mask = deb_collate(ids_list, batch, pad_id, device)
        out[batch] = model(ids, mask).float().cpu().numpy()
    if not np.isfinite(out).all():
        h9_fail(f"비정상 로짓 {int((~np.isfinite(out)).any(1).sum())}행")
    return out


def h9_z(model, device, ids_list, pad_id):
    lg = h9_predict(model, device, ids_list, pad_id)
    assert lg.shape[1] == 2
    return lg[:, 0] - lg[:, 1]


def h9_pair_eval(z, lab):
    """쌍 정확도(sign z가 라벨 a(0)와 맞음)와 이진 손실(온도 1, smoothing 없음)."""
    za = np.where(lab == 0, z, -z)
    return float((za > 0).mean()), float(np.mean(np.logaddexp(0, -za)))


def h9_save_weights(model, path, name):
    a, b = H9_PAIRS[name][:2]
    cfg = {k: v for k, v in CFG.items() if k.startswith(("deb_", "h9_"))}
    torch.save({"state": deb_state(model), "cfg": cfg, "labels": [a, b], "pair": name}, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def h9_load_weights(model, path, name):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["labels"] == list(H9_PAIRS[name][:2]) and ck["pair"] == name, f"{path}의 쌍이 {name}과 다릅니다."
    model.load_state_dict(ck["state"])  # strict


def h9_train(model, device, ids_list, labels, units, epochs, seed, name, pad_id, curve=None, probe=False):
    """짝 단위 배치로 2칸 머리 모델을 학습합니다(설계 3.1절). 마이크로 배치 = 단위(짝) h9_units_per_micro개, 누적 h9_accum.
    배치 순서: epoch마다 rng(seed + epoch)로 단위 순서를 섞음. curve = (지문 id 목록, 라벨, csv 경로)면 h9_curve_points번 쌍 정확도·손실 기록.
    probe=True면 스텝 h9_probe[0]~[1]의 s/스텝으로 시간 멈춤. 돌려주는 값: 기록 dict.
    torch 난수(dropout)는 학습 이름의 crc32로 정해 이어 하기 전후가 같게 합니다."""
    torch.manual_seed(zlib.crc32(name.encode()))
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    lr = CFG["h9_lr"]
    optim = torch.optim.AdamW([{"params": body_params, "lr": lr},
                               {"params": head_params, "lr": lr * CFG["deb_head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp_dtype == torch.float16)
    P, accum = CFG["h9_units_per_micro"], CFG["h9_accum"]
    n_micro = math.ceil(len(units) / P)
    n_steps = epochs * math.ceil(n_micro / accum)
    warmup = max(1, int(n_steps * CFG["h9_warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))
    n_rows = sum(len(u) for u in units)
    print(f"[{name}] 단위(짝) {len(units):,}개, 지문 {n_rows:,}개 | 스텝 {n_steps} (epoch {epochs}, 마이크로 배치 {n_micro}개/epoch, "
          f"짝 {P}개 × 누적 {accum}) | warmup {warmup} | lr 본체 {lr:g} / 머리 {lr * CFG['deb_head_lr_mult']:g} | 배치 seed {seed}(+epoch)", flush=True)
    rec = dict(n_units=len(units), n_rows=n_rows, n_steps=n_steps, seed=seed, epochs=epochs)
    start, step, skipped, overflow, running, n_mb = time.time(), 0, 0, 0, 0.0, 0
    t_probe = {}
    val_every = max(1, n_steps // max(1, CFG["h9_curve_points"]))

    def log_curve():
        cids, clab, cpath = curve
        zz = h9_z(model, device, cids, pad_id)
        acc, vl = h9_pair_eval(zz, clab)
        model.train()
        new = not Path(cpath).exists()
        with open(cpath, "a") as f:
            if new:
                f.write("stage,step,n_steps,train_loss,val_loss,val_pair_acc,minutes,skipped,overflow\n")
            f.write(f"{name},{step},{n_steps},{running:.5f},{vl:.5f},{acc:.5f},{(time.time() - start) / 60:.2f},{skipped},{overflow}\n")
        print(f"[{name}] 곡선 {step}/{n_steps}: train 쌍 지문 {len(clab)}행 쌍 정확도 {acc:.4f}, 손실 {vl:.4f} (train loss {running:.3f}) | "
              f"{(time.time() - start) / 60:.1f}분", flush=True)

    model.train()
    if curve is not None:
        log_curve()
    optim.zero_grad(set_to_none=True)
    log_every = max(1, n_steps // 20)
    for epoch in range(epochs):
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(units))
        micro = [np.concatenate([units[u] for u in order[i:i + P]]) for i in range(0, len(order), P)]
        for bi, batch in enumerate(micro):
            if bi % accum == 0 and time.time() > stop_at:
                model.eval()
                raise H9Stop(f"NTL_STOP_AT 도달 ({name} {step}/{n_steps} 스텝)")
            ids, mask = deb_collate(ids_list, batch, pad_id, device)
            loss = F.cross_entropy(model(ids, mask), labels_t[batch].to(device), label_smoothing=CFG["h9_label_smoothing"])
            n_mb += 1
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
            else:
                skipped += 1
            if (bi + 1) % accum and bi + 1 < len(micro):
                continue
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(optim)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < scale_before:
                overflow += 1
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if probe and step in CFG["h9_probe"]:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_probe[step] = time.time()
                if step == CFG["h9_probe"][1]:
                    sps = (t_probe[step] - t_probe[CFG["h9_probe"][0]]) / (CFG["h9_probe"][1] - CFG["h9_probe"][0])
                    rec["probe_s_per_step"] = sps
                    print(f"[{name}] 시간 점검: 스텝 {CFG['h9_probe'][0]}~{CFG['h9_probe'][1]} {sps:.3f}초/스텝 -> 예상 E1 {sps * n_steps / 60:.1f}분 "
                          f"(기준 {CFG['h9_max_s_per_step']}초/스텝)", flush=True)
                    if sps > CFG["h9_max_s_per_step"]:
                        model.eval()
                        raise H9Stop(f"시간 멈춤: E1 {sps:.3f}초/스텝 > {CFG['h9_max_s_per_step']}")
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분 | 건너뜀 {skipped}, fp16 overflow {overflow}"
                      + (f", scale {scaler.get_scale():.0f}" if scaler.is_enabled() else ""), flush=True)
            if curve is not None and (step % val_every == 0 or step == n_steps):
                log_curve()
    secs = time.time() - start
    if probe and "probe_s_per_step" not in rec and step > CFG["h9_probe"][0]:  # 스텝이 적을 때(CPU 점검): 있는 만큼으로 잼
        sps = (time.time() - t_probe[CFG["h9_probe"][0]]) / (step - CFG["h9_probe"][0])
        rec["probe_s_per_step"] = sps
        print(f"[{name}] 시간 점검(스텝 {step}개뿐): 스텝 {CFG['h9_probe'][0]}~{step} {sps:.3f}초/스텝 (기준 {CFG['h9_max_s_per_step']})", flush=True)
        if sps > CFG["h9_max_s_per_step"]:
            model.eval()
            raise H9Stop(f"시간 멈춤: E1 {sps:.3f}초/스텝 > {CFG['h9_max_s_per_step']}")
    rec.update(steps=step, skipped=skipped, overflow=overflow, micro_batches=n_mb, minutes=secs / 60, s_per_step=secs / max(1, step),
               final_loss=running)
    print(f"[{name}] 완료: {step}스텝, 건너뜀 {skipped}/{n_mb} 마이크로 배치, fp16 overflow {overflow}, {secs / 60:.1f}분 "
          f"({secs / max(1, step):.3f}초/스텝)", flush=True)
    model.eval()
    return rec
'''

H9_RUN = r'''# v14-H9 실행: T2(가중치, 18칸 BA) -> 쌍마다 [짝 파일(T4) -> 머리 복사(T3) -> E1 -> E2 fold·전체(T5) -> E2s -> 저장(T6)] -> 끝 표시
T_RUN = time.time()
if not (device.type == "cuda" or CFG["force_lora"]):
    h9_fail("GPU가 없습니다(CPU 점검은 force_lora=True).")
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
    print("GPU:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0), "| torch", torch.__version__,
          "| transformers", __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"], "| grad_ckpt", CFG["deb_grad_ckpt"])
H9_TIMES.update(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None, torch=torch.__version__,
                transformers=__import__("transformers").__version__)
pairs_run = [p.strip() for p in os.environ.get("NTL_H9_PAIRS", CFG["h9_pairs"]).split(",") if p.strip()]
assert pairs_run and all(p in H9_PAIRS for p in pairs_run), pairs_run
print(f"v14-H9 쌍: {pairs_run}", flush=True)
H9_TIMES["pairs_run"] = pairs_run
fold_of = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    fold_of[_b] = _k
print("T1 fold별 행 수:", np.bincount(fold_of).tolist(), "(fold = cv_folds. 실행 사본은 위에서 Kaggle 커널 분할 oof_v4.npz와 같은지 찍음)")
ex = CFG["h9_expect"]

# T2: 가중치 md5, strict 로드, train 2,699행 18칸 머리 BA
_t = time.time()
deb_dir = find_deberta()
print(f"DeBERTa 구조 폴더: {deb_dir}")
model, dtok = build_deberta(deb_dir, device)
PAD = dtok.pad_token_id
w_path = find_optional(CFG["h9_weights"])
if w_path is None and (WORK_DIR / CFG["h9_weights"]).exists():
    w_path = WORK_DIR / CFG["h9_weights"]
if w_path is None:
    h9_fail(f"가중치 {CFG['h9_weights']}를 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다.")
w_md5 = h9_md5(w_path)
md5_ok = CFG["h9_weights_md5"] is None or w_md5 == CFG["h9_weights_md5"]
print(f"T2 가중치 {w_path} | md5 {w_md5} (기대 {CFG['h9_weights_md5']}) -> {'맞음' if md5_ok else '어긋남'}", flush=True)
if not md5_ok:
    h9_fail("T2 어긋남: 가중치 md5가 다릅니다.")
load_deb(model, w_path)  # strict (구조·라벨·풀링·풀 모드 확인)
model.eval()
S1_STATE = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}  # Stage 1b (18칸 머리), CPU
HEAD18 = (model.head.weight.detach().cpu().clone(), model.head.bias.detach().cpu().clone())
TR_IDS = deb_tokenize(dtok, train.text.values)
L18 = h9_predict(model, device, TR_IDS, PAD)
tr_ba = balanced_accuracy_score(y, L18.argmax(1))
t2_ok = ex is None or abs(tr_ba - ex["train_ba"]) <= ex["train_ba_tol"]
print(f"T2 strict 로드 성공 | train {len(train):,}행 18칸 머리 BA {tr_ba:.4f} (기대 {ex and ex['train_ba']} ± {ex and ex['train_ba_tol']}) -> "
      f"{'맞음' if t2_ok else '어긋남'} | {time.time() - _t:.0f}초 | {elapsed()}", flush=True)
H9_TIMES["checks"]["T2"] = dict(md5=w_md5, train_ba=tr_ba, ok=bool(md5_ok and t2_ok))
H9_TIMES["stages_min_load"] = (time.time() - _t) / 60
h9_save_times()
if not t2_ok:
    h9_fail(f"T2 어긋남: train 18칸 머리 BA {tr_ba:.4f}.")


def h9_run_pair(name):
    a, b, fname, _ = H9_PAIRS[name]
    ia, ib = L2I[a], L2I[b]
    PT = H9_TIMES["pairs"].setdefault(name, {"stages_min": {}, "runs": {}, "checks": {}})
    t_pair = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out_npz = WORK_DIR / f"ntl_pairexp_v14h9_{name}_oof.npz"
    e1_path, full_path = WORK_DIR / f"pairexp_{name}_e1.pt", WORK_DIR / f"pairexp_{name}_full.pt"
    part = WORK_DIR / f"h9_{name}_partial.npz"
    curve_path = WORK_DIR / f"curve_{name}.csv"
    print(f"\n======== 쌍 {name}: {a} (라벨 0) · {b} (라벨 1) | {elapsed()}", flush=True)

    # 짝 파일 (T4)
    ptexts, plab, punits, info = h9_pool_pairs(name)
    exp_rows = None if ex is None else ex["e1_rows"][name]
    # 기대 행 수(설계 3.3절 표)는 glm-5.3 low 제외 뒤 값. train과 같은 지문이 있으면 그 짝만큼 적음
    t4_rows = exp_rows is None or (info["rows_clean"] == exp_rows if info["leak_rows"] == 0 else info["rows_clean"] < exp_rows)
    t4_ok = bool(t4_rows and info["pair_structure_ok"])
    print(f"T4 E1 짝 파일 {info['file']}: 파일 {info['rows_file']:,}행 ({info['pairs_file']:,}짝) | glm-5.3 low {info['drop_low_rows']}행, "
          f"train과 같은 지문(소문자·공백 정규화) {info['leak_rows']}행 (참고: 셀 10 정규화 {info['leak_rows_wnorm']}행) -> 뺀 짝 {info['dropped_pairs']}개 | "
          f"정제 뒤 {info['rows_clean']:,}행, 학습 {info['rows']:,}행 ({info['pairs']:,}짝, 라벨 a/b {info['label_counts']}) | 기대 {exp_rows} | "
          f"짝 구조(단위마다 같은 프롬프트 두 라벨) {info['pair_structure_ok']} -> {'맞음' if t4_ok else '어긋남'}", flush=True)
    PT["checks"]["T4"] = dict(info, expect=exp_rows, ok=t4_ok)
    if not t4_ok:
        h9_save_times()
        h9_fail(f"T4 어긋남: {name} E1 행 수 또는 짝 구조.")
    P_IDS = deb_tokenize(dtok, ptexts)
    PT["e1_trunc_rate"] = float(np.mean([len(s) >= CFG["deb_max_len"] for s in P_IDS]))

    inpair = np.isin(y, [ia, ib])
    lab_tr = np.where(y == ia, 0, 1)  # inpair 행에서만 씀
    cidx = np.where(inpair)[0]
    curve_val = ([TR_IDS[i] for i in cidx], lab_tr[cidx], curve_path)
    z_s1h = (L18[:, ia] - L18[:, ib]).astype(np.float32)

    # 머리 복사 (T3)
    model.head = nn.Linear(HEAD18[0].shape[1], K).to(device)
    model.load_state_dict(S1_STATE)
    h9_set_head(model, HEAD18[0][[ia, ib]], HEAD18[1][[ia, ib]])
    m3 = CFG["h9_t3_rows"]
    z3 = h9_z(model, device, TR_IDS[:m3], PAD)
    t3 = float(np.abs(z3 - z_s1h[:m3]).max())
    t3_ok = t3 < CFG["h9_t3_tol"]
    print(f"T3 학습 전 2칸 z vs 18칸 로짓 a − b (train 앞 {m3}행): 최대 절대 차이 {t3:.5f} (허용 < {CFG['h9_t3_tol']}) -> "
          f"{'맞음' if t3_ok else '어긋남'}", flush=True)
    PT["checks"]["T3"] = dict(max_abs=t3, ok=bool(t3_ok))
    if not t3_ok:
        h9_save_times()
        h9_fail("T3 어긋남: 머리 복사.")

    # E1
    _t = time.time()
    e1_resumed = e1_path.exists()
    if e1_resumed:
        print(f"[{name}-E1] 저장된 E1 가중치를 씁니다: {e1_path}", flush=True)
    else:
        curve_path.unlink(missing_ok=True)
        part.unlink(missing_ok=True)  # E1을 새로 학습하면 앞 부분 파일은 다른 E1에서 나온 것이므로 버림
        try:
            PT["runs"]["e1"] = h9_train(model, device, P_IDS, plab, punits, CFG["h9_e1_epochs"], CFG["h9_seed"], f"{name}-E1", PAD,
                                        curve=curve_val, probe=True)
        except H9Stop as e:
            h9_save_times()
            h9_fail(f"{e}")
        h9_save_weights(model, e1_path, name)
        PT["stages_min"]["e1"] = (time.time() - _t) / 60
    h9_load_weights(model, e1_path, name)  # 이어 하기와 같게: E2는 저장된(fp16) E1 가중치에서 시작
    E1_STATE = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    z_e1 = h9_z(model, device, TR_IDS, PAD)
    print(f"E1 가중치 저장·다시 읽기 {e1_path.name} | z_e1 쌍 지문 {len(cidx)}행 쌍 정확도 {h9_pair_eval(z_e1[cidx], lab_tr[cidx])[0]:.4f} | "
          f"{elapsed()}", flush=True)
    h9_save_times()
    del P_IDS
    gc.collect()

    # E2·E2s (부분 파일로 이어 하기)
    N = len(train)
    zz = {"e2": np.full(N, np.nan, np.float32), "e2s": np.full(N, np.nan, np.float32)}
    done = set()
    if part.exists() and e1_resumed:
        _p = np.load(part)
        zz["e2"], zz["e2s"] = _p["z"].astype(np.float32), _p["zs"].astype(np.float32)
        done = set(str(s) for s in _p["done"])
        print(f"부분 파일에서 이어 함: 끝난 학습 {sorted(done)}", flush=True)
    folds_e2 = list(range(CFG["n_folds"])) if CFG["h9_folds"] is None else list(CFG["h9_folds"])
    folds_e2s = list(range(CFG["n_folds"])) if CFG["h9_e2s_folds"] is None else list(CFG["h9_e2s_folds"])
    plan = [("e2", k) for k in folds_e2] + ([] if CFG["h9_skip_full"] else [("full", None)]) + [("e2s", k) for k in folds_e2s]
    t5 = []
    for kind, k in plan:
        tag = f"{kind}{'' if k is None else k}"
        if tag in done or (kind == "full" and full_path.exists() and e1_resumed):
            print(f"[{name}-{tag}] 이미 끝남, 건너뜀", flush=True)
            continue
        _t = time.time()
        rows = np.where(inpair & (fold_of != k))[0] if k is not None else cidx
        # T5: 학습 행에 fold k 지문이 없고 정답이 쌍 안
        bad_fold = int((fold_of[rows] == k).sum()) if k is not None else 0
        t5.append(dict(run=tag, rows=len(rows), fold_k_rows=bad_fold, all_inpair=bool(inpair[rows].all())))
        print(f"T5 [{name}-{tag}] 학습 행 {len(rows)}개, 그중 fold {k} 지문 {bad_fold}개 (기대 0), 정답이 모두 쌍 안 {bool(inpair[rows].all())}", flush=True)
        if bad_fold or not inpair[rows].all():
            PT["checks"]["T5"] = t5
            h9_save_times()
            h9_fail(f"T5 어긋남: {name}-{tag}")
        units, uok = h9_units(groups[rows], lab_tr[rows])
        if not uok:
            h9_fail(f"T4 어긋남: {name}-{tag} train 짝 구조")
        model.load_state_dict(E1_STATE)
        seed = CFG["h9_seed"] + (CFG["h9_e2s_offset"] if kind == "e2s" else 0)
        try:
            PT["runs"][tag] = h9_train(model, device, [TR_IDS[i] for i in rows], lab_tr[rows], units, CFG["h9_e2_epochs"], seed,
                                       f"{name}-{tag}", PAD)
        except H9Stop as e:
            h9_save_times()
            h9_fail(f"{e} (끝난 학습은 {part.name}에 있음)")
        PT["runs"][tag]["n_pairs"] = int(sum(len(u) == 2 for u in units))
        if kind == "full":
            h9_save_weights(model, full_path, name)
            print(f"[{name}-full] 전체 가중치 저장 {full_path.name}", flush=True)
        else:
            te = np.where(fold_of == k)[0]
            zk = h9_z(model, device, [TR_IDS[i] for i in te], PAD)
            zz[kind][te] = zk
            m = inpair[te]
            print(f"[{name}-{tag}] fold {k} 지문 {len(te)}개 z 계산 | 쌍 지문 {int(m.sum())}행 쌍 정확도 {h9_pair_eval(zk[m], lab_tr[te][m])[0]:.4f}", flush=True)
        done.add(tag)
        np.savez(str(part) + ".tmp.npz", z=zz["e2"], zs=zz["e2s"], done=np.array(sorted(done)))
        os.replace(str(part) + ".tmp.npz", part)
        PT["stages_min"][tag] = (time.time() - _t) / 60
        h9_save_times()
        H9_RUNS_DONE[0] += 1
        if CFG["h9_stop_after_runs"] is not None and H9_RUNS_DONE[0] >= CFG["h9_stop_after_runs"]:
            h9_fail(f"h9_stop_after_runs (점검용): {name}-{tag}까지 마치고 멈춤 (끝난 학습은 {part.name}에 있음)")
    PT["checks"]["T5"] = t5

    # T6: 비정상 손실로 건너뛴 마이크로 배치
    sk = sum(r.get("skipped", 0) for r in PT["runs"].values())
    nm = sum(r.get("micro_batches", 0) for r in PT["runs"].values())
    t6 = sk / max(1, nm)
    t6_ok = t6 < CFG["h9_t6_max"]
    print(f"T6 비정상 손실로 건너뛴 마이크로 배치 {sk}/{nm} ({t6:.4%}, 이번 실행 기준, 기준 < {CFG['h9_t6_max']:.0%}) -> {'맞음' if t6_ok else '어긋남'}", flush=True)
    PT["checks"]["T6"] = dict(skipped=sk, micro=nm, rate=t6, ok=bool(t6_ok))

    np.savez(out_npz, z=zz["e2"], zs=zz["e2s"], z_e1=z_e1.astype(np.float32), z_s1h=z_s1h, ids=train.id.astype(str).values.astype("U"),
             y=y, fold=fold_of, pair=np.array([a, b]), name=np.array(name))
    part.unlink(missing_ok=True)
    # 진단 (판정 안 함): z 단독 쌍 정확도(정답 쌍 안 지문), fold별
    for key, zv in (("S1H", z_s1h), ("E1", z_e1), ("E2", zz["e2"]), ("E2s", zz["e2s"])):
        mm = cidx[np.isfinite(zv[cidx])]
        if len(mm):
            acc, vl = h9_pair_eval(zv[mm], lab_tr[mm])
            per = [h9_pair_eval(zv[mm[fold_of[mm] == f]], lab_tr[mm[fold_of[mm] == f]])[0] if (fold_of[mm] == f).any() else float("nan")
                   for f in range(CFG["n_folds"])]
            print(f"  진단 {key:3s} z 단독 쌍 정확도(정답 쌍 안 {len(mm)}행) {acc:.4f}, 손실 {vl:.4f} | fold별 " + " / ".join(f"{v:.4f}" for v in per), flush=True)
    PT["stages_min"]["total"] = (time.time() - t_pair) / 60
    if device.type == "cuda":
        PT["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        print(f"GPU 메모리 최대 {PT['gpu_peak_gib']:.2f}GiB", flush=True)
    PT["md5"] = {f.name: h9_md5(f) for f in (out_npz, e1_path, full_path) if f.exists()}
    h9_save_times()
    if not t6_ok:
        h9_fail(f"T6 어긋남: {name} 건너뛴 스텝 {t6:.2%} (OOF 파일은 저장함)")
    print(f"== H9 PAIR DONE {name} == {PT['stages_min']['total']:.1f}분 | {elapsed()}", flush=True)


for _name in pairs_run:
    if (WORK_DIR / f"ntl_pairexp_v14h9_{_name}_oof.npz").exists():
        print(f"쌍 {_name}: 저장된 OOF 파일이 있어 건너뜁니다.", flush=True)
        continue
    h9_run_pair(_name)
H9_TIMES["total_min"] = (time.time() - T0) / 60
H9_TIMES["run_min"] = (time.time() - T_RUN) / 60
h9_save_times()
print("== H9 TRAIN DONE ==", elapsed(), flush=True)
'''

new_cells = [(i, c) for i, c in enumerate(cells[:22])] + [(None, code_cell(H9_DEF)), (None, code_cell(H9_RUN))]
dropped = [i for i in range(22, len(cells)) if cells[i]["cell_type"] == "code"]

# ---------------------------------------------------------------- 저장과 diff
for _, c in new_cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
nb["cells"] = [c for _, c in new_cells]
dst = ROOT / "name_that_llm_v14_H9.ipynb"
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
    a, b = (f"v11_H4 cell {i}", f"v14_H9 cell {i}") if i is not None else ("(없음)", "v14_H9 새 셀")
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
