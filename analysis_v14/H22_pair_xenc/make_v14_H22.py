"""name_that_llm_v11_H4.ipynb -> name_that_llm_v14_H22.ipynb (실험 14-H22: 같은 프롬프트 두 지문 쌍 교차 인코더 학습).

설계: analysis_v14/H22_pair_xenc/design.md 3장·4.1절·5.1절. 원본 v11-H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a)은 읽기만 합니다.
틀은 analysis_v14/H9_pair_expert/make_v14_H9.py(같은 Stage 1b 가중치, 같은 짝 파일, 학습 셀 끄기)를 복사해 고쳤습니다.
바뀌는 것:
- 데이터 셀(셀 6~14)과 DeBERTa 정의 셀(셀 21: DebertaClassifier, build_deberta, deb_tokenize, deb_collate, load_deb, deb_predict, deb_state)은 그대로 씁니다.
- 학습은 모두 끕니다: use_lora=False(셀 19는 device만 정함), n-gram 셀(16)은 sample_pool까지만, DeBERTa 학습 셀(22)은 H22 셀 두 개(정의 + 실행)로
  바꿉니다. 블렌드·게이트·Sinkhorn·제출 셀(23~35)은 뺍니다. Open Pool은 쓰지 않습니다(학습 데이터는 S5 짝 파일 + 3자 짝 파일).
- CFG: deb_grad_ckpt=True(설계 3.1절), h22_* 설정. 학습 seed는 CFG h22_seed 또는 환경 변수 NTL_H22_SEED(기본 42, H22s = 142).
- H22 셀: Stage 1b 가중치(ntl_deb_v11h4_stage1.pt, md5 7e8c71a2…)를 strict로 읽고(T2), 백본 + 구간별 평균 풀링 + 쌍마다 머리 한 줄
  (4 × 1024, 초기값 = 18칸 머리 a행 − b행, T3)의 교차 인코더를 만듭니다. 입력 [CLS] X [SEP] Y [SEP] (max_length 640, longest_first, T5).
  짝 표(설계 3.2절, s2_ref.py 4장 규칙, T4) 중 검증 짝(crc32(prompt_canon) % 20 == 0)을 빼고 1 epoch 학습(실효 16짝 = 4 × 누적 4,
  BCE label smoothing 0.05, 짝마다 동전으로 순서 하나), 곡선 10점(검증 짝 두 순서 대칭화 정확도·손실).
  추론: needed_pairs.parquet ∪ 진짜 짝 두 순서(T7)와 검증 짝에 학습 전(S1H-X)·후 s. 시간 멈춤(처음 50스텝(앞 5스텝 제외) s/스텝 > 7.5,
  NTL_STOP_AT), T6, 끝 표시 "== H22 TRAIN DONE ==", 실패 표시 "== H22 FAIL ==".
사용: .venv/bin/python analysis_v14/H22_pair_xenc/make_v14_H22.py            # name_that_llm_v14_H22.ipynb를 새로 만들고 원본과의 코드 diff 출력
      .venv/bin/python analysis_v14/H22_pair_xenc/make_v14_H22.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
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
put(0, f"""> **v14-H22 · 같은 프롬프트 두 지문 쌍 교차 인코더 학습용** · {RESULT}
>
> 이 노트북은 실험 14-H22의 **교차 인코더 학습용**입니다. v11-H4 DeBERTa의 Stage 1b 가중치(`ntl_deb_v11h4_stage1.pt`, Open Pool만 학습, train은 보지 않음)에서 시작해, 같은 프롬프트의 두 지문을 한 입력(`[CLS] X [SEP] Y [SEP]`)에 넣고 어려운 4쌍(gem = gemini-3.7·3.8, glm = glm-5.3·flash, fg53 = fable-5·glm-5.3, fgfl = fable-5·glm-5.3-flash)마다 "X가 a, Y가 b"의 log-odds s를 내는 **쌍 교차 인코더 하나**를 풀 짝으로 학습합니다. 그다음 train 지문 순서쌍(`needed_pairs.parquet`과 진짜 짝)에 학습 전·후 s를 계산합니다. 재분배·평가는 서버(`analysis_v14/H22_pair_xenc/`)에서 합니다. 설계는 `analysis_v14/H22_pair_xenc/design.md`, 노트북을 만든 스크립트는 `analysis_v14/H22_pair_xenc/make_v14_H22.py`입니다.
""")

# ---------------------------------------------------------------- 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v14-H22: 같은 프롬프트 두 지문 쌍 교차 인코더)\n\n"
    "> v14-H22 변경점: 학습 셀을 모두 끄고, \"4-2. DeBERTa 분류기\" 뒤에 Stage 1b 가중치에서 쌍 교차 인코더를 학습하는 셀을 넣었습니다"
    "(아래 \"v14-H22\" 절 참고). 블렌드·제출 셀은 뺐습니다.\n>\n")

# ---------------------------------------------------------------- 6. Colab 준비 셀
sub(6, "# Colab 전용 준비: DeBERTa 받기, 고정판 Open Pool 확인, 경로 지정 (Kaggle에서는 건너뜀)",
    "# Colab 전용 준비: DeBERTa 구조·토크나이저·Stage 1b 가중치·짝 파일·순서쌍 목록 확인, 경로 지정 (Kaggle에서는 건너뜀)")
sub(6, '''    from huggingface_hub import snapshot_download
    snapshot_download("microsoft/deberta-v3-large", local_dir="/content/models/deberta-v3-large",
                      allow_patterns=["config.json", "spm.model", "tokenizer_config.json", "pytorch_model.bin"])
''', '''    # v14-H22: 사전학습 가중치는 받지 않습니다. v11 데이터셋의 ntl_deb_base(config·토크나이저)와 Stage 1b 가중치를 올려 둡니다.
    for _f in ("/content/data/ntl_deb_base/config.json", "/content/data/ntl_deb_base/tokenizer.json",
               "/content/data/deb-init/ntl_deb_v11h4_stage1.pt", "/content/data/h22/needed_pairs.parquet"):
        assert os.path.exists(_f), f"{_f}를 올려 두세요 (analysis_v14/H22_pair_xenc/colab/bootstrap.sh)."
''')
sub(6, '''    # v10: Open Pool은 v9와 같은 고정판(11/25 갱신 전, 231,036행)만 씁니다. 받지 않고, 올려 둔 파일의 md5를 확인합니다.
    pool_file = "/content/data/open-pool/ntl_open_pool.parquet"
    POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"
    assert os.path.exists(pool_file), f"고정판 Open Pool을 {pool_file}에 올려 두세요 (Kaggle 비공개 데이터셋 ntl-open-pool-20261118과 같은 파일)."
    with open(pool_file, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    assert md5 == POOL_MD5, f"Open Pool md5 {md5}가 고정판({POOL_MD5})과 다릅니다."
    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB, md5 {md5} (고정판)")
''', '''    # v14-H22: Open Pool은 올리지 않습니다. 학습 데이터는 S5 짝 파일 4개 + 3자 짝 파일(data/aug_pairs/matched_v14/)과
    # 풀의 glm-5.3 low 텍스트 목록(out/v14/H22/inputs/glm53_low_texts_pool.parquet)이고 /content/data/aug_pairs에 올립니다.
    import glob as _glob
    print("v14-H22: 짝 파일:", sorted(os.path.basename(p) for p in _glob.glob("/content/data/aug_pairs/*.parquet")) or "없음")
''')
sub(6, '        NTL_DEB_MODEL="/content/models/deberta-v3-large",\n',
    '        NTL_DEB_MODEL="/content/data/ntl_deb_base",  # v14-H22: 구조·토크나이저만 (가중치는 Stage 1b 파일)\n')
sub(6, '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    # v14-H22: 이어 할 파일(학습을 마친 가중치, 학습 전 점수 부분 파일)이 있으면 알려 줍니다.
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/xenc_seed*.pt") + _glob.glob("/content/out/h22_s1h_*.npz"))
    print("v14-H22: /content/out에 있는 파일(있으면 건너뛰거나 이어 함):", _have or "없음")
''')

# ---------------------------------------------------------------- 8. CFG
sub(8, "    use_lora=True,\n", "    use_lora=False,              # v14-H22: LoRA 학습 없음 (LoRA 셀은 make_batches·device 정의만 씀)\n")
sub(8, "    deb_grad_ckpt=False,         # 메모리가 모자라면 True (대신 느려짐)\n",
    "    deb_grad_ckpt=True,          # v14-H22: 설계 3.1절 (마이크로 배치 4짝(최대 640토큰) × 누적 4)\n")
sub(8, '    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True\n',
    '    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True\n'
    '    # v14-H22 (설계 3.1~3.4·4.1·5.1절): 쌍 교차 인코더. 학습 seed는 환경 변수 NTL_H22_SEED가 있으면 그것을 씀\n'
    '    h22_seed=42,                 # 짝 순서·동전·dropout·torch seed (H22s = 142). 산출 파일 이름에 들어감\n'
    '    h22_weights="ntl_deb_v11h4_stage1.pt",  # 시작 가중치(Stage 1b). 입력 폴더(INPUT_ROOT) 아래나 WORK_DIR에서 찾음\n'
    '    h22_weights_md5="7e8c71a25a23d3d0ec04957bab563d6c",  # T2. None이면 확인하지 않음(CPU 점검용)\n'
    '    h22_max_len=640,             # [CLS] X [SEP] Y [SEP] 토큰 수 상한 (longest_first)\n'
    '    h22_lr=1e-5, h22_warmup=0.1, h22_label_smoothing=0.05, h22_epochs=1,  # 머리 lr = × deb_head_lr_mult 20, AdamW wd 0.01, clip 1.0\n'
    '    h22_micro=4, h22_accum=4,    # 마이크로 배치 4짝 × 누적 4 = 실효 16짝\n'
    '    h22_val_mod=20,              # 검증 짝: zlib.crc32(prompt_canon) % 20 == 0 (학습에서 뺌, 곡선에만)\n'
    '    h22_infer_batch=32,          # 추론 배치(길이 정렬)\n'
    '    h22_probe=(5, 55), h22_max_s_per_step=7.5,  # 시간 멈춤: 스텝 5~55(50스텝) s/스텝이 이보다 크면 멈춤\n'
    '    h22_curve_points=10,         # 곡선: 검증 짝 두 순서 대칭화 정확도·손실을 잴 횟수 (기록만)\n'
    '    h22_expect=dict(train_ba=0.5706, train_ba_tol=0.003, pairs=dict(gem=6166, glm=5860, fg53=4704, fgfl=5940),\n'
    '                    true_pairs=dict(gem=150, glm=150, fg53=149, fgfl=149), needed=13398),  # T2·T4·T7. None이면 확인 안 함\n'
    '    h22_t5_rows=64,              # T5: 구간 마스크·토크나이저 일치를 볼 짝 수 (가장 긴 짝부터 절반, 나머지는 앞에서)\n'
    '    h22_t6_max=0.01,             # T6: 비정상 손실로 건너뛴 마이크로 배치 비율 상한\n'
    '    h22_limit_pairs=None,        # CPU 점검용: 쌍마다 학습 짝을 앞(표 순서) N개만\n'
    '    h22_limit_infer=None,        # CPU 점검용: 추론 순서쌍을 앞 N개(두 순서 함께)만\n'
    '    h22_limit_val=None,          # CPU 점검용: 검증 짝을 앞 N개만\n'
    '    h22_stop_after_steps=None,   # CPU 점검용: 이 스텝 수에서 NTL_STOP_AT에 걸린 것처럼 멈춤\n')

# ---------------------------------------------------------------- 16. n-gram: sample_pool까지만
s16 = get(16).split("class MultiViewVectorizer")[0].rstrip() + "\n\n# v14-H22: n-gram 학습은 하지 않습니다(위 정의만 남김).\n"
assert "def sample_pool" in s16
put(16, s16)

# ---------------------------------------------------------------- 20. 설명
sub(20, "## 4-2. DeBERTa 분류기 (v7, 세 번째 분기)\n", """## 4-2. DeBERTa 분류기 (v7, 세 번째 분기)

### v14-H22: 같은 프롬프트 두 지문 쌍 교차 인코더

아래 정의 셀의 `build_deberta`·`deb_predict`·`load_deb`·`deb_state`를 그대로 쓰고, 백본 위에 구간별 평균 풀링과 쌍마다 머리 한 줄을 얹어 두 지문을 함께 읽는 교차 인코더를 학습합니다.

| 항목 | 값 |
|---|---|
| 시작 가중치 | `ntl_deb_v11h4_stage1.pt` (v11-H4 Stage 1b, Open Pool만 학습, train은 보지 않음, md5 `7e8c71a2…`) |
| 입력 | `[CLS] X [SEP] Y [SEP]`, 최대 640토큰, longest_first (지문마다 따로 토크나이즈해 이어 붙이고, 토크나이저의 짝 입력과 같은지 T5에서 확인) |
| 풀링 | X 구간 평균 h_X, Y 구간 평균 h_Y (DeBERTa-v3에는 segment embedding이 없어 구간별로 풂) |
| 머리 | s_p(X, Y) = w_p · dropout(h_X − h_Y), 쌍마다 한 줄(4 × 1024), bias 없음. 초기값 w_p = 18칸 머리 a행 − b행 |
| 손실·최적화 | BCE with logits (목표 1 = "X가 a", label smoothing 0.05), AdamW wd 0.01, 본체 lr 1e-5 / 머리 2e-4, warmup 10% + cosine, clip 1.0, fp16 autocast + GradScaler |
| 배치 | 실효 16짝 = 마이크로 배치 4짝 × 누적 4, gradient checkpointing, 4쌍을 섞어서 (행마다 자기 쌍 머리만 손실) |
| 데이터 | 짝 파일 4개 + 3자 짝(짝 파일에 없는 프롬프트만), glm-5.3 low와 train과 같은 지문이 든 짝 제외 (gem 6,166 / glm 5,860 / fg53 4,704 / fgfl 5,940). 검증 짝(crc32 % 20 == 0)은 학습에서 뺌. 1 epoch, 짝마다 동전으로 순서 하나 |
| 산출 | `xenc_scores_s<seed>.parquet` (i, j, id_i, id_j, pair, s, s_s1h), `val_scores_s<seed>.parquet`, `curve_s<seed>.csv`, `times_s<seed>.json`, 가중치 `xenc_seed<seed>.pt`(fp16) |

- **이어 하기**: 가중치 파일이 있으면 학습을 건너뛰고 추론만 합니다. 학습 전 점수 부분 파일(`h22_s1h_s<seed>.npz`)이 있으면 학습 전 추론도 건너뜁니다.
- **시간 멈춤**: 처음 50스텝(앞 5스텝 제외)의 s/스텝이 7.5를 넘거나 `NTL_STOP_AT`에 닿으면 멈춥니다.
- **점검**: T1 fold·ids, T2 가중치 md5·strict 로드·train 18칸 BA(0.5706 ± 0.003), T3 머리 초기값, T4 짝 수, T5 구간 마스크, T6 건너뛴 스텝 1% 미만, T7 추론 순서쌍.
- 끝나면 `== H22 TRAIN DONE ==`, 실패하면 `== H22 FAIL ==`을 출력합니다.
""")

# ---------------------------------------------------------------- 22. H22 셀 (정의 + 실행)
H22_DEF = r'''# v14-H22: 쌍 교차 인코더 정의. 설계 analysis_v14/H22_pair_xenc/design.md 3·4.1·5.1절
import hashlib, zlib
import pyarrow.parquet as pq
# 짧은 이름: (a, b, 짝 파일). 머리 출력 s_p(X, Y) = "X가 a이고 Y가 b"의 log-odds (반대 순서 대비)
H22_PAIRS = {
    "gem": ("gemini-3.7-flash", "gemini-3.8-flash", "pair_gemini37_38_matched_clean.parquet"),
    "glm": ("glm-5.3", "glm-5.3-flash", "pair_glm53_flash_matched_clean.parquet"),
    "fg53": ("claude-fable-5", "glm-5.3", "pair_fable_glm53_matched_clean.parquet"),
    "fgfl": ("claude-fable-5", "glm-5.3-flash", "pair_fable_glm53flash_matched_clean.parquet"),
}
H22_NAMES = list(H22_PAIRS)
H22_TRIPLES = "triples_fable_glm53_flash_v14.parquet"
H22_LOW = "glm53_low_texts_pool.parquet"     # 풀(ntl_open_pool.parquet)의 glm-5.3 gen_reasoning low 텍스트 (prep_inputs.py)
H22_NEEDED = "needed_pairs.parquet"          # S2 s2_ref.py 3장 산출 (열 i, j, pair, id_i, id_j)
H22_SEED = int(os.environ.get("NTL_H22_SEED", CFG["h22_seed"]))
H22_TAG = f"s{H22_SEED}"
H22_FILES = dict(scores=f"xenc_scores_{H22_TAG}.parquet", val=f"val_scores_{H22_TAG}.parquet", curve=f"curve_{H22_TAG}.csv",
                 times=f"times_{H22_TAG}.json", weights=f"xenc_seed{H22_SEED}.pt", s1h=f"h22_s1h_{H22_TAG}.npz")
H22_TIMES = {"seed": H22_SEED, "checks": {}, "stages_min": {}}


def h22_fail(msg):
    """실패 표시 줄을 찍고 멈춥니다(papermill이 실행을 멈추고, 체인은 끝 표시 줄이 없으므로 실패로 봅니다)."""
    print(f"== H22 FAIL == {msg}", flush=True)
    raise SystemExit(msg)


try:  # 셀에서 예외가 나면 실패 표시 줄을 먼저 찍습니다(Jupyter 커널에서만).
    get_ipython().set_custom_exc((Exception,), lambda shell, etype, value, tb, tb_offset=None: (
        print(f"== H22 FAIL == {etype.__name__}: {value}", flush=True), shell.showtraceback((etype, value, tb), tb_offset=tb_offset)))
except NameError:
    pass


def h22_md5(path):
    m = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            m.update(blk)
    return m.hexdigest()


def h22_save_times():
    with open(WORK_DIR / H22_FILES["times"], "w") as f:
        json.dump(H22_TIMES, f, ensure_ascii=False, indent=1, default=float)


class H22Stop(Exception):
    """NTL_STOP_AT에 닿음, 또는 시간 멈춤(s/스텝)."""


def h22_find(name):
    p = find_optional(name)
    if p is None and (WORK_DIR / name).exists():
        p = WORK_DIR / name
    if p is None:
        h22_fail(f"{name}를 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다.")
    return p


def h22_pair_table():
    """설계 3.2절 짝 표. S2 s2_ref.py 4장 코드를 그대로 옮겼습니다(TEXT = train.text).
    돌려주는 값: DataFrame(pair, prompt_canon, ta(a 지문), tb(b 지문), from), 쌍별 정보."""
    low_txt = set()
    for n in ("glm", "fg53"):
        p = pd.read_parquet(h22_find(H22_PAIRS[n][2]))
        low_txt |= set(p.loc[(p.model == "glm-5.3") & (p.gen_reasoning == "low"), "text"])
    low_txt |= set(pd.read_parquet(h22_find(H22_LOW)).text)
    tri = pd.read_parquet(h22_find(H22_TRIPLES))
    train_norm = set(pd.Series(train.text.values).str.lower().str.split().str.join(" "))
    out, info = [], {}
    for n in H22_NAMES:
        a, bb = H22_PAIRS[n][:2]
        p = pd.read_parquet(h22_find(H22_PAIRS[n][2]))
        rows = []
        for k, g in p.groupby("prompt_canon"):
            ta = g.loc[g.model == a, "text"].tolist()
            tb = g.loc[g.model == bb, "text"].tolist()
            if len(ta) == 1 and len(tb) == 1:
                rows.append((k, ta[0], tb[0], "pair_file"))
        have = {r[0] for r in rows}
        if n != "gem":
            for k, g in tri[tri.model.isin([a, bb])].groupby("prompt_canon"):
                if k in have:
                    continue
                ta = g.loc[g.model == a, "text"].tolist()
                tb = g.loc[g.model == bb, "text"].tolist()
                if len(ta) == 1 and len(tb) == 1:
                    rows.append((k, ta[0], tb[0], "triples"))
        t = pd.DataFrame(rows, columns=["prompt_canon", "ta", "tb", "from"])
        n0 = len(t)
        npf0 = int((t["from"] == "pair_file").sum())
        glm53 = "ta" if a == "glm-5.3" else ("tb" if bb == "glm-5.3" else None)
        lowm = t[glm53].isin(low_txt) if glm53 else pd.Series(False, index=t.index)
        nrm = lambda s: s.str.lower().str.split().str.join(" ")
        leak = nrm(t.ta).isin(train_norm) | nrm(t.tb).isin(train_norm)
        t = t[~lowm & ~leak].reset_index(drop=True)
        # 짝 구조: 짝마다 두 지문이 같은 prompt_canon의 a·b 지문 (짝 파일·3자 짝에서 다시 찾아 확인)
        src = pd.concat([p[["prompt_canon", "model", "text"]], tri.loc[tri.model.isin([a, bb]), ["prompt_canon", "model", "text"]]])
        key = set(zip(src.prompt_canon, src.model, src.text))
        struct = bool(all((k, a, x) in key and (k, bb, w) in key for k, x, w in zip(t.prompt_canon, t.ta, t.tb)))
        info[n] = dict(pair_file=npf0, pair_file_left=int((t["from"] == "pair_file").sum()), triples=int((t["from"] == "triples").sum()),
                       low=int(lowm.sum()), leak=int(leak.sum()), final=len(t), first=n0, struct_ok=struct)
        t.insert(0, "pair", n)
        out.append(t)
    return pd.concat(out, ignore_index=True), info


def h22_tokenize(tok, texts, chunk=10000):
    """지문마다 특수 토큰 없이 토큰 id(int32)."""
    texts, out = list(texts), []
    for i in range(0, len(texts), chunk):
        out += [np.asarray(s, dtype=np.int32) for s in tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]]
    return out


def h22_trunc(n1, n2, m):
    """tokenizers(Rust) longest_first와 같은 길이 자르기: 두 지문 토큰 수 합이 m(= 최대 길이 − 특수 토큰 3개)을 넘으면
    짧은 쪽을 두고 긴 쪽을 m − 짧은 쪽으로, 짧은 쪽도 m/2를 넘으면 둘 다 m/2(앞 지문 내림, 뒤 지문 올림)로."""
    if n1 + n2 <= m:
        return n1, n2
    swap = n1 > n2
    if swap:
        n1, n2 = n2, n1
    n2 = n1 if n1 > m else max(n1, m - n1)
    if n1 + n2 > m:
        n1 = m // 2
        n2 = n1 + m % 2
    if swap:
        n1, n2 = n2, n1
    return n1, n2


class H22Seqs:
    """지문 토큰 목록 TOK에서 [CLS] X [SEP] Y [SEP] 짝 입력을 만듭니다."""

    def __init__(self, tok_ids, cls_id, sep_id, pad_id, max_len):
        self.T, self.cls, self.sep, self.pad, self.m = tok_ids, cls_id, sep_id, pad_id, max_len - 3

    def build(self, x, yy):
        lx, ly = h22_trunc(len(self.T[x]), len(self.T[yy]), self.m)
        seq = np.concatenate([[self.cls], self.T[x][:lx], [self.sep], self.T[yy][:ly], [self.sep]]).astype(np.int64)
        return seq, lx, ly

    def length(self, x, yy):
        lx, ly = h22_trunc(len(self.T[x]), len(self.T[yy]), self.m)
        return lx + ly + 3

    def collate(self, xs, ys, device):
        built = [self.build(x, yy) for x, yy in zip(xs, ys)]
        width = max(len(s) for s, _, _ in built)
        n = len(built)
        ids = torch.full((n, width), self.pad, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.long)
        xm = torch.zeros((n, width), dtype=torch.float32)
        ym = torch.zeros((n, width), dtype=torch.float32)
        for r, (s, lx, ly) in enumerate(built):
            ids[r, :len(s)] = torch.from_numpy(s)
            mask[r, :len(s)] = 1
            xm[r, 1:1 + lx] = 1        # X 구간: [CLS] 뒤 ~ 첫 [SEP] 앞
            ym[r, 2 + lx:2 + lx + ly] = 1  # Y 구간: 첫 [SEP] 뒤 ~ 끝 [SEP] 앞
        return ids.to(device), mask.to(device), xm.to(device), ym.to(device)


class H22XEnc(nn.Module):
    """쌍 교차 인코더: DeBERTa 백본 + 구간별 평균 풀링 + 쌍마다 머리 한 줄. 출력 s [B, 4] (열 = H22_NAMES 순서)."""

    def __init__(self, backbone, w4, amp_dtype):
        super().__init__()
        self.backbone, self.amp_dtype = backbone, amp_dtype
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(w4.shape[1], w4.shape[0], bias=False)
        with torch.no_grad():
            self.head.weight.copy_(w4)

    def forward(self, input_ids, attention_mask, xm, ym):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h.float()
        hx = (h * xm.unsqueeze(-1)).sum(1) / xm.sum(1, keepdim=True).clamp(min=1)
        hy = (h * ym.unsqueeze(-1)).sum(1) / ym.sum(1, keepdim=True).clamp(min=1)
        return self.head(self.drop(hx - hy))


@torch.no_grad()
def h22_score(model, seqs, xs, ys, device):
    """순서쌍 (xs[k], ys[k])의 s [n, 4] (fp32). 길이 정렬 배치."""
    model.eval()
    xs, ys = np.asarray(xs), np.asarray(ys)
    lengths = np.array([seqs.length(x, yy) for x, yy in zip(xs, ys)])
    out = np.zeros((len(xs), len(H22_NAMES)), dtype=np.float32)
    for batch in make_batches(lengths, CFG["h22_infer_batch"], False):
        out[batch] = model(*seqs.collate(xs[batch], ys[batch], device)).float().cpu().numpy()
    if not np.isfinite(out).all():
        h22_fail(f"비정상 s {int((~np.isfinite(out)).any(1).sum())}행")
    return out


def h22_val_eval(s_ab, s_ba, pidx):
    """검증 짝 두 순서 대칭화 c = (s(a, b) − s(b, a)) / 2 (자기 쌍 머리). 정확도 sign(c) > 0, 손실 log(1 + e^−c). 쌍별·전체."""
    r = np.arange(len(pidx))
    c = (s_ab[r, pidx] - s_ba[r, pidx]) / 2
    res = {"all": (float((c > 0).mean()), float(np.mean(np.logaddexp(0, -c))))}
    for k, n in enumerate(H22_NAMES):
        m = pidx == k
        if m.any():
            res[n] = (float((c[m] > 0).mean()), float(np.mean(np.logaddexp(0, -c[m]))))
    return res


def h22_save_weights(model, path):
    cfg = {k: v for k, v in CFG.items() if k.startswith(("deb_", "h22_"))}
    torch.save({"state": deb_state(model), "cfg": cfg, "pairs": {n: list(H22_PAIRS[n][:2]) for n in H22_NAMES}, "seed": H22_SEED},
               str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def h22_load_weights(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["pairs"] == {n: list(H22_PAIRS[n][:2]) for n in H22_NAMES} and ck["seed"] == H22_SEED, f"{path}의 쌍·seed가 다릅니다."
    model.load_state_dict(ck["state"])  # strict


def h22_train(model, device, seqs, tr, val, pad_id):
    """설계 3.1절 학습. tr = dict(x, y, p, t): X 지문 번호, Y 지문 번호, 쌍 번호, 목표(1 = X가 a). 순서는 이미 섞여 있음.
    val = (xa, xb, p): 검증 짝 (a 지문, b 지문, 쌍 번호). 곡선은 h22_curve_points번 + 시작점."""
    torch.manual_seed(H22_SEED)
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    lr = CFG["h22_lr"]
    optim = torch.optim.AdamW([{"params": body_params, "lr": lr},
                               {"params": head_params, "lr": lr * CFG["deb_head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp_dtype == torch.float16)
    P, accum = CFG["h22_micro"], CFG["h22_accum"]
    n = len(tr["x"])
    n_micro = math.ceil(n / P)
    n_steps = CFG["h22_epochs"] * math.ceil(n_micro / accum)
    warmup = max(1, int(n_steps * CFG["h22_warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    ls = CFG["h22_label_smoothing"]
    target = torch.tensor(tr["t"] * (1 - ls) + ls / 2, dtype=torch.float32)  # 1 -> 0.975, 0 -> 0.025
    pidx = torch.tensor(tr["p"], dtype=torch.long)
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))
    print(f"[H22-{H22_TAG}] 학습 짝 {n:,}개 | 스텝 {n_steps} (epoch {CFG['h22_epochs']}, 마이크로 배치 {n_micro}개/epoch, 짝 {P}개 × 누적 {accum}) | "
          f"warmup {warmup} | lr 본체 {lr:g} / 머리 {lr * CFG['deb_head_lr_mult']:g} | seed {H22_SEED}", flush=True)
    rec = dict(n_pairs=n, n_steps=n_steps, seed=H22_SEED, warmup=warmup)
    start, step, skipped, overflow, running, n_mb = time.time(), 0, 0, 0, 0.0, 0
    t_probe = {}
    val_every = max(1, n_steps // max(1, CFG["h22_curve_points"]))
    cpath = WORK_DIR / H22_FILES["curve"]
    VS = {}

    def log_curve():
        xa, xb, vp = val
        s_ab = h22_score(model, seqs, xa, xb, device)
        s_ba = h22_score(model, seqs, xb, xa, device)
        if step == 0:
            VS["s1h"] = (s_ab, s_ba)
        res = h22_val_eval(s_ab, s_ba, vp)
        model.train()
        new = not cpath.exists()
        with open(cpath, "a") as f:
            if new:
                f.write("step,n_steps,train_loss,pair,val_acc,val_loss,n_val,minutes,skipped,overflow\n")
            for key, (acc, vl) in res.items():
                nv = len(vp) if key == "all" else int((vp == H22_NAMES.index(key)).sum())
                f.write(f"{step},{n_steps},{running:.5f},{key},{acc:.5f},{vl:.5f},{nv},{(time.time() - start) / 60:.2f},{skipped},{overflow}\n")
        print(f"[H22-{H22_TAG}] 곡선 {step}/{n_steps}: 검증 짝 {len(vp)}개 대칭화 정확도 {res['all'][0]:.4f}, 손실 {res['all'][1]:.4f} | "
              + ", ".join(f"{k} {v[0]:.4f}" for k, v in res.items() if k != "all") + f" (train loss {running:.3f}) | {(time.time() - start) / 60:.1f}분",
              flush=True)

    cpath.unlink(missing_ok=True)
    model.train()
    log_curve()
    optim.zero_grad(set_to_none=True)
    log_every = max(1, n_steps // 40)
    micro = [np.arange(i, min(i + P, n)) for i in range(0, n, P)]
    for bi, batch in enumerate(micro):
        if bi % accum == 0 and (time.time() > stop_at or (CFG["h22_stop_after_steps"] is not None and step >= CFG["h22_stop_after_steps"])):
            model.eval()
            raise H22Stop(f"NTL_STOP_AT 도달 ({step}/{n_steps} 스텝)")
        ids, mask, xm, ym = seqs.collate(tr["x"][batch], tr["y"][batch], device)
        s = model(ids, mask, xm, ym)
        bt = torch.as_tensor(batch)
        sel = s.gather(1, pidx[bt].to(device).unsqueeze(1)).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(sel, target[bt].to(device))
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
        if step in CFG["h22_probe"]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_probe[step] = time.time()
            if step == CFG["h22_probe"][1]:
                sps = (t_probe[step] - t_probe[CFG["h22_probe"][0]]) / (CFG["h22_probe"][1] - CFG["h22_probe"][0])
                rec["probe_s_per_step"] = sps
                print(f"[H22-{H22_TAG}] 시간 점검: 스텝 {CFG['h22_probe'][0]}~{CFG['h22_probe'][1]} {sps:.3f}초/스텝 -> 예상 학습 {sps * n_steps / 60:.1f}분 "
                      f"(기준 {CFG['h22_max_s_per_step']}초/스텝)", flush=True)
                if sps > CFG["h22_max_s_per_step"]:
                    model.eval()
                    raise H22Stop(f"시간 멈춤: {sps:.3f}초/스텝 > {CFG['h22_max_s_per_step']}")
        if step % log_every == 0:
            print(f"[H22-{H22_TAG}] {step}/{n_steps} loss {running:.4f} | {(time.time() - start) / 60:.1f}분 | 건너뜀 {skipped}, fp16 overflow {overflow}"
                  + (f", scale {scaler.get_scale():.0f}" if scaler.is_enabled() else ""), flush=True)
        if step % val_every == 0 or step == n_steps:
            log_curve()
    secs = time.time() - start
    if "probe_s_per_step" not in rec and step > CFG["h22_probe"][0]:  # 스텝이 적을 때(CPU 점검): 있는 만큼으로 잼
        sps = (time.time() - t_probe[CFG["h22_probe"][0]]) / (step - CFG["h22_probe"][0])
        rec["probe_s_per_step"] = sps
        print(f"[H22-{H22_TAG}] 시간 점검(스텝 {step}개뿐): 스텝 {CFG['h22_probe'][0]}~{step} {sps:.3f}초/스텝 (기준 {CFG['h22_max_s_per_step']})", flush=True)
        if sps > CFG["h22_max_s_per_step"]:
            model.eval()
            raise H22Stop(f"시간 멈춤: {sps:.3f}초/스텝 > {CFG['h22_max_s_per_step']}")
    rec.update(steps=step, skipped=skipped, overflow=overflow, micro_batches=n_mb, minutes=secs / 60, s_per_step=secs / max(1, step),
               final_loss=running)
    print(f"[H22-{H22_TAG}] 완료: {step}스텝, 건너뜀 {skipped}/{n_mb} 마이크로 배치, fp16 overflow {overflow}, {secs / 60:.1f}분 "
          f"({secs / max(1, step):.3f}초/스텝)", flush=True)
    model.eval()
    return rec, VS
'''

H22_RUN = r'''# v14-H22 실행: T1 -> T2(가중치, 18칸 BA) -> 교차 인코더(T3) -> 짝 표(T4) -> 토큰·구간(T5) -> 순서쌍(T7) -> 학습 전 s
#   -> 학습(시간 멈춤, 곡선) -> 가중치 저장·다시 읽기 -> 학습 후 s -> 저장(T6) -> 끝 표시
T_RUN = time.time()
if not (device.type == "cuda" or CFG["force_lora"]):
    h22_fail("GPU가 없습니다(CPU 점검은 force_lora=True).")
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
    print("GPU:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0), "| torch", torch.__version__,
          "| transformers", __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"], "| grad_ckpt", CFG["deb_grad_ckpt"])
H22_TIMES.update(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None, torch=torch.__version__,
                 transformers=__import__("transformers").__version__)
print(f"v14-H22 seed {H22_SEED} | 산출 {H22_FILES}", flush=True)
ex = CFG["h22_expect"]
L2N = {n: (L2I[H22_PAIRS[n][0]], L2I[H22_PAIRS[n][1]]) for n in H22_NAMES}

# T1: fold(실행 사본이 oof_v4.npz fold로 바꾼 cv_folds), ids·y (oof_v10.npz가 있으면)
fold_of = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    fold_of[_b] = _k
t1 = dict(fold_rows=np.bincount(fold_of).tolist())
_v10 = find_optional("oof_v10.npz") or (Path(os.environ["NTL_V10_REF"]) if os.environ.get("NTL_V10_REF") else None)
if _v10 is not None and Path(_v10).exists():
    _z = np.load(_v10, allow_pickle=True)
    t1.update(ids_same=bool((_z["ids"].astype(str) == train.id.astype(str).values).all()), y_same=bool((_z["y"] == y).all()))
print(f"T1 fold별 행 수: {t1['fold_rows']} | oof_v10.npz와 ids 같음 {t1.get('ids_same')}, y 같음 {t1.get('y_same')}", flush=True)
H22_TIMES["checks"]["T1"] = t1
if t1.get("ids_same") is False or t1.get("y_same") is False:
    h22_fail("T1 어긋남: ids·y")

# T2: 가중치 md5, strict 로드, train 2,699행 18칸 머리 BA (지문 하나 입력)
_t = time.time()
deb_dir = find_deberta()
print(f"DeBERTa 구조 폴더: {deb_dir}")
model18, dtok = build_deberta(deb_dir, device)
PAD = dtok.pad_token_id
w_path = h22_find(CFG["h22_weights"])
w_md5 = h22_md5(w_path)
md5_ok = CFG["h22_weights_md5"] is None or w_md5 == CFG["h22_weights_md5"]
print(f"T2 가중치 {w_path} | md5 {w_md5} (기대 {CFG['h22_weights_md5']}) -> {'맞음' if md5_ok else '어긋남'}", flush=True)
if not md5_ok:
    h22_fail("T2 어긋남: 가중치 md5가 다릅니다.")
load_deb(model18, w_path)  # strict (구조·라벨·풀링·풀 모드 확인)
model18.eval()
L18 = deb_predict(model18, dtok, device, train.text.values)
tr_ba = balanced_accuracy_score(y, L18.argmax(1))
t2_ok = ex is None or abs(tr_ba - ex["train_ba"]) <= ex["train_ba_tol"]
print(f"T2 strict 로드 성공 | train {len(train):,}행 18칸 머리 BA {tr_ba:.4f} (기대 {ex and ex['train_ba']} ± {ex and ex['train_ba_tol']}) -> "
      f"{'맞음' if t2_ok else '어긋남'} | {time.time() - _t:.0f}초 | {elapsed()}", flush=True)
H22_TIMES["checks"]["T2"] = dict(md5=w_md5, train_ba=tr_ba, ok=bool(md5_ok and t2_ok))
H22_TIMES["stages_min"]["load"] = (time.time() - _t) / 60
h22_save_times()
if not t2_ok:
    h22_fail(f"T2 어긋남: train 18칸 머리 BA {tr_ba:.4f}.")

# 교차 인코더 (T3: 머리 초기값 = 18칸 머리 a행 − b행)
W18 = model18.head.weight.detach().cpu().clone()
W4 = torch.stack([W18[L2N[n][0]] - W18[L2N[n][1]] for n in H22_NAMES])
xenc = H22XEnc(model18.backbone, W4, model18.amp_dtype).to(device)
del model18
gc.collect()
t3 = max(float((xenc.head.weight.detach().cpu()[k] - (W18[L2N[n][0]] - W18[L2N[n][1]])).abs().max()) for k, n in enumerate(H22_NAMES))
print(f"T3 머리 초기값 w_p − (18칸 머리 a행 − b행) 최대 절대 차이 {t3:.3g} (기대 0) | 머리 {tuple(xenc.head.weight.shape)}, bias 없음 "
      f"{xenc.head.bias is None} -> {'맞음' if t3 == 0 else '어긋남'}", flush=True)
H22_TIMES["checks"]["T3"] = dict(max_abs=t3, ok=t3 == 0)
if t3 != 0:
    h22_fail("T3 어긋남: 머리 초기값")

# 짝 표 (T4)
_t = time.time()
PT, pinfo = h22_pair_table()
t4 = True
for n in H22_NAMES:
    i_ = pinfo[n]
    okn = (ex is None or i_["final"] == ex["pairs"][n]) and i_["struct_ok"]
    t4 &= okn
    print(f"T4 {n}: 짝 파일 {i_['pair_file']}개 중 남음 {i_['pair_file_left']} | 3자 짝에서 더함 {i_['triples']} | glm-5.3 low 제외 {i_['low']} | "
          f"train 누수 제외 {i_['leak']} | 최종 {i_['final']}짝 (처음 {i_['first']}, 기대 {ex and ex['pairs'][n]}) | 짝마다 같은 prompt_canon의 a·b 지문 "
          f"{i_['struct_ok']} -> {'맞음' if okn else '어긋남'}", flush=True)
H22_TIMES["checks"]["T4"] = dict(info=pinfo, ok=bool(t4))
if not t4:
    h22_save_times()
    h22_fail("T4 어긋남: 짝 수 또는 짝 구조")
PT["val"] = PT.prompt_canon.map(lambda k: zlib.crc32(str(k).encode()) % CFG["h22_val_mod"] == 0)
print(f"검증 짝(crc32 % {CFG['h22_val_mod']} == 0): " + ", ".join(f"{n} {int((PT.val & (PT.pair == n)).sum())}" for n in H22_NAMES)
      + f" | 합 {int(PT.val.sum())} / {len(PT)} -> 학습 짝 {int((~PT.val).sum())}", flush=True)

# 지문 목록: train 2,699행이 앞(번호 = train 행 번호), 그다음 짝 표 지문
TEXTS = list(train.text.values)
_idx = {}
for t_ in list(PT.ta) + list(PT.tb):
    if t_ not in _idx:
        _idx[t_] = len(TEXTS)
        TEXTS.append(t_)
PT["xa"] = PT.ta.map(_idx).astype(np.int64)
PT["xb"] = PT.tb.map(_idx).astype(np.int64)
TOK = h22_tokenize(dtok, TEXTS)
SEQ = H22Seqs(TOK, dtok.cls_token_id, dtok.sep_token_id, PAD, CFG["h22_max_len"])
print(f"지문 {len(TEXTS):,}개 토크나이즈 (train {len(train):,} + 짝 {len(TEXTS) - len(train):,}) | {time.time() - _t:.0f}초 | {elapsed()}", flush=True)

# T5: 구간 마스크 = 지문 토큰 수(잘린 짝은 잘린 뒤), 두 구간 겹치지 않음, 토크나이저 짝 입력과 같음
nt5 = CFG["h22_t5_rows"]
plen = np.array([SEQ.length(a_, b_) for a_, b_ in zip(PT.xa, PT.xb)])
pick = list(np.argsort(-plen)[:nt5 // 2]) + list(range(nt5 - nt5 // 2))
ok5, n_tr5 = True, 0
for r in pick:
    a_, b_ = int(PT.xa[r]), int(PT.xb[r])
    for x_, y_ in ((a_, b_), (b_, a_)):
        ids_, mask_, xm_, ym_ = SEQ.collate(np.array([x_]), np.array([y_]), torch.device("cpu"))
        ref = dtok(TEXTS[x_], TEXTS[y_], truncation="longest_first", max_length=CFG["h22_max_len"])["input_ids"]
        lx, ly = h22_trunc(len(TOK[x_]), len(TOK[y_]), CFG["h22_max_len"] - 3)
        n_tr5 += int(lx < len(TOK[x_]) or ly < len(TOK[y_]))
        ok5 &= ids_[0].tolist() == list(ref) and int(xm_.sum()) == lx and int(ym_.sum()) == ly and float((xm_ * ym_).sum()) == 0
        ok5 &= ids_[0, 0].item() == dtok.cls_token_id and ids_[0, 1 + lx].item() == dtok.sep_token_id and ids_[0, 2 + lx + ly].item() == dtok.sep_token_id
        ok5 &= (lx == len(TOK[x_]) and ly == len(TOK[y_])) or len(ref) == CFG["h22_max_len"]
trunc_rate = float(np.mean(plen > CFG["h22_max_len"])) if len(plen) else 0.0
full_len = np.array([len(TOK[a_]) + len(TOK[b_]) + 3 for a_, b_ in zip(PT.xa, PT.xb)])
print(f"T5 짝 {len(pick)}개 × 두 순서: 구간 마스크 = 지문 토큰 수(잘린 짝 {n_tr5}개는 잘린 뒤), 겹치지 않음, 토크나이저(X, Y, longest_first, "
      f"{CFG['h22_max_len']}) 입력과 같음 -> {'맞음' if ok5 else '어긋남'} | 학습 짝 중 {CFG['h22_max_len']}토큰 넘어 잘리는 비율 "
      f"{float(np.mean(full_len > CFG['h22_max_len'])):.4f}, 509 넘는 비율 {float(np.mean(full_len > 509)):.4f}", flush=True)
H22_TIMES["checks"]["T5"] = dict(n=len(pick), truncated_checked=n_tr5, ok=bool(ok5), trunc_rate=float(np.mean(full_len > CFG["h22_max_len"])),
                                 over509=float(np.mean(full_len > 509)))
if not ok5:
    h22_save_times()
    h22_fail("T5 어긋남: 구간 마스크 또는 토큰")

# 학습 짝: 짝마다 동전(rng seed)으로 순서 하나, 4쌍을 섞어 rng로 순서
TRP = PT[~PT.val].reset_index(drop=True)
if CFG["h22_limit_pairs"] is not None:
    TRP = TRP.groupby("pair", sort=False).head(CFG["h22_limit_pairs"]).reset_index(drop=True)
    print(f"점검용: 쌍마다 학습 짝 앞 {CFG['h22_limit_pairs']}개만 ({len(TRP)}개)")
rng = np.random.default_rng(H22_SEED)
coin = rng.integers(0, 2, len(TRP))          # 1 = (a, b) 순서
perm = rng.permutation(len(TRP))
pnum = TRP.pair.map({n: k for k, n in enumerate(H22_NAMES)}).values
TR = dict(x=np.where(coin == 1, TRP.xa, TRP.xb)[perm], y=np.where(coin == 1, TRP.xb, TRP.xa)[perm], p=pnum[perm], t=coin[perm].astype(np.float32))
print(f"학습 짝 {len(TRP):,}개 (쌍별 " + ", ".join(f"{n} {int((TRP.pair == n).sum())}" for n in H22_NAMES) + f") | (a, b) 순서 비율 {coin.mean():.4f} | "
      f"첫 8개 (쌍, 목표) {[(H22_NAMES[p_], int(t_)) for p_, t_ in zip(TR['p'][:8], TR['t'][:8])]}", flush=True)
VP = PT[PT.val].reset_index(drop=True)
if CFG["h22_limit_val"] is not None:
    VP = VP.head(CFG["h22_limit_val"])
VAL = (VP.xa.values, VP.xb.values, VP.pair.map({n: k for k, n in enumerate(H22_NAMES)}).values)

# 추론 순서쌍 (T7): needed_pairs ∪ 진짜 짝(쌍마다 프롬프트의 a·b 지문 첫 행) 두 순서
NP = pd.read_parquet(h22_find(H22_NEEDED))
id_ok = bool((train.id.astype(str).values[NP.i.values] == NP.id_i.astype(str).values).all() and (train.id.astype(str).values[NP.j.values] == NP.id_j.astype(str).values).all())
NP = NP[["i", "j", "pair"]].assign(needed=True)
tp = []
for n in H22_NAMES:
    a_, b_ = L2N[n]
    for p_ in np.unique(groups):
        ia = np.where((groups == p_) & (y == a_))[0]
        ib = np.where((groups == p_) & (y == b_))[0]
        if len(ia) and len(ib):
            tp += [(int(ia[0]), int(ib[0]), n), (int(ib[0]), int(ia[0]), n)]
TP = pd.DataFrame(tp, columns=["i", "j", "pair"]).assign(true_pair=True)
INF = NP.merge(TP, on=["i", "j", "pair"], how="outer")
INF["needed"] = INF.needed.fillna(False).astype(bool)
INF["true_pair"] = INF.true_pair.fillna(False).astype(bool)
INF = INF.sort_values(["pair", "i", "j"]).reset_index(drop=True)
keys = set(zip(INF.i, INF.j, INF.pair))
both = all((j_, i_, p_) in keys for i_, j_, p_ in keys)
ntp = {n: int((TP.pair == n).sum()) // 2 for n in H22_NAMES}
t7 = id_ok and both and (ex is None or (len(NP) == ex["needed"] and ntp == ex["true_pairs"]))
print(f"T7 추론 순서쌍: needed_pairs {len(NP):,}개 (기대 {ex and ex['needed']}, id_i·id_j = train id {id_ok}) ∪ 진짜 짝 {ntp} (기대 {ex and ex['true_pairs']}) × 두 순서 "
      f"= {len(INF):,}개 (두 목록 겹침 {int((INF.needed & INF.true_pair).sum())}) | 모든 (i, j)에 (j, i)도 있음 {both} -> {'맞음' if t7 else '어긋남'}", flush=True)
H22_TIMES["checks"]["T7"] = dict(needed=len(NP), true_pairs=ntp, union=len(INF), both_orders=bool(both), ids=id_ok, ok=bool(t7))
if not t7:
    h22_save_times()
    h22_fail("T7 어긋남: 추론 순서쌍")
if CFG["h22_limit_infer"] is not None:
    _u = INF[INF.i < INF.j].head(CFG["h22_limit_infer"] // 2)
    _k = set(zip(_u.i, _u.j, _u.pair)) | set(zip(_u.j, _u.i, _u.pair))
    INF = INF[[(i_, j_, p_) in _k for i_, j_, p_ in zip(INF.i, INF.j, INF.pair)]].reset_index(drop=True)
    print(f"점검용: 추론 순서쌍 {len(INF)}개만", flush=True)
UIJ = INF[["i", "j"]].drop_duplicates().sort_values(["i", "j"]).reset_index(drop=True)  # 머리 4줄을 한 번에 내므로 (i, j)마다 한 번
print(f"순전파할 (i, j) {len(UIJ):,}개 | 검증 짝 {len(VP):,}개 × 두 순서 | {elapsed()}", flush=True)
H22_TIMES["n_forward_pairs"] = len(UIJ)
h22_save_times()

# 학습 전 s (S1H-X): 순서쌍과 검증 짝 (부분 파일로 이어 하기)
s1h_path = WORK_DIR / H22_FILES["s1h"]
_t = time.time()
if s1h_path.exists():
    _p = np.load(s1h_path)
    assert (_p["i"] == UIJ.i.values).all() and (_p["j"] == UIJ.j.values).all() and len(_p["v_ab"]) == len(VP)
    S_S1H, V_S1H = _p["s"], (_p["v_ab"], _p["v_ba"])
    print(f"학습 전 s: 부분 파일 {s1h_path.name}에서 읽음", flush=True)
else:
    S_S1H = h22_score(xenc, SEQ, UIJ.i.values, UIJ.j.values, device)
    V_S1H = (h22_score(xenc, SEQ, VAL[0], VAL[1], device), h22_score(xenc, SEQ, VAL[1], VAL[0], device))
    np.savez(str(s1h_path) + ".tmp.npz", s=S_S1H, i=UIJ.i.values, j=UIJ.j.values, v_ab=V_S1H[0], v_ba=V_S1H[1])
    os.replace(str(s1h_path) + ".tmp.npz", s1h_path)
H22_TIMES["stages_min"]["infer_s1h"] = (time.time() - _t) / 60
_r = h22_val_eval(*V_S1H, VAL[2])
print(f"학습 전 s {len(UIJ):,}개 + 검증 짝 | {(time.time() - _t) / 60:.1f}분 | 검증 짝 대칭화 정확도 " + ", ".join(f"{k} {v[0]:.4f}" for k, v in _r.items())
      + f" | {elapsed()}", flush=True)
h22_save_times()

# 학습 (가중치 파일이 있으면 건너뜀)
wfile = WORK_DIR / H22_FILES["weights"]
_t = time.time()
if wfile.exists():
    print(f"[H22-{H22_TAG}] 저장된 가중치를 씁니다(학습 건너뜀): {wfile}", flush=True)
else:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        H22_TIMES["train"], _ = h22_train(xenc, device, SEQ, TR, VAL, PAD)
    except H22Stop as e:
        h22_save_times()
        h22_fail(f"{e}")
    if device.type == "cuda":
        H22_TIMES["gpu_peak_gib_train"] = torch.cuda.max_memory_allocated() / 2**30
        print(f"학습 GPU 메모리 최대 {H22_TIMES['gpu_peak_gib_train']:.2f}GiB", flush=True)
    h22_save_weights(xenc, wfile)
    H22_TIMES["stages_min"]["train"] = (time.time() - _t) / 60
h22_load_weights(xenc, wfile)  # 이어 하기·커널과 같게: 저장된(fp16) 가중치로 추론
xenc.eval()
h22_save_times()

# 학습 후 s
_t = time.time()
S_AFT = h22_score(xenc, SEQ, UIJ.i.values, UIJ.j.values, device)
V_AFT = (h22_score(xenc, SEQ, VAL[0], VAL[1], device), h22_score(xenc, SEQ, VAL[1], VAL[0], device))
H22_TIMES["stages_min"]["infer_after"] = (time.time() - _t) / 60
_r = h22_val_eval(*V_AFT, VAL[2])
print(f"학습 후 s {len(UIJ):,}개 + 검증 짝 | {(time.time() - _t) / 60:.1f}분 | 검증 짝 대칭화 정확도 " + ", ".join(f"{k} {v[0]:.4f}" for k, v in _r.items())
      + f" | {elapsed()}", flush=True)

# 저장
pos = {(i_, j_): k for k, (i_, j_) in enumerate(zip(UIJ.i.values, UIJ.j.values))}
row = np.array([pos[(i_, j_)] for i_, j_ in zip(INF.i, INF.j)])
col = INF.pair.map({n: k for k, n in enumerate(H22_NAMES)}).values
OUTDF = pd.DataFrame(dict(i=INF.i.values.astype(np.int64), j=INF.j.values.astype(np.int64), id_i=train.id.astype(str).values[INF.i.values],
                          id_j=train.id.astype(str).values[INF.j.values], pair=INF.pair.values, s=S_AFT[row, col], s_s1h=S_S1H[row, col],
                          needed=INF.needed.values, true_pair=INF.true_pair.values))
for k, n in enumerate(H22_NAMES):  # 진단용: 네 머리 모두
    OUTDF[f"s_{n}"] = S_AFT[row, k]
OUTDF.to_parquet(WORK_DIR / H22_FILES["scores"], index=False)
vc = VAL[2]
r_ = np.arange(len(vc))
VDF = pd.DataFrame(dict(pair=[H22_NAMES[k] for k in vc], prompt_canon=VP.prompt_canon.values, s_ab=V_AFT[0][r_, vc], s_ba=V_AFT[1][r_, vc],
                        s1h_ab=V_S1H[0][r_, vc], s1h_ba=V_S1H[1][r_, vc]))
VDF.to_parquet(WORK_DIR / H22_FILES["val"], index=False)
sym = OUTDF.merge(OUTDF[["i", "j", "pair", "s"]].rename(columns={"i": "j", "j": "i", "s": "s_rev"}), on=["i", "j", "pair"])
cons = float((np.sign(sym.s) == -np.sign(sym.s_rev)).mean())
print(f"저장: {H22_FILES['scores']} {len(OUTDF):,}행, {H22_FILES['val']} {len(VDF):,}행 | 순서 일관성 sign(s(i, j)) = −sign(s(j, i)) 비율 {cons:.4f} | "
      f"|s| 중앙값 {np.median(np.abs(OUTDF.s)):.3f}, 99% {np.percentile(np.abs(OUTDF.s), 99):.3f}", flush=True)
H22_TIMES["order_consistency"] = cons

# T6: 비정상 손실로 건너뛴 마이크로 배치
tr_rec = H22_TIMES.get("train", {})
t6 = tr_rec.get("skipped", 0) / max(1, tr_rec.get("micro_batches", 0)) if tr_rec else 0.0
t6_ok = t6 < CFG["h22_t6_max"]
print(f"T6 비정상 손실로 건너뛴 마이크로 배치 {tr_rec.get('skipped')}/{tr_rec.get('micro_batches')} ({t6:.4%}, 기준 < {CFG['h22_t6_max']:.0%}) "
      f"-> {'맞음' if t6_ok else '어긋남'}{'' if tr_rec else ' (이번 실행은 학습을 건너뜀)'}", flush=True)
H22_TIMES["checks"]["T6"] = dict(rate=t6, ok=bool(t6_ok))
if device.type == "cuda":
    H22_TIMES["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
H22_TIMES["md5"] = {f: h22_md5(WORK_DIR / f) for f in (H22_FILES["scores"], H22_FILES["val"], H22_FILES["weights"]) if (WORK_DIR / f).exists()}
H22_TIMES["total_min"] = (time.time() - T0) / 60
H22_TIMES["run_min"] = (time.time() - T_RUN) / 60
h22_save_times()
if not t6_ok:
    h22_fail(f"T6 어긋남: 건너뛴 스텝 {t6:.2%} (산출은 저장함)")
print("== H22 TRAIN DONE ==", elapsed(), flush=True)
'''

new_cells = [(i, c) for i, c in enumerate(cells[:22])] + [(None, code_cell(H22_DEF)), (None, code_cell(H22_RUN))]
dropped = [i for i in range(22, len(cells)) if cells[i]["cell_type"] == "code"]

# ---------------------------------------------------------------- 저장과 diff
for _, c in new_cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
nb["cells"] = [c for _, c in new_cells]
dst = ROOT / "name_that_llm_v14_H22.ipynb"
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
    a, b = (f"v11_H4 cell {i}", f"v14_H22 cell {i}") if i is not None else ("(없음)", "v14_H22 새 셀")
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
