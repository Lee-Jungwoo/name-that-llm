"""name_that_llm_v11_H4.ipynb -> name_that_llm_v12_H2.ipynb (실험 12-H2: GPT 전용 DeBERTa 5-way 헤드, 학습 노트북).

설계: analysis_v12/H2_gpt_head/design.md 3.2·3.3절. H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a, 읽기만)에서 바뀌는 것:
- CFG: deb_file_tag "v12h2", deb_stage1_init "ntl_deb_v11h4_stage1.pt"(H4 Stage 1b), 새 키 deb_gpt_head(True), deb_g1_file,
  deb_g1_skip(C1), deb_g1_must_exist(S43), deb_g1_lr 1e-5, deb_g1_warmup 0.05, deb_g1_epochs 1, deb_g1_seed_offset 0(배치 seed 42),
  deb_g1_budget_h, deb_g1_val_points 15, deb_g1_check_tol 0.05, deb_g2_seed 42.
- DeBERTa 함수 셀: deb_predict가 헤드 출력 수(18 또는 5)만큼 열을 만듦, save_deb/load_deb에 labels 인자(기본 LABELS).
  새 함수: gpt_head_from18(18-way 헤드의 GPT 5행을 잘라 5-way 헤드로), deb_gpt_zero_check(0스텝 점검), deb_gpt_pool(G1 데이터와
  라벨 균형 가중치), deb_gpt_cv(G2: fold k 밖 GPT 행으로 학습, fold k의 모든 행을 5-way로 예측, 전체 학습 + test 로짓), deb_gpt_run.
- DeBERTa 실행 셀: deb_gpt_head면 18-way 분기(deb_oof) 대신 GPT 헤드(gpt_oof [2,699 x 5], gpt_test)를 만듦.
- Colab 준비 셀 안내 문구, 머리말·제목·4-2장 설명.
- 그대로: n-gram, LoRA, 블렌드, 게이트, 중심화, Sinkhorn 셀, deb_train_stage(체크포인트·이어 하기·NTL_STOP_AT), v11-H4 경로(deb_gpt_head=False).
S43 = {"deb_g2_seed": 43, "deb_file_tag": "v12h2s43", "deb_skip_full": true, "deb_g1_must_exist": true} (ntl_deb_v12h2_g1.pt를 불러 G1 건너뜀),
C1 = {"deb_g1_skip": true, "deb_file_tag": "v12h2c1", "deb_skip_full": true}.

사용: .venv/bin/python analysis_v12/H2_gpt_head/make_v12_H2.py            # name_that_llm_v12_H2.ipynb를 새로 만듦
      .venv/bin/python analysis_v12/H2_gpt_head/make_v12_H2.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
"""
import ast, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT = sys.argv[1] if len(sys.argv) > 1 else "학습 전"
SRC = ROOT / "name_that_llm_v11_H4.ipynb"
SRC_MD5 = "aeb225d1d56138d4ad50e2893922c05a"
got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"{SRC.name} md5 {got} (기대 {SRC_MD5})"
nb = json.loads(SRC.read_text(encoding="utf-8"))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert get(0).startswith("> **v11-H4 ·")
assert get(6).startswith("# Colab 전용 준비")
assert get(8).startswith("import gc, glob, json")
assert get(20).startswith("## 4-2. DeBERTa 분류기")
assert get(21).startswith("# v11-H4: 파일 이름을 deb_file_tag로 정합니다")
assert get(22).startswith("deb_oof, deb_test = None, None")
assert get(24).startswith("import itertools")

# 0. 머리말
put(0, f"""> **v12-H2 · v11 + GPT 5모델 전용 DeBERTa 5-way 헤드 (학습 노트북)** · {RESULT}
>
> 이 노트북은 GPT 전용 헤드를 학습하는 노트북입니다. DeBERTa 분기(4-2장)만 바뀝니다. H4 Stage 1b 가중치(`ntl_deb_v11h4_stage1.pt`)에서 시작해, 18-way 헤드의 GPT 5행을 잘라 5-way 헤드를 만듭니다. **Stage G1**은 Open Pool의 GPT 5라벨 행(train 프롬프트와 겹치는 행 제외, 75,447행)으로 1 epoch 학습합니다(본체 lr 1e-5, 헤드 2e-4, warmup 5% + cosine, 라벨 균형 가중치). **Stage G2**는 fold마다 fold 밖 train GPT 행으로 2 epoch 학습하고, fold의 모든 행을 5-way로 예측합니다(OOF `[2,699 × 5]`). 이어서 train GPT 750행 전체로 학습한 모델로 test 5-way 로짓을 냅니다. 18-way DeBERTa 분기는 v11(H4) 결과를 그대로 씁니다. 라우팅(게이트 뒤 1순위가 GPT인 행에서 GPT 5열을 헤드와 섞기)은 서버 평가(`analysis_v12/H2_gpt_head/h2_eval.py`)에서 합니다. n-gram, LoRA, 블렌드 가중치, 회사 게이트·중심화·Sinkhorn 셀은 바꾸지 않았습니다. 파일 이름은 `ntl_deb_v12h2_*`입니다. 설계는 `analysis_v12/H2_gpt_head/design.md`, 노트북을 만든 스크립트는 `analysis_v12/H2_gpt_head/make_v12_H2.py`입니다.
""")

# 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v12-H2: GPT 전용 DeBERTa 5-way 헤드 학습)\n\n"
    "> v12-H2 변경점: DeBERTa 분기에서 **GPT 5모델만 가르는 5-way 헤드**를 따로 학습합니다(아래 \"4-2. DeBERTa 분류기\"의 \"v12-H2\" 참고). "
    "나머지 셀은 v11-H4와 같습니다.\n>\n")

# 6. Colab 준비 셀: 안내 문구만 (NTL_CFG·NTL_WORK 줄은 make_deb_run.py가 바꾸므로 그대로 둠)
sub(6, '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    # v12-H2: 이어 할 파일(ntl_deb_v12h2*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v11h4_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v12h2*") + _glob.glob("/content/out/deb_curve_v12h2*"))
    print("v12-H2: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v12-H2: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v11h4_stage1.pt", recursive=True) or "없음")
''')

# 8. CFG
sub(8, '''    deb_file_tag="v11h4",        # v11-H4: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10은 ntl_deb_v10_*). 대조군 C0는 "v11c0"
    deb_stage1_init="ntl_deb_v10_stage1.pt",  # v11-H4: Stage 1(b) 시작 가중치. 입력 폴더 또는 WORK_DIR에서 찾음. None이면 v10처럼 사전학습 모델에서 시작
''', '''    deb_file_tag="v12h2",        # v12-H2: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv. S43은 "v12h2s43", C1은 "v12h2c1" (v11-H4는 "v11h4")
    deb_stage1_init="ntl_deb_v11h4_stage1.pt",  # v12-H2: GPT 헤드의 시작 가중치(H4 Stage 1b, 18-way). 입력 폴더 또는 WORK_DIR에서 찾음 (v11-H4는 ntl_deb_v10_stage1.pt)
''')
sub(8, '''    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0)
''', '''    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0). v12-H2 S43·C1도 True
    deb_gpt_head=True,           # v12-H2: True = GPT 5라벨 전용 5-way 헤드(G1 풀 -> G2 train)를 학습. 18-way 분기는 만들지 않음. False = v11-H4 동작
    deb_g1_file="ntl_deb_v12h2_g1.pt",  # v12-H2: Stage G1 결과(fp16). 있으면 G1을 건너뜀(S43은 H2의 G1을 불러 씀). 체크포인트는 ..._g1_ckpt.pt
    deb_g1_skip=False,           # v12-H2: True = G1 없이 시작 가중치의 헤드를 잘라 바로 G2 (C1)
    deb_g1_must_exist=False,     # v12-H2: True = G1 결과가 없으면 멈춤 (S43이 G1을 다시 학습하지 않게)
    deb_g1_epochs=1, deb_g1_lr=1e-5, deb_g1_budget_h=14.0,  # v12-H2: Stage G1 (본체 lr, 헤드는 x deb_head_lr_mult). 예산은 실행 한 번 기준
    deb_g1_warmup=0.05,          # v12-H2: G1 warmup 비율 (G2는 deb_warmup 그대로)
    deb_g1_seed_offset=0,        # v12-H2: G1 배치 순서 seed = seed + 이 값 + epoch (= 42)
    deb_g1_val_points=15,        # v12-H2: G1 검증(train GPT 750행, 5-way) 횟수
    deb_g1_check_tol=0.05,       # v12-H2: 0스텝 점검 허용 최대 절대 차이 (18-way 로짓의 GPT 5열 vs 5-way 로짓, fp16 몫)
    deb_g2_seed=42,              # v12-H2: G2 배치 순서 seed (+epoch). S43은 43
''')

# 20. DeBERTa 설명: v12-H2 절
sub(20, "### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)\n", """### v12-H2: GPT 5모델 전용 5-way 헤드 (`deb_gpt_head=True`)

v11의 회사 게이트는 분기 로짓 위의 LR이고, 백본을 회사 전용으로 학습한 적은 없습니다. 이 노트북은 GPT 5모델(`gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra`)만 가르는 DeBERTa 5-way 헤드를 학습합니다. 이 설정에서는 18-way DeBERTa 분기(`deb_oof`)를 만들지 않고 `gpt_oof`, `gpt_test`만 만듭니다.

| | Stage G1 (풀) | Stage G2 (train, fold 5개 + 전체) |
|---|---|---|
| 시작 가중치 | `ntl_deb_v11h4_stage1.pt` (H4 Stage 1b). 18-way 헤드의 GPT 5행을 잘라 5-way 헤드로 씀 | fp16으로 저장한 G1 결과 `ntl_deb_v12h2_g1.pt` |
| 데이터 | Open Pool의 GPT 5라벨 행. train 프롬프트와 출처 id가 같은 행은 뺌(75,447행) | fold 밖 train의 GPT 행(약 600). 예측은 **fold의 모든 행** |
| 손실 | label smoothing 0.05, 라벨 균형 가중치 | label smoothing 0.05, 가중치 없음 |
| epoch / lr | 1 / 본체 1e-5, 헤드 2e-4 | 2 / 본체 1e-5, 헤드 2e-4 (v10 Stage 2와 같음) |
| 일정 | warmup 5% + cosine, 배치 seed 42 | warmup 10% + cosine, 배치 seed `deb_g2_seed`(42) |
| 검증 곡선 | train GPT 750행, 15점 (기록만) | fold의 GPT 행, 10점 (기록만) |

- **0스텝 점검:** train GPT 750행에서 18-way 모델 로짓의 GPT 5열과, 헤드를 바꾼 5-way 모델의 로짓이 같아야 합니다(최대 절대 차이 0.05 이하). 다르면 멈춥니다.
- G1은 30분마다 체크포인트(`ntl_deb_v12h2_g1_ckpt.pt`)를 저장하고 이어 할 수 있습니다. 끝까지 학습한 마지막 가중치를 씁니다.
- **저장 파일:** `ntl_deb_v12h2_oof.npz`(키 `oof` `[2,699 × 5]`, `ids`, `y`, `fold`, `cols`), `ntl_deb_v12h2_full.pt`, `ntl_deb_v12h2_test.npy`(test 5-way 로짓), `deb_curve_v12h2.csv`.
- 대조: S43은 같은 G1 결과에서 G2 배치 seed만 43으로 바꿉니다(`deb_file_tag="v12h2s43"`). C1은 G1 없이 H4 Stage 1b에서 바로 G2를 합니다(`deb_g1_skip=True`, `deb_file_tag="v12h2c1"`). 둘 다 fold OOF만 만듭니다.

### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)
""")

# 21. DeBERTa 함수
sub(21, '''DEB_FOLD_FILES = [f"ntl_deb_{_T}_fold{k}.pt" for k in range(CFG["n_folds"])]''',
    '''DEB_FOLD_FILES = [f"ntl_deb_{_T}_fold{k}.pt" for k in range(CFG["n_folds"])]
# v12-H2: GPT 헤드 파일. G1 결과는 태그와 따로 이름을 정합니다(S43이 H2의 G1을 불러 쓰도록)
DEB_TEST_FILE = f"ntl_deb_{_T}_test.npy"
DEB_G1_FILE = CFG["deb_g1_file"]
DEB_G1_CKPT = DEB_G1_FILE[:-3] + "_ckpt.pt"
GPT_LABELS = [l for l in LABELS if l.startswith("gpt")]
GPT_IDX = [L2I[l] for l in GPT_LABELS]''')
sub(21, '''    out = np.zeros((len(ids_list), K), dtype=np.float32)''',
    '''    out = np.zeros((len(ids_list), model.head.out_features), dtype=np.float32)  # v12-H2: 18-way 또는 GPT 5-way''')
sub(21, '''def save_deb(model, name):
    cfg = {k: v for k, v in CFG.items() if k.startswith("deb_")}
    torch.save({"state": deb_state(model), "cfg": cfg, "labels": LABELS}, WORK_DIR / name)


def load_deb(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["labels"] == LABELS, f"{path}의 라벨 순서가 다릅니다."''', '''def save_deb(model, name, labels=None):
    cfg = {k: v for k, v in CFG.items() if k.startswith("deb_")}
    torch.save({"state": deb_state(model), "cfg": cfg, "labels": LABELS if labels is None else labels}, WORK_DIR / name)


def load_deb(model, path, labels=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["labels"] == (LABELS if labels is None else labels), f"{path}의 라벨 순서가 다릅니다."''')

GPT_FUNCS = r'''


# ---- v12-H2: GPT 5모델 전용 5-way 헤드 (설계 analysis_v12/H2_gpt_head/design.md 3.2·3.3절) ----
def deb_find(name):
    """입력 폴더(find_optional)에서 먼저, 없으면 WORK_DIR에서 찾습니다."""
    p = find_optional(name)
    if p is None and (WORK_DIR / name).exists():
        p = WORK_DIR / name
    return p


def file_md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def to_gpt5(labels18):
    """18-way 라벨 번호 -> GPT 5-way 번호 (GPT_LABELS 순서)."""
    labels18 = np.asarray(labels18)
    assert np.isin(labels18, GPT_IDX).all()
    return np.searchsorted(GPT_IDX, labels18)


def gpt_head_from18(model):
    """18-way 헤드의 GPT 5행(weight, bias)을 잘라 새 5-way 헤드로 바꿉니다. 이미 5-way면 그대로 둡니다."""
    old = model.head
    if old.out_features == len(GPT_IDX):
        return
    assert old.out_features == K, old.out_features
    new = nn.Linear(old.in_features, len(GPT_IDX)).to(old.weight.device)
    with torch.no_grad():
        new.weight.copy_(old.weight[GPT_IDX])
        new.bias.copy_(old.bias[GPT_IDX])
    model.head = new


def deb_gpt_zero_check(model, tok, device, gm):
    """0스텝 점검: train GPT 행에서 18-way 로짓의 GPT 5열과 헤드를 바꾼 5-way 로짓이 같아야 합니다(최대 절대 차이 <= deb_g1_check_tol)."""
    ids = deb_tokenize(tok, train.text.values[gm])
    a = deb_predict(model, tok, device, None, ids_list=ids)[:, GPT_IDX]
    gpt_head_from18(model)
    b = deb_predict(model, tok, device, None, ids_list=ids)
    d = float(np.abs(a.astype(np.float64) - b).max())
    y5 = to_gpt5(y[gm])
    acc = float((b.argmax(1) == y5).mean())
    ba5 = float(balanced_accuracy_score(y5, b.argmax(1)))
    ok = d <= CFG["deb_g1_check_tol"]
    print(f"v12-H2 0스텝 점검 (train GPT {gm.sum()}행): 18-way 로짓의 GPT 5열 vs 5-way 로짓 최대 절대 차이 {d:.6f} "
          f"(허용 {CFG['deb_g1_check_tol']}) -> {'통과' if ok else '실패'} | 시작 가중치의 5-way 정확도 {acc:.4f}, BA {ba5:.4f}", flush=True)
    if not ok:
        raise SystemExit(f"v12-H2 0스텝 점검 실패: 최대 절대 차이 {d:.6f} > {CFG['deb_g1_check_tol']}")


def deb_gpt_pool():
    """Stage G1 데이터: Open Pool의 GPT 5라벨 행에서 출처 프롬프트 id가 train prompt_id와 같은 행을 뺌(v10 deb_drop_train_prompt_ids 규칙).
    행 가중치 = 행 수 / 5 / 그 라벨의 행 수 (평균 1)."""
    assert pool is not None, "Stage G1에는 Open Pool(ntl_open_pool.parquet)이 필요합니다."
    dp = pool
    if CFG["deb_drop_train_prompt_ids"] and "prompt_group" in dp.columns:
        tail = dp.prompt_group.fillna("").astype(str).str.split(":").str[-1]
        drop = tail.isin(set(train.prompt_id.astype(str))).values
        gdrop = drop & dp.model.isin(GPT_LABELS).values
        print(f"Stage G1: 출처의 프롬프트 id가 train prompt_id와 같은 GPT 풀 행 {int(gdrop.sum())}개를 뺍니다 "
              f"{dp.model[gdrop].value_counts().to_dict()}")
        dp = dp[~drop]
    dp = dp[dp.model.isin(GPT_LABELS).values].reset_index(drop=True)
    yl = dp.model.map({l: i for i, l in enumerate(GPT_LABELS)}).values
    counts = np.bincount(yl, minlength=len(GPT_LABELS))
    assert (counts > 0).all(), counts
    w = (len(yl) / len(GPT_LABELS) / counts)[yl]
    print(f"Stage G1 데이터: {len(dp):,}행 | 라벨별 " + ", ".join(f"{l} {c:,}" for l, c in zip(GPT_LABELS, counts))
          + f" | 행 가중치(라벨 균형) 최소 {w.min():.3f} / 최대 {w.max():.3f} / 평균 {w.mean():.3f}")
    return dp, yl, w


def deb_gpt_cv(model, tok, device, gm):
    """Stage G2: fold k 밖의 train GPT 행으로 학습하고 fold k의 모든 행을 5-way로 예측(OOF [n x 5]). 그다음 train GPT 행 전체로 학습해
    test 5-way 로짓을 냅니다(deb_skip_full이면 건너뜀). 배치 seed = deb_g2_seed + epoch."""
    start = deb_state(model, half=False)  # G2 시작 가중치(G1 결과 또는 C1의 잘라 붙인 헤드), CPU fp32
    n5, off = len(GPT_IDX), CFG["deb_g2_seed"] - CFG["seed"]
    ids_all = train.id.astype(str).values.astype("U")
    oof, done = np.zeros((len(train), n5), dtype=np.float32), []
    part = WORK_DIR / DEB_OOF_PARTIAL
    if part.exists():  # 이어 하기: 이 실행 폴더에 저장된 fold OOF는 다시 학습하지 않음
        _p = np.load(part)
        assert (_p["ids"] == ids_all).all() and _p["oof"].shape == oof.shape
        oof, done = _p["oof"].astype(np.float32), [int(v) for v in _p["done"]]
        print("이어 하기: 이미 끝난 fold", done)
    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    for k, (a, b) in enumerate(cv_folds):
        b5 = b[gm[b]]
        if k in done:
            print(f"fold {k}: (저장된 OOF) GPT 5-way BA {balanced_accuracy_score(to_gpt5(y[b5]), oof[b5].argmax(1)):.4f}")
            continue
        a5 = a[gm[a]]
        model.load_state_dict(start)
        fin = deb_train_stage(model, tok, device, train.text.values[a5].tolist(), to_gpt5(y[a5]), CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-g2-fold{k}",
                              val=(train.text.values[b5].tolist(), to_gpt5(y[b5])), val_points=CFG["deb_val_points"][1], seed_offset=off)
        if not fin:  # 덜 학습된 fold로 OOF를 만들지 않음. 끝난 fold는 부분 파일에 있으므로 다시 실행하면 이어 함
            raise SystemExit(f"G2 fold {k}가 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        oof[b] = deb_predict(model, tok, device, train.text.values[b])  # fold의 모든 행 (라우팅 대상에 GPT가 아닌 행도 있음)
        done.append(k)
        np.savez(str(part) + ".tmp.npz", oof=oof, done=np.array(done), ids=ids_all)
        os.replace(str(part) + ".tmp.npz", part)
        print(f"fold {k}: 학습 GPT 행 {len(a5)}개, 예측 행 {len(b)}개(GPT {len(b5)}개) | GPT 5-way BA "
              f"{balanced_accuracy_score(to_gpt5(y[b5]), oof[b5].argmax(1)):.4f} | {elapsed()}", flush=True)
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=ids_all, y=y, fold=fold_of, cols=np.array(GPT_LABELS))
    print(f"저장: {WORK_DIR / DEB_OOF_FILE} (oof {oof.shape})")
    if CFG["deb_skip_full"]:
        print("deb_skip_full: 전체 학습 모델을 건너뜁니다(테스트 로짓 없음).")
        return oof, None
    if (WORK_DIR / DEB_FULL_FILE).exists():  # 이어 하기
        print("저장된 전체 학습 모델을 사용합니다:", WORK_DIR / DEB_FULL_FILE)
        load_deb(model, WORK_DIR / DEB_FULL_FILE, labels=GPT_LABELS)
    else:
        model.load_state_dict(start)
        g = np.where(gm)[0]
        fin = deb_train_stage(model, tok, device, train.text.values[g].tolist(), to_gpt5(y[g]), CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], "deb-g2-full", val_points=CFG["deb_val_points"][1],
                              seed_offset=off)
        if not fin:
            raise SystemExit("G2 전체 학습이 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        save_deb(model, DEB_FULL_FILE, labels=GPT_LABELS)
    gt = deb_predict(model, tok, device, test.text.values)
    np.save(WORK_DIR / DEB_TEST_FILE, gt)
    print(f"저장: {WORK_DIR / DEB_FULL_FILE}, {WORK_DIR / DEB_TEST_FILE} (test {gt.shape})")
    return oof, gt


def deb_gpt_run(model, tok, device):
    """v12-H2 전체 흐름: (저장된 결과가 입력에 있으면 추론만) 시작 가중치 -> 0스텝 점검 -> G1 -> G2. (gpt_oof, gpt_test)를 돌려줍니다."""
    gm = np.isin(y, GPT_IDX)
    print(f"v12-H2: GPT 라벨 {GPT_LABELS} (LABELS 열 {GPT_IDX}) | train GPT 행 {int(gm.sum())}개 | 파일 태그 {_T} | "
          f"G1 {'건너뜀(C1)' if CFG['deb_g1_skip'] else DEB_G1_FILE} | G2 배치 seed {CFG['deb_g2_seed']}")
    saved = find_optional(DEB_OOF_FILE)
    if saved is not None:  # 제출 커널: 저장된 OOF + 전체 학습 모델(또는 저장된 test 로짓)
        z = np.load(saved)
        assert (z["ids"] == train.id.astype(str).values).all() and list(z["cols"]) == GPT_LABELS
        tp = find_optional(DEB_TEST_FILE)
        if tp is not None:
            gt = np.load(tp)
        else:
            gpt_head_from18(model)
            load_deb(model, find_optional(DEB_FULL_FILE), labels=GPT_LABELS)
            gt = deb_predict(model, tok, device, test.text.values)
        print("저장된 GPT 헤드 결과를 사용합니다:", saved, tp)
        return z["oof"], gt
    assert has_weights(deb_dir) or deb_find(CFG["deb_stage1_init"]) is not None, "DeBERTa 가중치가 없습니다."
    g1_path = None if CFG["deb_g1_skip"] else deb_find(DEB_G1_FILE)
    if g1_path is not None:
        gpt_head_from18(model)
        load_deb(model, g1_path, labels=GPT_LABELS)
        print(f"저장된 G1 가중치를 사용합니다(G1 건너뜀): {g1_path} (md5 {file_md5(g1_path)})")
    else:
        assert not CFG["deb_g1_must_exist"], f"G1 결과 {DEB_G1_FILE}가 {INPUT_ROOT} 아래나 {WORK_DIR}에 없습니다(deb_g1_must_exist)."
        init_path = deb_find(CFG["deb_stage1_init"])
        assert init_path is not None, f"시작 가중치 {CFG['deb_stage1_init']}를 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다."
        load_deb(model, init_path)  # 18-way (H4 Stage 1b)
        print(f"GPT 헤드 시작 가중치: {init_path} (md5 {file_md5(init_path)})")
        deb_gpt_zero_check(model, tok, device, gm)  # 여기서 헤드를 5-way로 바꿈
        if CFG["deb_g1_skip"]:
            print("v12-H2 C1: G1 없이 시작 가중치의 헤드를 잘라 바로 G2를 합니다.")
        else:
            gp, gy, gw = deb_gpt_pool()
            ck_in = find_optional(DEB_G1_CKPT)  # Kaggle에서 이어 할 때: 입력 데이터셋의 체크포인트를 실행 폴더로 복사
            if ck_in is not None and not (WORK_DIR / DEB_G1_CKPT).exists():
                import shutil
                shutil.copy(ck_in, WORK_DIR / DEB_G1_CKPT)
            finished = deb_train_stage(model, tok, device, gp.text.tolist(), gy, CFG["deb_g1_epochs"], CFG["deb_g1_lr"],
                                       CFG["deb_g1_budget_h"], "deb-g1", weights=gw, ckpt_path=WORK_DIR / DEB_G1_CKPT,
                                       val=(train.text.values[gm].tolist(), to_gpt5(y[gm])), val_points=CFG["deb_g1_val_points"],
                                       warmup_frac=CFG["deb_g1_warmup"], seed_offset=CFG["deb_g1_seed_offset"])
            if not finished:
                raise SystemExit("Stage G1이 끝나지 않았습니다. 체크포인트(" + DEB_G1_CKPT + ")에서 이어 하세요.")
            save_deb(model, DEB_G1_FILE, labels=GPT_LABELS)
            load_deb(model, WORK_DIR / DEB_G1_FILE, labels=GPT_LABELS)  # 이어 하기와 같게: G2는 저장된(fp16) G1 가중치에서 시작
            (WORK_DIR / DEB_G1_CKPT).unlink(missing_ok=True)
            if device.type == "cuda":
                print(f"Stage G1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
            del gp, gy, gw
            gc.collect()
    s = deb_predict(model, tok, device, train.text.values[gm])
    y5 = to_gpt5(y[gm])
    print(f"G2 시작 모델의 train GPT {int(gm.sum())}행 5-way 정확도 {(s.argmax(1) == y5).mean():.4f}, "
          f"BA {balanced_accuracy_score(y5, s.argmax(1)):.4f} (학습에 쓴 행이라 참고만) | {elapsed()}")
    return deb_gpt_cv(model, tok, device, gm)
'''
put(21, get(21).rstrip("\n") + GPT_FUNCS)

# 22. DeBERTa 실행 셀: deb_gpt_head 분기
sub(22, '''deb_oof, deb_test = None, None
''', '''deb_oof, deb_test = None, None
gpt_oof, gpt_test = None, None  # v12-H2: GPT 5-way 헤드 OOF [n x 5]와 test 로짓
''')
sub(22, '''
if run_deb:
''', '''
if run_deb and CFG["deb_gpt_head"]:  # v12-H2: GPT 전용 5-way 헤드만 학습합니다(18-way 분기 deb_oof는 만들지 않음)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, dtok = build_deberta(deb_dir, device)
    base_out = WORK_DIR / DEB_BASE_DIR
    base_out.mkdir(parents=True, exist_ok=True)
    dtok.save_pretrained(base_out)
    model.backbone.config.save_pretrained(base_out)
    gpt_oof, gpt_test = deb_gpt_run(model, dtok, device)
    _gm = np.isin(y, GPT_IDX)
    _y5 = to_gpt5(y[_gm])
    print(f"GPT 헤드 OOF (정답 GPT {int(_gm.sum())}행): 5-way 정확도 {(gpt_oof[_gm].argmax(1) == _y5).mean():.4f}, "
          f"BA {balanced_accuracy_score(_y5, gpt_oof[_gm].argmax(1)):.4f} | OOF {gpt_oof.shape} | "
          f"test {'없음 (deb_skip_full)' if gpt_test is None else gpt_test.shape} | {elapsed()}")
    if device.type == "cuda":
        print(f"DeBERTa 구간 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
elif run_deb:
''')

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
dst = ROOT / "name_that_llm_v12_H2.ipynb"
with open(dst, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("원본:", SRC.name, "md5", got)
print("저장:", dst, "md5", hashlib.md5(dst.read_bytes()).hexdigest())
