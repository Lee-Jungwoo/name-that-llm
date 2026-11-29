"""name_that_llm_v11_H4.ipynb -> name_that_llm_v11_H11.ipynb (실험 11-H11: 공개 행 2,400개를 DeBERTa Stage 2에 더하기).

설계: analysis_v11/H11_aug_stage2/design.md 4장·5.1절. H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a, 읽기만)에서 바뀌는 것:
- CFG: deb_file_tag "v11h11", deb_stage1b False(v10 Stage 1 가중치를 그대로 Stage 1 결과로 씀), 새 키 deb_stage2_aug(True),
  deb_stage2_aug_file("ntl_h11_aug_stage2.csv", 입력 폴더 find_optional 또는 WORK_DIR), deb_stage2_aug_share(φ = 1/3).
- DeBERTa 함수 셀: deb_stage2_weights(4장 가중치 식, 공개 행 0개면 None), deb_stage2_aug_rows(파일 읽기, 없으면 assert로 멈춤).
  deb_cv의 fold 학습과 전체 학습에서 학습 텍스트·라벨에 공개 행을 붙이고 weights=로 넘김. 검증(val=)과 OOF는 fold 지문만.
  fold마다 한 줄: 행 수(train / 공개), 정규화 상수, 세 종류 가중치 값, 라벨별 무게 합 최소·최대, 가중치 최소·최대·평균.
- 시작 가중치 출력 문구("Stage 1b 안 함"), Colab 준비 셀 안내 문구, 머리말·제목·4-2장 설명.
- 그대로: n-gram, LoRA, 블렌드, 게이트, 중심화, Sinkhorn, Stage 2 하이퍼파라미터, deb_from_saved(저장 OOF가 있으면 공개 행 파일 없이 추론만).
C0b는 같은 노트북에 {"deb_stage2_aug": false, "deb_file_tag": "v11h11c0", "deb_skip_full": true}를 덮어씁니다(weights=None 경로, H4 C0와 같음).

사용: .venv/bin/python analysis_v11/H11_aug_stage2/make_v11_H11.py            # name_that_llm_v11_H11.ipynb를 새로 만듦
      .venv/bin/python analysis_v11/H11_aug_stage2/make_v11_H11.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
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

# 0. 머리말
put(0, f"""> **v11-H11 · v10 + 공개 행 2,400개를 DeBERTa Stage 2에 더하기** · {RESULT}
>
> v10에서 바뀐 것은 DeBERTa 분기(4-2장)의 Stage 2 학습 데이터뿐입니다. Stage 1은 학습하지 않고 v10 Stage 1 가중치(`ntl_deb_v10_stage1.pt`)를 그대로 씁니다. Stage 2(fold 5개 + 전체 학습)의 학습 행에 공개 데이터 2,400행(gemini-3.7-flash · gemini-3.8-flash는 c0nn1e 짝 데이터, kimi-k3 · qwen3.8-max는 markbarney 짝 데이터, 라벨마다 600행)을 더합니다. 검증과 OOF는 train fold 지문만 씁니다. 손실 가중치는 라벨마다 무게 합을 v10과 같게 두고, 대상 4개 라벨 안에서 무게의 1/3을 공개 행이 맡게 정합니다. Stage 2 하이퍼파라미터, n-gram(v8), LoRA(v9 가중치), 블렌드 가중치, 회사 게이트·중심화·Sinkhorn은 v10과 같습니다. 파일 이름은 `ntl_deb_v11h11_*`입니다. 설계는 `analysis_v11/H11_aug_stage2/design.md`, 노트북을 만든 스크립트는 `analysis_v11/H11_aug_stage2/make_v11_H11.py`입니다.
""")

# 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n"
       "> v11-H4 변경점: DeBERTa 분기의 Stage 1을 v10 Stage 1 가중치에서 **1 epoch 더** 학습합니다(아래 \"4-2. DeBERTa 분류기\"의 \"v11-H4\" 참고). "
       "나머지는 v10과 같습니다.\n>\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H11: v10 + 공개 행을 DeBERTa Stage 2에 더하기)\n\n"
    "> v11-H11 변경점: DeBERTa 분기의 Stage 2 학습 데이터에 **공개 행 2,400개**를 더합니다(아래 \"4-2. DeBERTa 분류기\"의 \"v11-H11\" 참고). "
    "Stage 1은 v10 가중치 그대로입니다. 나머지는 v10과 같습니다. (H4 노트북의 Stage 1b 코드는 `deb_stage1b=False`로 꺼 둡니다.)\n>\n")

# 6. Colab 준비 셀: 안내 문구
sub(6, '''    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
    print("v11-H11: Stage 2 공개 행:", _glob.glob("/content/data/**/ntl_h11_aug_stage2.csv", recursive=True) or "없음")
''')

# 8. CFG
sub(8, '''    deb_file_tag="v11h4",        # v11-H4: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10은 ntl_deb_v10_*). 대조군 C0는 "v11c0"
''', '''    deb_file_tag="v11h11",       # v11-H11: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10 ntl_deb_v10_*, H4 v11h4). 대조군 C0b는 "v11h11c0"
''')
sub(8, '''    deb_stage1b=True,            # v11-H4: True = 시작 가중치에서 Stage 1을 1 epoch 더(Stage 1b). False = 시작 가중치를 그대로 Stage 1 결과로 씀(C0)
''', '''    deb_stage1b=False,           # v11-H4: True = 시작 가중치에서 Stage 1을 1 epoch 더(Stage 1b). False = 시작 가중치를 그대로 Stage 1 결과로 씀 (v11-H11은 False)
''')
sub(8, '''    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0)
''', '''    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0)
    deb_stage2_aug=True,         # v11-H11: True = Stage 2(fold, 전체) 학습 행에 공개 행을 더함. False = v10과 같음(대조군 C0b)
    deb_stage2_aug_file="ntl_h11_aug_stage2.csv",  # v11-H11: 공개 행 파일(열 id, model, text, source, prompt_id). 입력 폴더 또는 WORK_DIR에서 찾음
    deb_stage2_aug_share=1 / 3,  # v11-H11: φ. 대상 라벨 안에서 공개 행이 맡는 무게 몫 (train 행 1 - φ). 라벨별 무게 합은 v10과 같음
''')

# 20. DeBERTa 설명: v11-H11 절
sub(20, "### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)\n", """### v11-H11: 공개 행을 Stage 2에 더하기

v10 Stage 2는 train fold(약 2,159행)만으로 대회 분포에 맞춥니다. 공개 데이터 가운데 train 문체에 가까운 행을 Stage 2 학습 데이터에 더해, Stage 2가 보는 대회형 지문을 늘립니다. Stage 1은 학습하지 않고 v10 Stage 1 가중치를 그대로 씁니다(`deb_stage1b=False`).

| 라벨 | 출처 | 행 수 |
|---|---|---:|
| gemini-3.7-flash · gemini-3.8-flash | c0nn1e 짝 데이터 (같은 프롬프트, em dash 없는 행) | 600 · 600 |
| kimi-k3 · qwen3.8-max | markbarney 짝 데이터 (같은 프롬프트) | 600 · 600 |

- 행은 `analysis_v11/H11_aug_stage2/h11_filter.py`가 고릅니다. train 프롬프트와 겹치는 행(누수)과 train·Open Pool과 같은 지문은 뺐습니다. 그래서 모든 fold에 같은 2,400행을 넣습니다.
- 검증 손실과 OOF는 그 fold의 train 지문만으로 잽니다.
- 손실 가중치(정규화 전): 대상이 아닌 14개 라벨의 train 행 1, 대상 4개 라벨의 train 행 1 − φ = 2/3, 대상 라벨 c의 공개 행 φ · n_t,c / 600 (n_t,c = 그 fold의 라벨 c train 행 수). 라벨마다 무게 합이 train 행 수와 같아 예측 사전 비율이 v10과 같습니다. 모든 행의 가중치 평균이 1이 되도록 한 상수를 곱합니다.
- 학습 행이 약 2.1배라 Stage 2 스텝도 약 2.1배입니다(fold 약 570스텝). 학습률·epoch·warmup 비율은 v10과 같습니다.
- `deb_stage2_aug=False`(대조군 C0b)이면 가중치 없이 v10과 같은 경로로 학습합니다.

### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)
""")

# 21. 함수: 가중치 식, 공개 행 읽기, deb_cv
sub(21, '''def deb_cv(model, tok, device):
    """현재(Stage 1) 가중치에서 fold마다 Stage 2를 학습해 OOF 로짓을 만들고, 설정에 따라 테스트 로짓을 돌려줍니다."""
    stage1 = deb_state(model, half=False)  # CPU에 fp32로 보관 (약 1.7GB)
''', '''def deb_stage2_weights(y_tr, y_aug, share):
    """v11-H11 (설계 4장): Stage 2 학습 행(train 행 다음에 공개 행) 가중치와 요약을 돌려줍니다. 공개 행이 0개면 (None, None).
    정규화 전: 대상 아닌 라벨의 train 행 1, 대상 라벨 train 행 1 - share, 대상 라벨 c의 공개 행 share * n_t,c / n_a,c.
    그래서 라벨마다 무게 합 = 그 라벨의 train 행 수(v10과 같음). 마지막에 평균이 1이 되도록 상수 하나를 곱합니다."""
    y_tr, y_aug = np.asarray(y_tr), np.asarray(y_aug)
    if len(y_aug) == 0:
        return None, None
    n_t, n_a = np.bincount(y_tr, minlength=K).astype(np.float64), np.bincount(y_aug, minlength=K).astype(np.float64)
    tgt = n_a > 0
    assert (n_t[tgt] > 0).all(), "공개 행 라벨 중 train 행이 없는 라벨이 있습니다."
    w_tr = np.where(tgt[y_tr], 1.0 - share, 1.0)
    w_aug = (share * n_t / np.maximum(n_a, 1))[y_aug]
    raw = np.concatenate([w_tr, w_aug])
    yy = np.concatenate([y_tr, y_aug])
    sums = np.bincount(yy, weights=raw, minlength=K)
    assert np.allclose(sums, n_t), "라벨별 무게 합이 train 행 수와 다릅니다."
    scale = len(raw) / raw.sum()
    w = raw * scale
    info = dict(n_train=len(y_tr), n_aug=len(y_aug), scale=float(scale), sums_min=float(sums.min()), sums_max=float(sums.max()),
                w_other=float(scale), w_tgt_train=float((1.0 - share) * scale),
                w_aug=sorted({round(float(v), 6) for v in w[len(y_tr):]}), w_min=float(w.min()), w_max=float(w.max()), w_mean=float(w.mean()))
    return w, info


def deb_stage2_aug_rows():
    """v11-H11: Stage 2에 더할 공개 행 (지문 목록, 라벨 번호). deb_stage2_aug=False면 빈 목록. 켰는데 파일이 없으면 멈춥니다."""
    if not CFG["deb_stage2_aug"]:
        print("v11-H11: deb_stage2_aug=False: Stage 2에 공개 행을 더하지 않습니다(v10과 같은 경로, 가중치 없음).")
        return [], np.zeros(0, dtype=int)
    name = CFG["deb_stage2_aug_file"]
    path = find_optional(name)
    if path is None and (WORK_DIR / name).exists():
        path = WORK_DIR / name
    assert path is not None, f"deb_stage2_aug=True인데 공개 행 파일 {name}을 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다."
    import hashlib
    aug = pd.read_csv(path, keep_default_na=False)
    assert {"id", "model", "text"} <= set(aug.columns) and aug.model.isin(LABELS).all(), f"{path}의 열이나 라벨이 다릅니다."
    assert not aug.text.map(lambda s: re.sub(r"\\W+", " ", s.lower()).strip()).isin(
        set(train.text.map(lambda s: re.sub(r"\\W+", " ", s.lower()).strip()))).any(), "공개 행에 train과 같은 지문이 있습니다."
    print(f"v11-H11: Stage 2 공개 행 {path} (md5 {hashlib.md5(open(path, 'rb').read()).hexdigest()}): {len(aug):,}행, "
          f"라벨별 {aug.model.value_counts().to_dict()}")
    return aug.text.astype(str).tolist(), aug.model.map(L2I).values.astype(int)


def deb_cv(model, tok, device):
    """현재(Stage 1) 가중치에서 fold마다 Stage 2를 학습해 OOF 로짓을 만들고, 설정에 따라 테스트 로짓을 돌려줍니다.
    v11-H11: 학습 행 = fold train 행 + 공개 행(deb_stage2_aug_rows), 가중치는 deb_stage2_weights. 검증과 OOF는 fold 지문만."""
    stage1 = deb_state(model, half=False)  # CPU에 fp32로 보관 (약 1.7GB)
    aug_texts, aug_y = deb_stage2_aug_rows()

    def stage2_data(idx, tag):
        w, info = deb_stage2_weights(y[idx], aug_y, CFG["deb_stage2_aug_share"])
        if info is None:
            print(f"[{tag}] Stage 2 학습 행: train {len(idx):,} / 공개 0 | 가중치 없음(weights=None)", flush=True)
        else:
            print(f"[{tag}] Stage 2 학습 행: train {info['n_train']:,} / 공개 {info['n_aug']:,} | φ {CFG['deb_stage2_aug_share']:.4f} | "
                  f"정규화 상수 {info['scale']:.4f} | 가중치 대상 아닌 train {info['w_other']:.4f} / 대상 train {info['w_tgt_train']:.4f} / "
                  f"공개 {info['w_aug']} | 라벨별 무게 합(정규화 전) 최소 {info['sums_min']:.1f} / 최대 {info['sums_max']:.1f} | "
                  f"가중치 최소 {info['w_min']:.4f} / 최대 {info['w_max']:.4f} / 평균 {info['w_mean']:.4f}", flush=True)
        return train.text.values[idx].tolist() + aug_texts, np.concatenate([y[idx], aug_y]).astype(int), w
''')
sub(21, '''        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}",
                              val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1])
''', '''        model.load_state_dict(stage1)
        tx, ty, tw = stage2_data(a, f"deb-stage2-fold{k}")  # v11-H11: train fold 행 + 공개 행
        fin = deb_train_stage(model, tok, device, tx, ty, CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}", weights=tw,
                              val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1])
''')
sub(21, '''        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, train.text.tolist(), y, CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], "deb-stage2-full", val_points=CFG["deb_val_points"][1])
''', '''        model.load_state_dict(stage1)
        tx, ty, tw = stage2_data(np.arange(len(train)), "deb-stage2-full")  # v11-H11: train 전체 + 공개 행
        fin = deb_train_stage(model, tok, device, tx, ty, CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], "deb-stage2-full", weights=tw,
                              val_points=CFG["deb_val_points"][1])
''')

# 22. 시작 가중치 문구
sub(22, '''| Stage 1b {'함' if CFG['deb_stage1b'] else '안 함(C0)'}")''', '''| Stage 1b {'함' if CFG['deb_stage1b'] else '안 함'}")''')
sub(22, '''                print("v11-H4 C0: 시작 가중치를 그대로 Stage 1 결과로 씁니다(Stage 1b 없음).")''',
    '''                print("v11-H11: Stage 1b 안 함. 시작 가중치를 그대로 Stage 1 결과로 씁니다.")''')

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
dst = ROOT / "name_that_llm_v11_H11.ipynb"
with open(dst, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("저장:", dst, hashlib.md5(dst.read_bytes()).hexdigest())
