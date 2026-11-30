"""name_that_llm_v11_H4.ipynb -> name_that_llm_v12_H5.ipynb (실험 12-H5: 같은 프롬프트 짝 순위 손실 + KL로 DeBERTa Stage 2 다시 학습).

설계: analysis_v12/H5_pair_rank/design.md 3장. H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a, 읽기만)에서 바뀌는 것:
- CFG: deb_file_tag "v12h5", deb_stage1_init "ntl_deb_v11h4_stage1.pt"(H4 Stage 1b, fp16 저장분), deb_stage1b False(Stage 1b 학습 없음),
  새 키 deb_pair_rank(True), deb_pair_lambda 0.5, deb_pair_margin 1.0, deb_pair_kl_beta 0.1, deb_pair_lambda_warmup 0.2,
  deb_pair_per_micro 4, deb_pair_seed 1000, deb_pair_save_folds(True, S1 지시: H5 fold 가중치 fp16 저장).
- DeBERTa 함수 셀:
  * 짝 손실 함수 묶음(deb_pair_rank_loss, deb_kl_ref, deb_pair_list, DEB_PAIRS). 단위 점검(unit_pair.py)이 이 묶음만 잘라 exec합니다.
  * deb_train_stage에 pair 인자(기본 None). None이면 H4와 같은 코드 경로(C0). pair가 있으면 무작위 마이크로 배치 손실 = CE + β·KL,
    갱신마다 짝 마이크로 배치 accum개(짝 4개 = 지문 8개, 손실 λ_t·L_pair + β·KL, CE 없음)를 더합니다. 곡선 파일에 CE·짝·KL·짝 정확도·λ 열.
  * deb_pair_cv: fold마다 C0 -> p_ref -> H5, 그다음 전체(C0 -> p_ref -> C0 test -> H5 -> H5 test). 단계별 부분 파일로 이어 하기.
- DeBERTa 실행 셀: deb_pair_rank면 deb_cv 대신 deb_pair_cv.
- Colab 준비 셀 안내 문구, 머리말·제목·4-2장 설명.
- 그대로: n-gram, LoRA, 블렌드, 게이트, 중심화, Sinkhorn 셀, deb_cv, deb_pair_rank=False 경로.

사용: .venv/bin/python analysis_v12/H5_pair_rank/make_v12_H5.py            # name_that_llm_v12_H5.ipynb를 새로 만듦
      .venv/bin/python analysis_v12/H5_pair_rank/make_v12_H5.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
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
put(0, f"""> **v12-H5 · v11 + 같은 프롬프트 짝 순위 손실로 DeBERTa Stage 2 다시 학습 (학습 노트북)** · {RESULT}
>
> 이 노트북은 DeBERTa Stage 2를 다시 학습하는 노트북입니다. DeBERTa 분기(4-2장)만 바뀝니다. Stage 1은 H4 Stage 1b 가중치(`ntl_deb_v11h4_stage1.pt`, fp16 저장분)를 그대로 씁니다(Stage 1b 학습 없음). fold마다 **C0**(CE만, v11-H4와 같은 코드·설정)를 학습하고, 그 모델의 학습 지문 로짓을 기준 분포 p_ref로 저장한 뒤, **H5**(CE + λ·짝 순위 손실 + β·KL(p_ref ‖ p))를 학습합니다. 짝은 docs/08의 헷갈리는 8쌍에서 fold 학습 프롬프트의 같은 프롬프트 두 답입니다. λ 0.5(처음 20% 스텝 동안 0에서 올림), 마진 1.0, β 0.1입니다. n-gram, LoRA, 블렌드 가중치, 회사 게이트·중심화·Sinkhorn 셀은 바꾸지 않았습니다. 파일 이름은 `ntl_deb_v12h5_*`(C0는 `ntl_deb_v12h5c0_*`)입니다. 설계는 `analysis_v12/H5_pair_rank/design.md`, 노트북을 만든 스크립트는 `analysis_v12/H5_pair_rank/make_v12_H5.py`입니다.
""")

# 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v12-H5: DeBERTa Stage 2에 같은 프롬프트 짝 순위 손실)\n\n"
    "> v12-H5 변경점: DeBERTa Stage 2 손실에 **같은 프롬프트 짝 순위 손실과 기준 모델 KL**을 더합니다(아래 \"4-2. DeBERTa 분류기\"의 \"v12-H5\" 참고). "
    "나머지 셀은 v11-H4와 같습니다.\n>\n")

# 6. Colab 준비 셀: 안내 문구만 (NTL_CFG·NTL_WORK 줄은 make_deb_run.py가 바꾸므로 그대로 둠)
sub(6, '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    # v12-H5: 이어 할 파일(ntl_deb_v12h5*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v11h4_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v12h5*") + _glob.glob("/content/out/deb_curve_v12h5*"))
    print("v12-H5: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v12-H5: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v11h4_stage1.pt", recursive=True) or "없음")
''')

# 8. CFG
sub(8, '''    deb_file_tag="v11h4",        # v11-H4: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10은 ntl_deb_v10_*). 대조군 C0는 "v11c0"
    deb_stage1_init="ntl_deb_v10_stage1.pt",  # v11-H4: Stage 1(b) 시작 가중치. 입력 폴더 또는 WORK_DIR에서 찾음. None이면 v10처럼 사전학습 모델에서 시작
    deb_stage1b=True,            # v11-H4: True = 시작 가중치에서 Stage 1을 1 epoch 더(Stage 1b). False = 시작 가중치를 그대로 Stage 1 결과로 씀(C0)
''', '''    deb_file_tag="v12h5",        # v12-H5: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv. 같은 실행의 C0는 ntl_deb_<tag>c0_* (v11-H4는 "v11h4")
    deb_stage1_init="ntl_deb_v11h4_stage1.pt",  # v12-H5: Stage 1 = H4 Stage 1b 가중치(fp16 저장분). 입력 폴더 또는 WORK_DIR에서 찾음 (v11-H4는 ntl_deb_v10_stage1.pt)
    deb_stage1b=False,           # v12-H5: False = 시작 가중치를 그대로 Stage 1 결과로 씀(Stage 1b 학습 없음). v11-H4는 True
''')
sub(8, '''    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0)
''', '''    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0)
    deb_pair_rank=True,          # v12-H5: True = fold마다 C0(CE) -> p_ref -> H5(CE + λ·짝 순위 + β·KL), 그다음 전체. False = v11-H4 동작(deb_cv)
    deb_pair_lambda=0.5,         # v12-H5: 짝 순위 손실 가중치 λ (목표값)
    deb_pair_lambda_warmup=0.2,  # v12-H5: λ를 처음 이 비율의 갱신 동안 0에서 목표값으로 선형으로 올림: λ_t = λ·min(1, step / (0.2·n_steps))
    deb_pair_margin=1.0,         # v12-H5: 마진 m (로짓 단위, 온도 없음). L_pair = softplus(m − s)
    deb_pair_kl_beta=0.1,        # v12-H5: KL(p_ref ‖ p) 가중치 β (온도 1, batchmean). 무작위·짝 마이크로 배치 모두
    deb_pair_per_micro=4,        # v12-H5: 짝 마이크로 배치 하나 = 짝 4개(지문 8개). 갱신마다 짝 마이크로 배치 deb_grad_accum개
    deb_pair_seed=1000,          # v12-H5: 짝 순서 rng = default_rng(deb_pair_seed + epoch)
    deb_pair_save_folds=True,    # v12-H5: H5 fold 가중치(ntl_deb_<tag>_fold<k>.pt, fp16)를 WORK_DIR에 저장(S1 지시, 판정에는 안 씀). C0 fold 가중치는 저장 안 함
''')

# 20. DeBERTa 설명: v12-H5 절
sub(20, "### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)\n", """### v12-H5: 같은 프롬프트 짝 순위 손실 (`deb_pair_rank=True`)

v11에서 헷갈리는 쌍(gemini-3.7·3.8, glm-5.3·5.3-flash, claude-fable-5·glm 등)은 쌍 AUC가 거의 움직이지 않았습니다. 같은 프롬프트의 두 답을 나란히 놓으면 주제 성분이 빠지므로, Stage 2 손실에 짝 순위 항을 더합니다. Stage 1은 H4 Stage 1b 가중치를 그대로 씁니다.

$$L = \\text{CE}_{ls=0.05} + \\lambda_t \\cdot L_{\\text{pair}} + \\beta \\cdot \\text{KL}(p_{\\text{ref}} \\,\\|\\, p)$$

| 항목 | 값 |
|---|---|
| 짝 | docs/08의 8쌍. fold 학습 프롬프트에서 두 라벨의 답이 다 있는 (프롬프트, 쌍)마다 하나(fold당 약 958개) |
| L_pair | s = (z_a[i] − z_a[j]) − (z_b[i] − z_b[j]) (x_a: 라벨 i의 답, x_b: 같은 프롬프트 라벨 j의 답), softplus(m − s)의 짝 평균, m = 1.0 |
| λ | 0.5. 처음 20% 갱신 동안 0에서 0.5로 선형으로 올림 |
| β, p_ref | 0.1. p_ref = 같은 fold C0 모델(학습 끝)의 학습 지문 로짓(eval 모드) |
| 배치 | 한 갱신 = 무작위 마이크로 배치 2개(지문 8개, C0와 같은 순서, 손실 CE + β·KL) + 짝 마이크로 배치 2개(짝 4개, 손실 λ_t·L_pair + β·KL, CE 없음). 각 손실은 /2 |
| 짝 순서 | epoch마다 `default_rng(1000 + epoch)`로 섞어 앞에서부터 4개씩. 모자라면 같은 rng로 한 번 더 섞어 이어 붙임 |

- **실행 순서:** fold k마다 C0 학습 → fold k OOF 저장 → 같은 모델로 학습 지문 로짓(p_ref) 저장 → Stage 1을 다시 불러 H5 학습 → fold k OOF 저장. 그다음 전체: C0 → p_ref(train 2,699) → C0 test 로짓 → H5 → H5 test 로짓.
- **이어 하기:** 단계마다 부분 파일(`ntl_deb_v12h5c0_oof_partial.npz`, `ntl_deb_v12h5_pref.npz`, `ntl_deb_v12h5_oof_partial.npz`)을 저장하고, 다시 실행하면 끝난 단계를 건너뜁니다.
- **저장 파일:** `ntl_deb_v12h5_oof.npz`, `ntl_deb_v12h5c0_oof.npz`(키 `oof` `[2,699 × 18]`, `ids`, `y`, `fold`), `ntl_deb_v12h5_pref.npz`, `ntl_deb_v12h5_full.pt`, `ntl_deb_v12h5_test.npy`, `ntl_deb_v12h5c0_test.npy`, H5 fold 가중치 `ntl_deb_v12h5_fold<k>.pt`, 곡선 `deb_curve_v12h5.csv`(CE·짝·KL 손실, 학습 짝 정확도, λ 열).
- `deb_pair_rank=False`면 v11-H4와 같은 코드 경로(`deb_cv`)로 돕니다.

### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)
""")

# 21. DeBERTa 함수
PAIR_FUNCS = r'''

# ---- v12-H5 짝 손실 시작 (설계 analysis_v12/H5_pair_rank/design.md 3.2·3.3절. unit_pair.py가 이 묶음만 잘라 exec합니다) ----
DEB_PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
             ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
             ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # analysis_v12/pair_table/pair_v10_v11.py의 PAIRS


def deb_pair_rank_loss(z_a, z_b, ci, cj, margin):
    """짝 순위 손실. z_a: 라벨 i 답의 로짓 [P, K], z_b: 같은 프롬프트 라벨 j 답의 로짓 [P, K], ci·cj: [P].
    s = (z_a[i] − z_a[j]) − (z_b[i] − z_b[j]) (행 bias·주제 성분은 빠짐), 손실 = softplus(margin − s)의 평균. (손실, s)를 돌려줍니다."""
    r = torch.arange(len(ci), device=z_a.device)
    z_a, z_b = z_a.float(), z_b.float()
    s = (z_a[r, ci] - z_a[r, cj]) - (z_b[r, ci] - z_b[r, cj])
    return F.softplus(margin - s).mean(), s


def deb_kl_ref(z, z_ref):
    """KL(p_ref ‖ p), 온도 1, 행 평균(batchmean)."""
    return F.kl_div(F.log_softmax(z.float(), dim=1), F.log_softmax(z_ref.float(), dim=1), log_target=True, reduction="batchmean")


def deb_pair_list(rows, labels_all, prompts_all):
    """rows(전역 train 행 번호) 안에서, DEB_PAIRS의 두 라벨 답이 같은 프롬프트에 다 있으면 짝 하나.
    반환: ab [P, 2] (rows 안 위치: 라벨 i의 답, 라벨 j의 답), cls [P, 2] (i, j), kind [P] (DEB_PAIRS 번호). 쌍 순서, 그 안은 프롬프트 id 순."""
    rows = np.asarray(rows)
    where = {}
    for t, r in enumerate(rows):
        key = (str(prompts_all[r]), int(labels_all[r]))
        assert key not in where, f"(프롬프트, 라벨) {key}의 지문이 두 개 이상입니다."
        where[key] = t
    plist = sorted({str(prompts_all[r]) for r in rows})
    ab, cls, kind = [], [], []
    for q, (la, lb) in enumerate(DEB_PAIRS):
        i, j = L2I[la], L2I[lb]
        for p in plist:
            if (p, i) in where and (p, j) in where:
                ab.append((where[(p, i)], where[(p, j)]))
                cls.append((i, j))
                kind.append(q)
    return (np.array(ab, dtype=np.int64).reshape(-1, 2), np.array(cls, dtype=np.int64).reshape(-1, 2), np.array(kind, dtype=np.int64))
# ---- v12-H5 짝 손실 끝 ----
'''
sub(21, '''DEB_BASE_DIR = "ntl_deb_base"  # 토크나이저와 config만 (가중치 없음)
''', '''DEB_BASE_DIR = "ntl_deb_base"  # 토크나이저와 config만 (가중치 없음)
# v12-H5: 같은 실행의 C0 파일과 p_ref, test 로짓
DEB_TEST_FILE, DEB_PREF_FILE = f"ntl_deb_{_T}_test.npy", f"ntl_deb_{_T}_pref.npz"
DEB_C0_OOF, DEB_C0_PARTIAL, DEB_C0_TEST = f"ntl_deb_{_T}c0_oof.npz", f"ntl_deb_{_T}c0_oof_partial.npz", f"ntl_deb_{_T}c0_test.npy"
''' + PAIR_FUNCS)

# deb_train_stage: pair 인자 (None이면 H4와 같은 경로)
sub(21, '''def deb_train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, val=None,
                    val_points=10, warmup_frac=None, seed_offset=0):''', '''def deb_train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, val=None,
                    val_points=10, warmup_frac=None, seed_offset=0, pair=None):''')
sub(21, '''    v11-H4: warmup_frac(None이면 CFG["deb_warmup"]), 배치 순서 seed = CFG["seed"] + seed_offset + epoch."""''',
    '''    v11-H4: warmup_frac(None이면 CFG["deb_warmup"]), 배치 순서 seed = CFG["seed"] + seed_offset + epoch.
    v12-H5: pair = dict(ab [P, 2] (texts 안 위치), cls [P, 2] (라벨 i, j), ref [len(texts), K] (p_ref 로짓)). None이면 v11-H4와 같은 경로.
    pair가 있으면 무작위 마이크로 배치 손실 = CE + β·KL(p_ref ‖ p), 갱신마다 짝 마이크로 배치 accum개(짝 deb_pair_per_micro개, 손실
    λ_t·L_pair + β·KL, CE 없음)를 더합니다. 각 손실은 / accum. λ_t = λ·min(1, step / (deb_pair_lambda_warmup·n_steps))."""''')
sub(21, '''    val_every = max(1, n_steps // max(1, val_points))
''', '''    val_every = max(1, n_steps // max(1, val_points))
    if pair is not None:  # v12-H5
        assert ckpt_path is None and weights is None, "짝 손실은 Stage 2 전용입니다(체크포인트·행 가중치 없음)."
        P_AB, P_CLS = np.asarray(pair["ab"]), torch.tensor(np.asarray(pair["cls"]), dtype=torch.long)
        ref_t = torch.tensor(np.asarray(pair["ref"], dtype=np.float32))
        assert len(ref_t) == len(texts) and len(P_AB) > 0 and P_AB.min() >= 0 and P_AB.max() < len(texts)
        assert (labels.numpy()[P_AB[:, 0]] == P_CLS[:, 0].numpy()).all() and (labels.numpy()[P_AB[:, 1]] == P_CLS[:, 1].numpy()).all()
        p_per, p_beta, p_m = CFG["deb_pair_per_micro"], CFG["deb_pair_kl_beta"], CFG["deb_pair_margin"]
        p_warm = max(1e-9, CFG["deb_pair_lambda_warmup"] * n_steps)
        pr = dict(ce=0.0, kl=0.0, pair=0.0, acc=0.0, lam=0.0, used=0)
        print(f"[{name}] v12-H5 짝: {len(P_AB)}개 | 무작위 마이크로 배치 {math.ceil(len(texts) / bs)}개/epoch | 갱신마다 짝 마이크로 배치 {accum}개 "
              f"x 짝 {p_per}개 | λ {CFG['deb_pair_lambda']} (0 -> 목표 {p_warm:.1f}스텝) | m {p_m} | β {p_beta} | 짝 seed {CFG['deb_pair_seed']}(+epoch)",
              flush=True)
''')
sub(21, '''            if new:
                f.write("stage,step,n_steps,train_loss,val_loss,val_ba,minutes,skipped,overflow\\n")
            f.write(f"{name},{step},{n_steps},{running:.5f},{'' if val_loss is None else f'{val_loss:.5f}'},"
                    f"{'' if val_ba is None else f'{val_ba:.5f}'},{(time.time() - start) / 60:.2f},{skipped},{overflow}\\n")''',
    '''            if new:  # v12-H5: train_ce·train_pair·train_kl·pair_acc·lam 열(이동 평균, C0는 빈칸)
                f.write("stage,step,n_steps,train_loss,val_loss,val_ba,minutes,skipped,overflow,train_ce,train_pair,train_kl,pair_acc,lam\\n")
            extra = ",,,," if pair is None else f"{pr['ce']:.5f},{pr['pair']:.5f},{pr['kl']:.6f},{pr['acc']:.4f},{pr['lam']:.4f}"
            f.write(f"{name},{step},{n_steps},{running:.5f},{'' if val_loss is None else f'{val_loss:.5f}'},"
                    f"{'' if val_ba is None else f'{val_ba:.5f}'},{(time.time() - start) / 60:.2f},{skipped},{overflow},{extra}\\n")''')
sub(21, '''        print(f"[{name}] val {step}/{n_steps}: loss {vl:.4f}, BA {vb:.4f} (train loss {running:.3f}) | {(time.time() - start) / 60:.1f}분", flush=True)''',
    '''        print(f"[{name}] val {step}/{n_steps}: loss {vl:.4f}, BA {vb:.4f} (train loss {running:.3f}) | {(time.time() - start) / 60:.1f}분"
              + ("" if pair is None else f" | CE {pr['ce']:.3f}, 짝 {pr['pair']:.3f}, KL {pr['kl']:.4f}, 짝 정확도 {pr['acc']:.3f}, λ {pr['lam']:.3f}"),
              flush=True)''')
sub(21, '''        batches = make_batches(lengths, bs, True, seed=CFG["seed"] + seed_offset + epoch)
''', '''        batches = make_batches(lengths, bs, True, seed=CFG["seed"] + seed_offset + epoch)
        if pair is not None:  # v12-H5: 짝 순서 (epoch마다 새 rng)
            p_rng = np.random.default_rng(CFG["deb_pair_seed"] + epoch)
            p_order, p_pos = p_rng.permutation(len(P_AB)), 0
''')
sub(21, '''            if weights is None:
                loss = F.cross_entropy(model(ids, mask), labels[batch].to(device), label_smoothing=0.05)''',
    '''            if pair is not None:  # v12-H5 무작위 흐름: CE + β·KL(p_ref ‖ p)
                z = model(ids, mask)
                ce = F.cross_entropy(z, labels[batch].to(device), label_smoothing=0.05)
                kl = deb_kl_ref(z, ref_t[batch].to(device))
                loss = ce + p_beta * kl
                if torch.isfinite(loss):
                    pr["ce"] = 0.98 * pr["ce"] + 0.02 * ce.item() if pr["ce"] else ce.item()
                    pr["kl"] = 0.98 * pr["kl"] + 0.02 * kl.item() if pr["kl"] else kl.item()
            elif weights is None:
                loss = F.cross_entropy(model(ids, mask), labels[batch].to(device), label_smoothing=0.05)''')
sub(21, '''            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)''', '''            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            if pair is not None:  # v12-H5 짝 흐름: 갱신마다 짝 마이크로 배치 accum개 (λ_t·L_pair + β·KL, CE 없음)
                pr["lam"] = CFG["deb_pair_lambda"] * min(1.0, step / p_warm)
                for _ in range(accum):
                    if p_pos + p_per > len(p_order):  # 모자라면 같은 rng로 한 번 더 섞어 이어 붙임
                        p_order = np.concatenate([p_order, p_rng.permutation(len(P_AB))])
                    pb = p_order[p_pos:p_pos + p_per]
                    p_pos += p_per
                    pidx = P_AB[pb].reshape(-1)  # [a1, b1, a2, b2, ...]
                    pids, pmask = deb_collate(ids_list, pidx, tok.pad_token_id, device)
                    zp = model(pids, pmask)
                    lpair, s_p = deb_pair_rank_loss(zp[0::2], zp[1::2], P_CLS[pb, 0].to(device), P_CLS[pb, 1].to(device), p_m)
                    klp = deb_kl_ref(zp, ref_t[pidx].to(device))
                    lossp = pr["lam"] * lpair + p_beta * klp
                    if torch.isfinite(lossp):
                        scaler.scale(lossp / accum).backward()
                        acc = (s_p > 0).float().mean().item()
                        pr["pair"] = 0.98 * pr["pair"] + 0.02 * lpair.item() if pr["used"] else lpair.item()
                        pr["acc"] = 0.98 * pr["acc"] + 0.02 * acc if pr["used"] else acc
                        pr["kl"] = 0.98 * pr["kl"] + 0.02 * klp.item() if pr["kl"] else klp.item()
                        pr["used"] += len(pb)
                    else:
                        skipped += 1
            scaler.unscale_(optim)''')
sub(21, '''                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분 | 건너뜀 {skipped}, "
                      f"fp16 overflow {overflow}" + (f", scale {scaler.get_scale():.0f}" if scaler.is_enabled() else ""), flush=True)''',
    '''                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분 | 건너뜀 {skipped}, "
                      f"fp16 overflow {overflow}" + (f", scale {scaler.get_scale():.0f}" if scaler.is_enabled() else "")
                      + ("" if pair is None else f" | CE {pr['ce']:.3f}, 짝 {pr['pair']:.3f}, KL {pr['kl']:.4f}, 짝 정확도 {pr['acc']:.3f}, λ {pr['lam']:.3f}"),
                      flush=True)''')
sub(21, '''    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "
          f"{(time.time() - start) / 60:.1f}분", flush=True)''', '''    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "
          f"{(time.time() - start) / 60:.1f}분", flush=True)
    if pair is not None:
        print(f"[{name}] v12-H5 짝 사용 {pr['used']:,}개 (학습 짝 {len(P_AB)}개의 {pr['used'] / len(P_AB):.2f}배) | 끝 이동 평균 CE {pr['ce']:.4f}, "
              f"짝 손실 {pr['pair']:.4f}, KL {pr['kl']:.5f}, 학습 짝 정확도 {pr['acc']:.3f}", flush=True)''')

PAIR_CV = r'''


# ---- v12-H5: fold마다 C0 -> p_ref -> H5, 그다음 전체 (설계 3.4절) ----
V11_FOLD_BA = (0.6019, 0.5889, 0.6056, 0.5899, 0.6000)  # v11-H4 Stage 2 fold별 DeBERTa BA (R5 비교용)


def _savez_atomic(path, **arrays):
    np.savez(str(path) + ".tmp.npz", **arrays)
    os.replace(str(path) + ".tmp.npz", path)


def _kl_np(ref, cur):
    """KL(p_ref ‖ p) 행 평균 (numpy, 온도 1)."""
    def lsm(x):
        x = x.astype(np.float64)
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))
    lr, lc = lsm(ref), lsm(cur)
    return float((np.exp(lr) * (lr - lc)).sum(1).mean())


def deb_pair_cv(model, tok, device):
    """현재(Stage 1 = H4 Stage 1b) 가중치에서 fold마다 C0(CE) -> p_ref -> H5(짝 손실)를 학습해 두 OOF를 만들고,
    전체 학습(C0 -> p_ref -> C0 test -> H5 -> H5 test)을 합니다. 단계마다 부분 파일에 저장해 다시 실행하면 이어 합니다. (h5_oof, h5_test)를 돌려줍니다."""
    stage1 = deb_state(model, half=False)  # CPU에 fp32로 보관 (약 1.7GB). 값은 fp16 저장분 그대로
    n = len(train)
    ids_all = train.id.astype(str).values.astype("U")
    texts, prompts = train.text.values, train.prompt_id.astype(str).values
    ep, lr2, bud, vp = CFG["deb_stage2_epochs"], CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], CFG["deb_val_points"][1]
    fold_of = np.zeros(n, dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k

    def load_part(name):
        p = WORK_DIR / name
        if not p.exists():
            return np.zeros((n, K), dtype=np.float32), []
        z = np.load(p)
        assert (z["ids"] == ids_all).all() and z["oof"].shape == (n, K), p
        return z["oof"].astype(np.float32), [int(v) for v in z["done"]]

    c0_oof, c0_done = load_part(DEB_C0_PARTIAL)
    h5_oof, h5_done = load_part(DEB_OOF_PARTIAL)
    pref_path = WORK_DIR / DEB_PREF_FILE
    pref = dict(np.load(pref_path)) if pref_path.exists() else {}
    if pref:
        assert (pref["ids"] == ids_all).all()
    pref["ids"] = ids_all
    print(f"v12-H5 이어 하기 상태: C0 끝난 fold {c0_done}, H5 끝난 fold {h5_done}, p_ref 키 "
          f"{sorted(k for k in pref if k.startswith('logits'))}", flush=True)
    if "s1" not in pref:  # Stage 1 로짓 (H5 0스텝의 KL(p_ref ‖ Stage 1) 기록용, 순전파 한 번)
        pref["s1"] = deb_predict(model, tok, device, texts)
        _savez_atomic(pref_path, **pref)
    print(f"Stage 1 train 2,699개 DeBERTa BA {balanced_accuracy_score(y, pref['s1'].argmax(1)):.4f} (학습에 쓴 행이라 참고만) | {elapsed()}", flush=True)

    for k, (a, b) in enumerate(cv_folds):
        ab, cls, kind = deb_pair_list(a, y, prompts)
        leak = int(np.isin(a[ab.reshape(-1)], b).sum()) + int((fold_of[a[ab.reshape(-1)]] == k).sum())
        print(f"fold {k}: 학습 지문 {len(a)}개, 검증 {len(b)}개 | 학습 짝 {len(ab)}개 (쌍별 " + ", ".join(
            f"{DEB_PAIRS[q][0]}·{DEB_PAIRS[q][1]} {int((kind == q).sum())}" for q in range(len(DEB_PAIRS))) + f") | 짝의 fold {k} 행 {leak}개",
            flush=True)
        assert leak == 0, f"fold {k}: 짝에 검증 행이 들어 있습니다."
        # 1. C0 (v11-H4 deb_cv와 같은 호출) + 2. p_ref
        if k in c0_done and f"logits{k}" in pref:
            print(f"fold {k}: (저장된 C0 OOF·p_ref) C0 DeBERTa BA {balanced_accuracy_score(y[b], c0_oof[b].argmax(1)):.4f}")
        else:
            model.load_state_dict(stage1)
            fin = deb_train_stage(model, tok, device, texts[a].tolist(), y[a], ep, lr2, bud, f"deb-c0-fold{k}",
                                  val=(texts[b].tolist(), y[b]), val_points=vp)
            if not fin:
                raise SystemExit(f"C0 fold {k}가 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
            c0_oof[b] = deb_predict(model, tok, device, texts[b])
            pref[f"rows{k}"], pref[f"logits{k}"] = a.astype(np.int64), deb_predict(model, tok, device, texts[a])
            _savez_atomic(pref_path, **pref)
            c0_done = sorted(set(c0_done) | {k})
            _savez_atomic(WORK_DIR / DEB_C0_PARTIAL, oof=c0_oof, done=np.array(c0_done), ids=ids_all)
            ba0 = balanced_accuracy_score(y[b], c0_oof[b].argmax(1))
            print(f"fold {k}: C0 DeBERTa BA {ba0:.4f} (V11 {V11_FOLD_BA[k]:.4f}, 차이 {ba0 - V11_FOLD_BA[k]:+.4f}, R5 ±0.02 안: "
                  f"{'예' if abs(ba0 - V11_FOLD_BA[k]) <= 0.02 else '아니오'}) | p_ref {pref[f'logits{k}'].shape} 저장 | {elapsed()}", flush=True)
        assert (pref[f"rows{k}"] == a).all(), f"fold {k}: 저장된 p_ref의 행이 fold 학습 행과 다릅니다."
        # 3. H5
        if k in h5_done:
            print(f"fold {k}: (저장된 H5 OOF) H5 DeBERTa BA {balanced_accuracy_score(y[b], h5_oof[b].argmax(1)):.4f}")
            continue
        ref = pref[f"logits{k}"]
        kl0 = _kl_np(ref, pref["s1"][a])
        pref[f"kl0_{k}"] = np.array(kl0)
        print(f"fold {k}: H5 0스텝 KL(p_ref ‖ Stage 1) {kl0:.5f} (학습 지문 {len(a)}개 평균) | p_ref 학습 짝 정확도 "
              f"{float(((ref[ab[:, 0], cls[:, 0]] - ref[ab[:, 0], cls[:, 1]]) - (ref[ab[:, 1], cls[:, 0]] - ref[ab[:, 1], cls[:, 1]]) > 0).mean()):.3f}",
              flush=True)
        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, texts[a].tolist(), y[a], ep, lr2, bud, f"deb-h5-fold{k}",
                              val=(texts[b].tolist(), y[b]), val_points=vp, pair=dict(ab=ab, cls=cls, ref=ref))
        if not fin:
            raise SystemExit(f"H5 fold {k}가 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        if CFG["deb_pair_save_folds"]:
            save_deb(model, DEB_FOLD_FILES[k])
        h5_oof[b] = deb_predict(model, tok, device, texts[b])
        h5_done = sorted(set(h5_done) | {k})
        _savez_atomic(WORK_DIR / DEB_OOF_PARTIAL, oof=h5_oof, done=np.array(h5_done), ids=ids_all)
        _savez_atomic(pref_path, **pref)
        print(f"fold {k}: H5 DeBERTa BA {balanced_accuracy_score(y[b], h5_oof[b].argmax(1)):.4f} (C0 "
              f"{balanced_accuracy_score(y[b], c0_oof[b].argmax(1)):.4f}) | {elapsed()}", flush=True)
    np.savez(WORK_DIR / DEB_C0_OOF, oof=c0_oof, ids=ids_all, y=y, fold=fold_of)
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=h5_oof, ids=ids_all, y=y, fold=fold_of)
    print(f"저장: {WORK_DIR / DEB_C0_OOF}, {WORK_DIR / DEB_OOF_FILE} (oof {h5_oof.shape}) | OOF DeBERTa BA C0 "
          f"{balanced_accuracy_score(y, c0_oof.argmax(1)):.4f}, H5 {balanced_accuracy_score(y, h5_oof.argmax(1)):.4f} | {elapsed()}", flush=True)
    if CFG["deb_skip_full"]:
        print("deb_skip_full: 전체 학습 모델을 건너뜁니다(테스트 로짓 없음).")
        return h5_oof, None
    # 전체: C0 -> p_ref(train 2,699) -> C0 test -> H5 -> H5 test
    allr = np.arange(n)
    if (WORK_DIR / DEB_C0_TEST).exists() and "logits_full" in pref:
        print("전체: (저장된 C0 p_ref·test 로짓)", WORK_DIR / DEB_C0_TEST)
    else:
        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, texts.tolist(), y, ep, lr2, bud, "deb-c0-full", val_points=vp)
        if not fin:
            raise SystemExit("C0 전체 학습이 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        pref["logits_full"] = deb_predict(model, tok, device, texts)
        _savez_atomic(pref_path, **pref)
        np.save(WORK_DIR / DEB_C0_TEST, deb_predict(model, tok, device, test.text.values))
        print(f"저장: p_ref 전체 {pref['logits_full'].shape}, {WORK_DIR / DEB_C0_TEST} | {elapsed()}", flush=True)
    if (WORK_DIR / DEB_FULL_FILE).exists():
        print("저장된 H5 전체 학습 모델을 사용합니다:", WORK_DIR / DEB_FULL_FILE)
        load_deb(model, WORK_DIR / DEB_FULL_FILE)
    else:
        ab, cls, kind = deb_pair_list(allr, y, prompts)
        pref["kl0_full"] = np.array(_kl_np(pref["logits_full"], pref["s1"]))
        _savez_atomic(pref_path, **pref)
        print(f"전체: 학습 짝 {len(ab)}개 | H5 0스텝 KL(p_ref ‖ Stage 1) {float(pref['kl0_full']):.5f}", flush=True)
        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, texts.tolist(), y, ep, lr2, bud, "deb-h5-full", val_points=vp,
                              pair=dict(ab=ab, cls=cls, ref=pref["logits_full"]))
        if not fin:
            raise SystemExit("H5 전체 학습이 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        save_deb(model, DEB_FULL_FILE)
    h5_test = deb_predict(model, tok, device, test.text.values)
    np.save(WORK_DIR / DEB_TEST_FILE, h5_test)
    print(f"저장: {WORK_DIR / DEB_FULL_FILE}, {WORK_DIR / DEB_TEST_FILE} (test {h5_test.shape}) | {elapsed()}", flush=True)
    return h5_oof, h5_test
'''
put(21, get(21).rstrip("\n") + PAIR_CV)

# 22. DeBERTa 실행 셀: deb_pair_rank면 deb_pair_cv
sub(22, '''        deb_oof, deb_test = deb_cv(model, dtok, device)''',
    '''        deb_oof, deb_test = (deb_pair_cv if CFG["deb_pair_rank"] else deb_cv)(model, dtok, device)  # v12-H5''')

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
dst = ROOT / "name_that_llm_v12_H5.ipynb"
with open(dst, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("원본:", SRC.name, "md5", got)
print("저장:", dst, "md5", hashlib.md5(dst.read_bytes()).hexdigest())
