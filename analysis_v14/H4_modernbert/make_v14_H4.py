"""name_that_llm_v11_H4.ipynb -> name_that_llm_v14_H4.ipynb (실험 14-H4: 영어 웹 사전학습 현대 인코더 ModernBERT-large를 네 번째 분기로 학습).

설계: analysis_v14/H4_modernbert/design.md 3장. analysis_v14/H2_canine/make_v14_H2.py를 복사해 시작했습니다(원본은 고치지 않음).
H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a, 읽기만)에서 바뀌는 것:
- DeBERTa 셀(21·22)의 백본만 answerdotai/ModernBERT-large로 바꿉니다(분류기 클래스·학습 루프·Stage 1/2·이어 하기는 그대로).
  입력은 DeBERTa와 같은 서브워드 토크나이저 경로(AutoTokenizer, max_len 512, [CLS] … [SEP]). H2의 CANINE 전용 입력 변환은 쓰지 않습니다.
  attn_implementation="sdpa", reference_compile=False, 마지막 층 평균 풀링, 동적 패딩 8의 배수, 실효 배치 16.
- CFG(셀 8): lr Stage 1 3e-5 / Stage 2 2e-5, warmup 0.1, Stage 1 seed 42(+epoch), 사전학습에서 시작(deb_stage1_init=None),
  파일 이름 ntl_mbert_<tag>_*, 곡선 mbert_curve_<tag>.csv, deb_fold_subset(P0 fold 0만), deb_stage2_seed_offset(H4s +100),
  deb_pad_multiple 8, h4_*(탐침·시간 멈춤·대체 백본·끝 표시).
- 탐침(설계 3.3절): 16x1 끔 -> 8x2 끔 -> 8x2 gradient checkpointing 켬 -> 4x4 켬, 통과 = OOM 없음·최대 메모리 ≤ 14.0GiB.
  fp16 비정상 손실 -> fp32로 다시. 시간 멈춤(예상 Stage 1 > h4_stage1_max_h). 대체 백본 ModernBERT-base(조건 1·2에서만, 같은 VM에서 탐침 다시).
- Stage 1 곡선은 fold 0 540행 10점, T2 config assert, T5 512토큰 넘어 잘린 비율, T7 어텐션 구현/compile, 끝 표시/실패 표시 줄.
- 기본값은 본 학습(H4, tag v14h4, 풀 전체). P0(v14h4p0)와 H4s(v14h4s)는 실행 사본(colab/make_deb_run.py)이 NTL_CFG로 덮어씁니다.
- LoRA·n-gram 학습은 Colab 실행 사본에서 끕니다(use_lora=false, n-gram 셀은 sample_pool까지만).

사용: .venv/bin/python analysis_v14/H4_modernbert/make_v14_H4.py            # name_that_llm_v14_H4.ipynb를 새로 만들고 원본과의 코드 diff 출력
      .venv/bin/python analysis_v14/H4_modernbert/make_v14_H4.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
"""
import ast, difflib, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT = sys.argv[1] if len(sys.argv) > 1 else "학습 전"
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


assert get(0).startswith("> **v11-H4")
assert get(6).startswith("# Colab 전용 준비")
assert get(8).startswith("import gc, glob, json")
assert get(20).startswith("## 4-2. DeBERTa 분류기")
assert get(21).startswith("# v11-H4: 파일 이름을 deb_file_tag로")
assert get(22).startswith("deb_oof, deb_test = None, None")

# ---------------------------------------------------------------- 0. 머리말
put(0, f"""> **v14-H4 · 영어 웹 사전학습 인코더 ModernBERT-large 분기 학습용** · {RESULT}
>
> 이 노트북은 실험 14-H4의 **학습용**입니다. v11-H4 노트북의 DeBERTa 셀(4-2장)에서 **백본만 `answerdotai/ModernBERT-large`로** 바꿨습니다. 입력(서브워드 토큰 최대 512개), 분류기 구조(마지막 층 평균 풀링 → dropout → Linear), Stage 1(Open Pool) → Stage 2(train fold) 순서, 이어 하기는 DeBERTa와 같습니다. 학습률은 Stage 1 3e-5 / Stage 2 2e-5이고, 사전학습 가중치에서 시작합니다. 기본값은 본 학습(풀 전체, 파일 이름 `ntl_mbert_v14h4_*`)이며, P0(라벨당 2,500개 표본, fold 0만, `v14h4p0`)와 Stage 2 시드 반복(H4s, `v14h4s`)은 Colab 실행 사본이 설정을 덮어씁니다. 블렌드에 넣는 일은 서버 평가(`analysis_v14/H4_modernbert/h4_eval.py`)가 합니다. 설계는 `analysis_v14/H4_modernbert/design.md`, 노트북을 만든 스크립트는 `analysis_v14/H4_modernbert/make_v14_H4.py`입니다.
""")

# ---------------------------------------------------------------- 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v14-H4: ModernBERT-large 분기 학습)\n\n"
    "> v14-H4 변경점: \"4-2. DeBERTa 분류기\" 셀의 백본을 ModernBERT-large로 바꿨습니다(아래 \"v14-H4\" 절 참고). "
    "이 노트북은 ModernBERT 분기 학습용이고, 블렌드는 서버에서 계산합니다.\n>\n")

# ---------------------------------------------------------------- 6. Colab 준비 셀
sub(6, "# Colab 전용 준비: DeBERTa 받기,", "# Colab 전용 준비: ModernBERT 받기,")
sub(6, '''    snapshot_download("microsoft/deberta-v3-large", local_dir="/content/models/deberta-v3-large",
                      allow_patterns=["config.json", "spm.model", "tokenizer_config.json", "pytorch_model.bin"])
''', '''    # v14-H4: DeBERTa 대신 ModernBERT-large(safetensors 약 1.6GB)를 받습니다. 대체 백본 ModernBERT-base는 탐침이 바꿀 때만 받습니다.
    snapshot_download("answerdotai/ModernBERT-large", local_dir="/content/models/ModernBERT-large",
                      allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "model.safetensors"])
''')
sub(6, '        NTL_DEB_MODEL="/content/models/deberta-v3-large",\n',
    '        NTL_DEB_MODEL="/content/models/ModernBERT-large",  # v14-H4\n'
    '        NTL_DEB_MODEL_ALT="/content/models/ModernBERT-base",  # v14-H4: 대체 백본 자리 (탐침이 바꿀 때만 받음)\n')
sub(6, '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    # v14-H4: 이어 할 파일(ntl_mbert_*, mbert_curve_*, probe.json)이 있으면 알려 줍니다. 시작 가중치는 없습니다(사전학습에서 시작).
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_mbert_*") + _glob.glob("/content/out/mbert_curve_*")
                   + _glob.glob("/content/out/probe.json"))
    print("v14-H4: /content/out에 있는 ModernBERT 파일(있으면 그 자리에서 이어 함):", _have or "없음")
''')

# ---------------------------------------------------------------- 8. CFG
for old, new in [
    ("    deb_max_len=512,             # [CLS], [SEP] 포함 토큰 수. train 지문의 99%가 약 420토큰 이하\n",
     "    deb_max_len=512,             # [CLS], [SEP] 포함 토큰 수. v14-H4: ModernBERT 토크나이저로 train 최대 394, 풀 표본 최대 402 (S2 계산)\n"),
    ("    deb_batch_size=8,\n", "    deb_batch_size=16,           # v14-H4: 탐침(설계 3.3절)이 16x1 / 8x2 / 8x2+gc / 4x4+gc 중에서 정함\n"),
    ("    deb_grad_accum=2,            # 실효 배치 16\n", "    deb_grad_accum=1,            # 실효 배치 16\n"),
    ("    deb_stage1_epochs=1, deb_stage1_lr=1e-5, deb_stage1_budget_h=14.0,  # v11-H4: Stage 1b는 v10(2e-5)의 절반. 예산은 실행 한 번 기준\n",
     "    deb_stage1_epochs=1, deb_stage1_lr=3e-5, deb_stage1_budget_h=7.5,  # v14-H4: DeBERTa-large(2e-5)보다 한 칸 높임. 예산은 실행 한 번 기준(P0 2.3)\n"),
    ('    deb_file_tag="v11h4",        # v11-H4: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10은 ntl_deb_v10_*). 대조군 C0는 "v11c0"\n',
     '    deb_file_tag="v14h4",        # v14-H4: 파일 이름 ntl_mbert_<tag>_*, 곡선 mbert_curve_<tag>.csv. P0 "v14h4p0", Stage 2 시드 반복 "v14h4s"\n'),
    ('    deb_stage1_init="ntl_deb_v10_stage1.pt",  # v11-H4: Stage 1(b) 시작 가중치. 입력 폴더 또는 WORK_DIR에서 찾음. None이면 v10처럼 사전학습 모델에서 시작\n',
     '    deb_stage1_init=None,        # v14-H4: 사전학습 ModernBERT에서 시작. H4s는 "ntl_mbert_v14h4_stage1.pt"(H4 Stage 1 결과)를 그대로 씀\n'),
    ("    deb_stage1b=True,            # v11-H4: True = 시작 가중치에서 Stage 1을 1 epoch 더(Stage 1b). False = 시작 가중치를 그대로 Stage 1 결과로 씀(C0)\n",
     "    deb_stage1b=True,            # v11-H4: True = 시작 가중치에서 Stage 1을 1 epoch 더(Stage 1b). False = 시작 가중치를 그대로 Stage 1 결과로 씀(v14-H4 H4s)\n"),
    ("    deb_stage1_warmup=0.05,      # v11-H4: Stage 1 전용 warmup 비율 (Stage 2는 deb_warmup 그대로)\n",
     "    deb_stage1_warmup=0.1,       # v14-H4: Stage 1 warmup 10% (Stage 2는 deb_warmup 그대로)\n"),
    ("    deb_stage1_seed_offset=1,    # v11-H4: Stage 1 배치 순서 seed = seed + 이 값 + epoch (v10 Stage 1은 0 = seed 42)\n",
     "    deb_stage1_seed_offset=0,    # v14-H4: Stage 1 배치 순서 seed = seed + 이 값 + epoch = 42 + epoch\n"),
    ("    deb_stage1_epochs_total=2,   # v11-H4: 기록용. 저장 가중치 cfg에 남아 v10 가중치(1 epoch)와 구별됨\n",
     "    deb_stage1_epochs_total=1,   # 기록용 (v14-H4: 사전학습에서 1 epoch)\n"),
    ("    deb_val_points=[30, 10],     # v10: 학습 중 검증 손실을 재는 횟수 [Stage 1, Stage 2 fold]. Stage 1은 train 전체, fold는 그 fold의 검증 지문\n",
     "    deb_val_points=[10, 10],     # v14-H4: [Stage 1, Stage 2 fold]. Stage 1은 fold 0 540행(h4_stage1_val), fold는 그 fold의 검증 지문\n"),
    ("    deb_stage2_epochs=2, deb_stage2_lr=1e-5, deb_stage2_budget_h=0.5,\n",
     "    deb_stage2_epochs=2, deb_stage2_lr=2e-5, deb_stage2_budget_h=0.5,  # v14-H4: Stage 2 lr 2e-5\n"),
    ("    deb_grad_ckpt=False,         # 메모리가 모자라면 True (대신 느려짐)\n",
     "    deb_grad_ckpt=False,         # 메모리가 모자라면 True (대신 느려짐). v14-H4: 탐침이 정함 (probe.json grad_ckpt)\n"),
    ('    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True\n',
     '    deb_save_folds=True,         # v14-H4: 본 학습은 fold 가중치 저장 (fold당 약 0.8GB, 커널 OOF 재계산용). P0·H4s는 False\n'
     '    # v14-H4 (설계 1장·3.2·3.3절)\n'
     '    deb_backbone="answerdotai/ModernBERT-large",  # 지금 쓰는 백본 이름. 대체 백본으로 바꾸면 h4_alt_backbone 값이 됨 (저장 cfg·probe.json에 남음)\n'
     '    deb_pad_multiple=8,          # 동적 패딩 폭을 이 수의 배수로 올림\n'
     '    deb_fold_subset=None,        # None이면 fold 5개 + 전체 학습. [0]이면 fold 0만(P0, 전체 학습 없음)\n'
     '    deb_stage2_seed_offset=0,    # Stage 2 배치 순서 seed = seed + 이 값 + epoch. H4s는 100\n'
     '    h4_run="MAIN",               # 끝 표시 줄 "== H4 <값> DONE ==" (P0 / MAIN / H4S)\n'
     '    h4_alt_backbone="answerdotai/ModernBERT-base",  # 대체 백본 (설계 1장 "대체 백본", 조건 1·2에서만). 폴더는 NTL_DEB_MODEL_ALT\n'
     '    h4_expect_config={"answerdotai/ModernBERT-large": dict(model_type="modernbert", hidden_size=1024, num_hidden_layers=28),\n'
     '                      "answerdotai/ModernBERT-base": dict(model_type="modernbert", hidden_size=768, num_hidden_layers=22)},  # T2\n'
     '    h4_attn="sdpa",              # T7: attn_implementation (T4에 flash-attn 없음). reference_compile=False (torch.compile 끔)\n'
     '    h4_probe=True,               # Stage 1 전 메모리 탐침과 fp16 점검 (probe.json). 같은 폴더에 probe.json이 있으면 그 결과를 씀\n'
     '    h4_probe_max_gib=14.0,       # 탐침 통과 = OOM 없음, 최대 메모리 ≤ 이 값\n'
     '    h4_probe_steps=30, h4_probe_skip=5,  # 실제 배치 30스텝으로 s/스텝 (앞 5스텝 제외)\n'
     '    h4_probe_fake=None,          # CPU 점검 전용: {백본 이름: {"peak": {"16x1": GiB}, "oom": ["16x1"], "nonfinite": ["auto"], "s_per_step": {"fp32": 초}}}\n'
     '    h4_stage1_max_h=None,        # 예상 Stage 1 시간(s/스텝 x 스텝)이 이보다 크면 시작하지 않음 (P0 2.0). fp32로 바꾼 뒤면 대체 백본\n'
     '    h4_stage1_val="fold0",       # Stage 1 곡선을 fold 0 540행으로 잼 ("train"이면 v10처럼 train 전체)\n'
     '    h4_require_stage1_done=True,  # Stage 1이 예산·NTL_STOP_AT에 걸려 끝나지 않으면 실패로 멈춤 (체크포인트가 없어도)\n'),
]:
    sub(8, old, new)

# ---------------------------------------------------------------- 20. 설명
sub(20, "### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)\n", """### v14-H4: 백본을 ModernBERT-large로

이 셀들은 DeBERTa 대신 **ModernBERT-large**(`answerdotai/ModernBERT-large`, 395M, 28층, 은닉 1,024, 영어 웹·코드 2T 토큰 사전학습)를 학습합니다. 토크나이저는 OLMo 기반 BPE(어휘 50,368)이고, 국소(128토큰) 주의 층과 전역 주의 층(3층마다 1번)을 씁니다. T4에는 flash-attn이 없어 `attn_implementation="sdpa"`로 돌리고, torch.compile은 끕니다(`reference_compile=False`).

| 항목 | v14-H4 | DeBERTa(v10/H4) |
|---|---|---|
| 입력 | 지문 그대로, 최대 512토큰([CLS]·[SEP] 포함) | 같음 |
| 풀링 | 마지막 층 평균, 패딩 제외 → Dropout → Linear(1,024 → 18) | 같음 |
| lr | Stage 1 3e-5 / Stage 2 2e-5, 헤드 × 20, warmup 10% | 2e-5 / 1e-5 |
| 배치 | 실효 16 (탐침으로 16 × 1 / 8 × 2 / 8 × 2 + gradient checkpointing / 4 × 4 + gradient checkpointing) | 8 × 2 |
| 패딩 | 배치 안 최대 길이를 8의 배수로 올림 | 배치 안 최대 길이 |

- **탐침**: Stage 1 전에 512토큰으로 채운 마이크로 배치로 3번 학습해 봅니다. 위 순서로 처음 통과하는 설정(OOM 없음, 최대 메모리 14.0GiB 이하)을 씁니다. 그다음 실제 배치 30스텝(앞 5스텝 제외)으로 s/스텝을 잽니다. 손실이 한 번이라도 NaN/inf면 fp32로 바꿔 다시 잽니다. 결과는 `probe.json`입니다.
- **시간 멈춤**: `h4_stage1_max_h`가 있으면 예상 Stage 1 시간이 그보다 길 때 시작하지 않습니다(P0 2.0시간).
- **대체 백본**: 네 설정이 모두 실패하거나(조건 1), fp32로 바꾼 뒤 예상 시간이 기준을 넘으면(조건 2) 같은 자리에서 `answerdotai/ModernBERT-base`로 바꿔 탐침을 다시 합니다. 바꾼 이유는 로그와 `probe.json`에 남습니다. base도 막히면 멈춥니다.
- Stage 1 곡선은 fold 0의 540행으로 10번 잽니다(기록만). 마지막 가중치를 씁니다.
- 끝나면 `== H4 P0 DONE ==` / `== H4 MAIN DONE ==` / `== H4 H4S DONE ==`, 실패하면 `== H4 FAIL ==`을 출력합니다.

### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)
""")

# ---------------------------------------------------------------- 21. 정의 셀
sub(21, '''# v11-H4: 파일 이름을 deb_file_tag로 정합니다(v10 ntl_deb_v10_*, v7 ntl_deb_*와 섞이지 않게). 대조군 C0는 "v11c0"
_T = CFG["deb_file_tag"]
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = f"ntl_deb_{_T}_stage1.pt", f"ntl_deb_{_T}_full.pt", f"ntl_deb_{_T}_oof.npz"
DEB_STAGE1_CKPT, DEB_OOF_PARTIAL, DEB_CURVE_FILE = f"ntl_deb_{_T}_stage1_ckpt.pt", f"ntl_deb_{_T}_oof_partial.npz", f"deb_curve_{_T}.csv"
DEB_FOLD_FILES = [f"ntl_deb_{_T}_fold{k}.pt" for k in range(CFG["n_folds"])]
DEB_BASE_DIR = "ntl_deb_base"  # 토크나이저와 config만 (가중치 없음)
''', '''# v14-H4: 이 셀의 "DeBERTa" 분기 자리에서 ModernBERT-large를 학습합니다(함수 이름은 v10 그대로 둠).
# 파일 이름은 ntl_mbert_<deb_file_tag>_* (v11-H4 ntl_deb_*와 섞이지 않게). P0 "v14h4p0", 본 학습 "v14h4", Stage 2 시드 반복 "v14h4s"
_T = CFG["deb_file_tag"]
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = f"ntl_mbert_{_T}_stage1.pt", f"ntl_mbert_{_T}_full.pt", f"ntl_mbert_{_T}_oof.npz"
DEB_STAGE1_CKPT, DEB_OOF_PARTIAL, DEB_CURVE_FILE = f"ntl_mbert_{_T}_stage1_ckpt.pt", f"ntl_mbert_{_T}_oof_partial.npz", f"mbert_curve_{_T}.csv"
DEB_FOLD_FILES = [f"ntl_mbert_{_T}_fold{k}.pt" for k in range(CFG["n_folds"])]
DEB_FOLD_OOF_FILES = [f"ntl_mbert_{_T}_oof_fold{k}.npz" for k in range(CFG["n_folds"])]  # v14-H4: fold 부분 실행(P0)의 fold별 OOF
DEB_BASE_DIR = "ntl_mbert_base"  # 토크나이저와 config만 (가중치 없음)
DEB_PROBE_FILE, DEB_TIMES_FILE = "probe.json", f"ntl_mbert_{_T}_times.json"
DEB_STATS = {}  # v14-H4: 단계별 스텝·건너뜀·시간 (T4 점검, times.json)
H4_HF_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "model.safetensors"]


def h4_fail(msg):
    """v14-H4: 실패 표시 줄을 찍고 멈춥니다(papermill이 실행을 멈추고, 체인은 끝 표시 줄이 없으므로 실패로 봅니다)."""
    print(f"== H4 FAIL == {msg}", flush=True)
    raise SystemExit(msg)


try:  # v14-H4: 셀에서 예외가 나면 실패 표시 줄을 먼저 찍습니다(Jupyter 커널에서만).
    get_ipython().set_custom_exc((Exception,), lambda shell, etype, value, tb, tb_offset=None: (
        print(f"== H4 FAIL == {etype.__name__}: {value}", flush=True), shell.showtraceback((etype, value, tb), tb_offset=tb_offset)))
except NameError:
    pass
''')
sub(21, '''            if json.load(open(cfg_path)).get("model_type") == "deberta-v2":  # DeBERTa-v3도 이 이름을 씁니다.
                found.append(str(Path(cfg_path).parent))''', '''            if json.load(open(cfg_path)).get("model_type") == "modernbert":  # v14-H4
                found.append(str(Path(cfg_path).parent))''')
sub(21, '''    if has_weights(base_dir):
        backbone = AutoModel.from_pretrained(base_dir)
    else:
        backbone = AutoModel.from_config(AutoConfig.from_pretrained(base_dir))  # 학습한 가중치로 곧 덮어씁니다.
    backbone = backbone.float()
    if CFG["deb_grad_ckpt"]:
        backbone.gradient_checkpointing_enable()
''', '''    # v14-H4: sdpa 어텐션, torch.compile 끔(reference_compile=False; 이 설정이 없는 transformers 버전에서는 compile 경로 자체가 없음)
    _cfg = AutoConfig.from_pretrained(base_dir)
    _cfg.reference_compile = False
    if has_weights(base_dir):
        backbone = AutoModel.from_pretrained(base_dir, config=_cfg, attn_implementation=CFG["h4_attn"])
    else:
        backbone = AutoModel.from_config(_cfg, attn_implementation=CFG["h4_attn"])  # 학습한 가중치로 곧 덮어씁니다.
    backbone = backbone.float()
    _c = backbone.config  # v14-H4 T2·T7: config assert (설계 5.4절)
    _want = CFG["h4_expect_config"][CFG["deb_backbone"]]
    _got = {k: getattr(_c, k, None) for k in _want}
    print(f"T2 백본 config ({CFG['deb_backbone']}): " + " / ".join(f"{k} {v}" for k, v in _got.items()) + f" | 기대 {_want}", flush=True)
    if _got != dict(_want):
        h4_fail(f"T2 config가 기대와 다릅니다: {_got} (기대 {_want})")
    _attn, _rc = getattr(_c, "_attn_implementation", None), getattr(_c, "reference_compile", None)
    _compiled = any(hasattr(m, "_orig_mod") for m in backbone.modules())
    print(f"T7 어텐션 구현 {_attn} / compile {'켬' if (_rc or _compiled) else '끔'} (reference_compile={_rc}, 컴파일된 모듈 {_compiled}) | "
          f"transformers {transformers.__version__}", flush=True)
    if _attn != CFG["h4_attn"] or _rc or _compiled:
        h4_fail(f"T7 어텐션 구현/compile이 기대와 다릅니다: {_attn} / reference_compile {_rc} / 컴파일 {_compiled}")
    if CFG["deb_grad_ckpt"]:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
''')
sub(21, '''    print(f"DeBERTa: {base_dir} | 파라미터 {n:,}개 (전부 학습) | 연산 정밀도 {amp or torch.float32} | 풀링 {CFG['deb_pooling']}")''',
    '''    print(f"ModernBERT: {base_dir} | 파라미터 {n:,}개 (전부 학습) | 연산 정밀도 {amp or torch.float32} | 풀링 {CFG['deb_pooling']} | "
          f"gradient checkpointing {'켬' if CFG['deb_grad_ckpt'] else '끔'}")''')
sub(21, '''    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
''', '''    seqs = [ids_list[i] for i in idx]
    width = -(-max(map(len, seqs)) // CFG["deb_pad_multiple"]) * CFG["deb_pad_multiple"]  # v14-H4: 8의 배수로 올림
''')
sub(21, '''    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "''',
    '''    DEB_STATS[name] = dict(step=step, n_steps=n_steps, rows=len(texts), skipped=skipped, overflow=overflow, done=True,
                           minutes=round((time.time() - start) / 60, 2), batch=[bs, accum])  # v14-H4 (T4)
    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "''')
sub(21, '''                why = "시간 예산" if time.time() - start > budget_h * 3600 else "NTL_STOP_AT"
''', '''                why = "시간 예산" if time.time() - start > budget_h * 3600 else "NTL_STOP_AT"
                DEB_STATS[name] = dict(step=step, n_steps=n_steps, rows=len(texts), skipped=skipped, overflow=overflow, done=False,
                                       minutes=round((time.time() - start) / 60, 2), batch=[bs, accum], why=why)  # v14-H4 (T4)
''')
# deb_cv: fold 부분 실행, Stage 2 seed 오프셋, OOF 파일에 test·test_ids
sub(21, '''    for k, (a, b) in enumerate(cv_folds):
        if k in done:
            print(f"fold {k}: (저장된 OOF) DeBERTa BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}")
            continue
        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}",
                              val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1])
        if not fin:  # v11-H4: 덜 학습된 fold로 OOF를 만들지 않음. 끝난 fold는 부분 파일에 있으므로 다시 실행하면 이어 함
            raise SystemExit(f"DeBERTa Stage 2 fold {k}가 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")''',
    '''    subset = CFG["deb_fold_subset"]  # v14-H4: None이면 fold 5개 + 전체, [0]이면 fold 0만(P0)
    for k, (a, b) in enumerate(cv_folds):
        if subset is not None and k not in subset:
            continue
        if k in done:
            print(f"fold {k}: (저장된 OOF) ModernBERT BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}")
            continue
        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}",
                              val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1],
                              seed_offset=CFG["deb_stage2_seed_offset"])
        if not fin:  # v11-H4: 덜 학습된 fold로 OOF를 만들지 않음. 끝난 fold는 부분 파일에 있으므로 다시 실행하면 이어 함
            h4_fail(f"ModernBERT Stage 2 fold {k}가 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")''')
sub(21, '''        print(f"fold {k}: DeBERTa BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | {elapsed()}", flush=True)
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of)''',
    '''        if subset is not None:  # v14-H4 P0: fold별 OOF 조각 (키 oof [n_fold x 18], idx = 2,699행 기준 위치, ids, y)
            np.savez(WORK_DIR / DEB_FOLD_OOF_FILES[k], oof=oof[b], idx=b, ids=train.id.astype(str).values[b].astype("U"), y=y[b])
            print("저장:", WORK_DIR / DEB_FOLD_OOF_FILES[k], flush=True)
        print(f"fold {k}: ModernBERT BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | {elapsed()}", flush=True)
    if subset is not None:  # v14-H4: fold 부분 실행은 전체 OOF·전체 학습 모델을 만들지 않음
        print(f"deb_fold_subset={subset}: fold OOF 조각만 저장하고 전체 학습 모델을 건너뜁니다.")
        return oof, None
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of)''')
sub(21, '''        fin = deb_train_stage(model, tok, device, train.text.tolist(), y, CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], "deb-stage2-full", val_points=CFG["deb_val_points"][1])
        if not fin:  # v11-H4: 덜 학습된 전체 모델을 저장하지 않음
            raise SystemExit("DeBERTa 전체 학습이 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        save_deb(model, DEB_FULL_FILE)
    return oof, deb_predict(model, tok, device, test.text.values)''',
    '''        fin = deb_train_stage(model, tok, device, train.text.tolist(), y, CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], "deb-stage2-full", val_points=CFG["deb_val_points"][1],
                              seed_offset=CFG["deb_stage2_seed_offset"])
        if not fin:  # v11-H4: 덜 학습된 전체 모델을 저장하지 않음
            h4_fail("ModernBERT 전체 학습이 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        save_deb(model, DEB_FULL_FILE)
    test_logits = deb_predict(model, tok, device, test.text.values)
    # v14-H4: OOF 파일에 테스트 로짓도 넣습니다(키 oof, test, y, fold, ids, test_ids).
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, test=test_logits, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of,
             test_ids=test.id.astype(str).values.astype("U"))
    return oof, test_logits''')

# 탐침·대체 백본·T5 함수 (셀 21 끝에 덧붙임)
put(21, get(21).rstrip("\n") + '''


# ---- v14-H4: 메모리 탐침, fp16 점검, 시간 멈춤, 대체 백본 (설계 1장 "대체 백본", 3.3절) ----
H4_PROBE_ORDER = ((16, 1, False), (8, 2, False), (8, 2, True), (4, 4, True))  # (마이크로 배치, 누적, gradient checkpointing)


def h4_probe_key(bs, accum, gc_on):
    return f"{bs}x{accum}" + ("+gc" if gc_on else "")


def h4_probe_pass(r, max_gib):
    """통과 = OOM 없음, 최대 메모리 ≤ max_gib (GPU가 없어 메모리를 못 재면(None) 메모리 기준 없음)."""
    return r is not None and not r["oom"] and (r["peak_gib"] is None or r["peak_gib"] <= max_gib)


def h4_probe_choose(results, max_gib):
    """탐침 규칙: H4_PROBE_ORDER 순서로 처음 통과하는 설정 (bs, accum, gc). 잰 것 중 통과가 없으면 None."""
    for bs, accum, gc_on in H4_PROBE_ORDER:
        if h4_probe_pass(results.get(h4_probe_key(bs, accum, gc_on)), max_gib):
            return bs, accum, gc_on
    return None


def h4_set_gc(model, on):
    if on:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.backbone.gradient_checkpointing_disable()
    CFG["deb_grad_ckpt"] = bool(on)


def h4_alt_dir():
    """대체 백본(ModernBERT-base) 폴더. NTL_DEB_MODEL_ALT에 가중치가 없으면(Colab) 그 자리에 받습니다."""
    d = os.environ.get("NTL_DEB_MODEL_ALT")
    if not d:
        h4_fail("대체 백본 폴더(NTL_DEB_MODEL_ALT)가 지정되지 않았습니다.")
    if not has_weights(d):
        from huggingface_hub import snapshot_download
        print(f"대체 백본 {CFG['h4_alt_backbone']}을 {d}에 받습니다.", flush=True)
        snapshot_download(CFG["h4_alt_backbone"], local_dir=d, allow_patterns=H4_HF_FILES)
    return d


def _h4_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _h4_probe_steps(model, tok, device, ids_list, batches, labels, weights, accum, n_steps, fake_bad):
    """옵티마이저까지 포함해 n_steps번 갱신합니다. (스텝별 초, 비정상 손실 수)를 돌려줍니다. 가중치는 부르는 쪽이 되돌립니다."""
    optim = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp_dtype == torch.float16)
    times, bad, mb = [], 0, 0
    model.train()
    for s in range(n_steps):
        _h4_sync(device)
        t = time.time()
        for _ in range(accum):
            batch = batches[mb % len(batches)]
            mb += 1
            ids, mask = deb_collate(ids_list, batch, tok.pad_token_id, device)
            per_row = F.cross_entropy(model(ids, mask), labels[batch].to(device), label_smoothing=0.05, reduction="none")
            loss = (per_row * weights[batch].to(device)).mean()
            if not torch.isfinite(loss) or fake_bad:
                bad += 1
                continue
            scaler.scale(loss / accum).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        _h4_sync(device)
        times.append(time.time() - t)
    del optim, scaler
    gc.collect()
    return times, bad


def _h4_probe_backbone(model, tok, device, ids_list, labels_t, w_t, n_rows, epochs, out):
    """백본 하나로 탐침합니다. 돌려줌: ("ok", 마지막 시도) 또는 ("fallback", 이유). 멈춰야 하면 h4_fail.
    out["tries"]에 시도를 덧붙입니다. 모델 가중치는 탐침 전 상태로 되돌립니다(옵티마이저는 버림)."""
    name = CFG["deb_backbone"]
    fake = (CFG.get("h4_probe_fake") or {}).get(name, {})
    state0 = deb_state(model, half=False)
    lengths = np.array([len(s) for s in ids_list])
    longest = int(np.argmax(lengths))
    # 설계 3.3절: 512토큰(특수 토큰 포함)으로 채운 입력. 가장 긴 지문의 토큰을 되풀이해 deb_max_len을 채웁니다.
    syn = [np.concatenate((ids_list[longest][:1], np.resize(ids_list[longest][1:-1], CFG["deb_max_len"] - 2),
                           ids_list[longest][-1:])).astype(np.int32)]
    syn_lab, syn_w = labels_t[[longest]], w_t[[longest]]
    out.setdefault("longest_tokens", len(syn[0]))
    out.setdefault("longest_pool_tokens", int(lengths[longest]))
    converted = False
    for attempt in range(2):  # 0: deb_amp 그대로(auto -> T4 fp16), 1: fp32로 다시
        amp_name = CFG["deb_amp"]  # "auto"(T4에서 fp16 autocast) 또는 "fp32". CPU에서는 둘 다 fp32로 돌고 이름만 다름
        mem, chosen = {}, None
        for bs, accum, gc_on in H4_PROBE_ORDER:
            key = h4_probe_key(bs, accum, gc_on)
            h4_set_gc(model, gc_on)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            r = dict(batch=key, micro_batch=bs, grad_accum=accum, grad_ckpt=gc_on, amp=amp_name, oom=False, peak_gib=None)
            try:
                # 512토큰으로 채운 마이크로 배치 bs개로 3번 갱신(옵티마이저 포함)
                _h4_probe_steps(model, tok, device, syn, [np.zeros(bs, dtype=int)] * (3 * accum), syn_lab, syn_w, accum, 3, False)
                if device.type == "cuda":
                    r["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            except torch.OutOfMemoryError:
                r["oom"] = True
            model.zero_grad(set_to_none=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if key in fake.get("peak", {}):
                r["peak_gib"], r["fake"] = float(fake["peak"][key]), True
            if key in fake.get("oom", []):
                r["oom"], r["fake"] = True, True
            mem[key] = r
            print(f"[probe] {name} {amp_name} {key} {out['longest_tokens']}토큰 입력 3번 학습: OOM {r['oom']}, 최대 메모리 {r['peak_gib']}GiB "
                  f"-> {'통과' if h4_probe_pass(r, CFG['h4_probe_max_gib']) else '실패'}" + (" (가짜 값)" if r.get("fake") else ""), flush=True)
            if h4_probe_pass(r, CFG["h4_probe_max_gib"]):
                chosen = (bs, accum, gc_on)
                break
        model.load_state_dict(state0)
        if chosen is None:
            out["tries"].append(dict(backbone=name, amp=amp_name, memory=list(mem.values()), chosen=None))
            return "fallback", (f"조건 1: {amp_name}에서 탐침 네 설정({', '.join(mem)})이 모두 OOM이거나 최대 메모리 > "
                                f"{CFG['h4_probe_max_gib']}GiB")
        bs, accum, gc_on = chosen
        h4_set_gc(model, gc_on)
        batches = make_batches(lengths, bs, True, seed=CFG["seed"] + CFG["deb_stage1_seed_offset"])  # Stage 1 첫 epoch와 같은 순서
        n = CFG["h4_probe_steps"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times, bad = _h4_probe_steps(model, tok, device, ids_list, batches, labels_t, w_t, accum, n, amp_name in fake.get("nonfinite", []))
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else None
        sps = float(np.mean(times[CFG["h4_probe_skip"]:]))
        sps_fake = fake.get("s_per_step", {}).get(amp_name)
        if sps_fake is not None:
            print(f"[probe] (가짜 값) s/스텝 {sps:.3f} -> {sps_fake}", flush=True)
            sps = float(sps_fake)
        n_steps = epochs * math.ceil(math.ceil(n_rows / bs) / accum)
        tr = dict(backbone=name, amp=amp_name, memory=list(mem.values()), chosen=h4_probe_key(*chosen), batch_size=bs, grad_accum=accum,
                  grad_ckpt=gc_on, speed_steps=n, speed_skip=CFG["h4_probe_skip"], s_per_step=round(sps, 4), nonfinite=bad,
                  peak_gib_speed=peak, stage1_steps=n_steps, est_stage1_h=round(sps * n_steps / 3600, 3), fake_speed=sps_fake is not None)
        out["tries"].append(tr)
        print(f"[probe] {name} {amp_name} 고른 설정 {tr['chosen']} | 실제 배치 {n}스텝(앞 {CFG['h4_probe_skip']}스텝 제외) {sps:.3f}초/스텝 | "
              f"비정상 손실 {bad}개 | 최대 메모리 {peak}GiB | Stage 1 {n_steps}스텝 예상 {sps * n_steps / 3600:.2f}시간", flush=True)
        model.load_state_dict(state0)
        model.zero_grad(set_to_none=True)
        if bad == 0:
            break
        if attempt == 0 and CFG["deb_amp"] != "fp32":
            print("[probe] fp16 점검: 비정상 손실이 있어 fp32로 바꿔 탐침을 다시 합니다.", flush=True)
            model.amp_dtype = None
            CFG["deb_amp"] = "fp32"
            converted = True
            continue
        h4_fail(f"탐침: {name} {amp_name}에서도 비정상 손실 {bad}개 (설계 3.3절: 멈추고 S2에 알림)")
    final = out["tries"][-1]
    del state0
    gc.collect()
    mx = CFG["h4_stage1_max_h"]
    if mx is not None and final["est_stage1_h"] > mx:
        why = (f"예상 Stage 1 시간 {final['est_stage1_h']:.2f}시간 > {mx}시간 ({final['s_per_step']}초/스텝 x {final['stage1_steps']}스텝, "
               f"{final['amp']})")
        if converted:
            return "fallback", "조건 2: fp16 비정상 손실로 fp32로 바꿨는데 " + why
        h4_fail(f"시간 멈춤: {name} {why}")
    return "ok", final


def h4_probe(model, tok, device, ids_list, labels, weights, n_rows, epochs):
    """설계 3.3절과 1장 "대체 백본". 결과: CFG의 deb_batch_size·deb_grad_accum·deb_grad_ckpt·deb_amp·deb_backbone을 정하고
    WORK_DIR/probe.json에 씁니다. 대체 백본으로 바꾸면 새 모델을 만들어 돌려줍니다. 돌려줌: (probe, model)."""
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)
    w_t = torch.ones(len(labels)) if weights is None else torch.tensor(np.asarray(weights, dtype=np.float32))
    amp0 = CFG["deb_amp"]
    out = dict(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None, n_rows=n_rows,
               max_gib=CFG["h4_probe_max_gib"], first_backbone=CFG["deb_backbone"], fallback=None, tries=[])
    status, info = _h4_probe_backbone(model, tok, device, ids_list, labels_t, w_t, n_rows, epochs, out)
    if status == "fallback":
        if CFG["deb_backbone"] == CFG["h4_alt_backbone"]:
            h4_fail(f"대체 백본 {CFG['deb_backbone']}도 막혔습니다: {info}")
        print(f"[probe] 대체 백본으로 바꿉니다: {CFG['deb_backbone']} -> {CFG['h4_alt_backbone']} | 이유: {info}", flush=True)
        out["fallback"] = dict(reason=info, from_backbone=CFG["deb_backbone"], to_backbone=CFG["h4_alt_backbone"])
        model.to("cpu")  # 부르는 쪽 변수가 아직 large 모델을 가리키므로 GPU 메모리를 먼저 비웁니다(돌려준 뒤 바꿔 끼우면 풀림)
        model.zero_grad(set_to_none=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        alt = h4_alt_dir()
        CFG["deb_backbone"], CFG["deb_amp"] = CFG["h4_alt_backbone"], amp0  # 다른 설정은 그대로 (정밀도도 처음 값에서 다시)
        model, tok2 = build_deberta(alt, device)
        _probe_txt = ["Hello world. This is a test.", train.text.values[0]]
        if tok2(_probe_txt)["input_ids"] != tok(_probe_txt)["input_ids"] or tok2.pad_token_id != tok.pad_token_id:
            h4_fail("대체 백본의 토크나이저가 ModernBERT-large와 다릅니다.")
        status, info = _h4_probe_backbone(model, tok, device, ids_list, labels_t, w_t, n_rows, epochs, out)
        if status == "fallback":
            h4_fail(f"대체 백본 {CFG['deb_backbone']}도 막혔습니다: {info}")
    final = info
    out.update(deb_backbone=CFG["deb_backbone"], chosen=final["chosen"], batch_size=final["batch_size"], grad_accum=final["grad_accum"],
               grad_ckpt=final["grad_ckpt"], deb_amp=CFG["deb_amp"], s_per_step=final["s_per_step"], stage1_steps=final["stage1_steps"],
               est_stage1_h=final["est_stage1_h"])
    CFG["deb_batch_size"], CFG["deb_grad_accum"] = final["batch_size"], final["grad_accum"]
    h4_set_gc(model, final["grad_ckpt"])
    with open(WORK_DIR / DEB_PROBE_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[probe] 결과 -> {WORK_DIR / DEB_PROBE_FILE}: 백본 {CFG['deb_backbone']}, {final['chosen']}, deb_amp {CFG['deb_amp']}, "
          f"{final['s_per_step']}초/스텝, 예상 Stage 1 {final['est_stage1_h']}시간" + (f" | 대체 백본: {out['fallback']['reason']}" if out["fallback"] else ""),
          flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, model


def h4_trunc_report(name, texts, tok, chunk=20000):
    """T5: deb_max_len(특수 토큰 2개 포함)을 넘어 잘리는 지문 비율. 자르지 않고 토큰 수를 셉니다."""
    texts, n = list(texts), []
    for i in range(0, len(texts), chunk):
        n += [len(s) for s in tok(texts[i:i + chunk], add_special_tokens=True)["input_ids"]]
    n = np.array(n)
    cut = int((n > CFG["deb_max_len"]).sum())
    print(f"T5 {name}: {len(n):,}개 중 {CFG['deb_max_len']}토큰(특수 토큰 포함)을 넘어 잘리는 지문 {cut}개 ({cut / max(1, len(n)):.4%}) | "
          f"토큰 수 중앙값 {int(np.median(n))}, 99% {int(np.percentile(n, 99))}, 최대 {int(n.max())}", flush=True)
    return cut / max(1, len(n))
''')

# ---------------------------------------------------------------- 22. 실행 셀
sub(22, '''deb_dir = find_deberta()
''', '''deb_dir = find_deberta()
if (WORK_DIR / DEB_PROBE_FILE).exists():  # v14-H4: 앞 실행의 탐침이 대체 백본으로 바꿨으면(이어 하기·H4s) 같은 백본을 씀
    _pb = json.load(open(WORK_DIR / DEB_PROBE_FILE)).get("deb_backbone", CFG["deb_backbone"])
    if _pb != CFG["deb_backbone"]:
        print(f"probe.json의 백본 {_pb}을 씁니다 (설정 {CFG['deb_backbone']}).", flush=True)
        assert _pb == CFG["h4_alt_backbone"], _pb
        CFG["deb_backbone"], deb_dir = _pb, h4_alt_dir()
''')
sub(22, '''    model, dtok = build_deberta(deb_dir, device)
''', '''    model, dtok = build_deberta(deb_dir, device)
    h4_t0 = time.time()
    h4_trunc_report("train", train.text.values, dtok)  # v14-H4 T5
    probe = None
    if (WORK_DIR / DEB_PROBE_FILE).exists():  # v14-H4: 이어 하기·H4s는 같은 폴더의 탐침 결과(백본, 배치, checkpointing, fp16/fp32)를 씀
        probe = json.load(open(WORK_DIR / DEB_PROBE_FILE))
        CFG["deb_batch_size"], CFG["deb_grad_accum"], CFG["deb_amp"] = probe["batch_size"], probe["grad_accum"], probe["deb_amp"]
        h4_set_gc(model, probe["grad_ckpt"])
        if CFG["deb_amp"] == "fp32":
            model.amp_dtype = None
        print(f"[probe] 앞 실행의 탐침 결과를 씁니다: 백본 {probe['deb_backbone']}, {probe['chosen']}, deb_amp {probe['deb_amp']}, "
              f"{probe['s_per_step']}초/스텝", flush=True)
''')
sub(22, '''                deb_pool, deb_w = deb_stage1_pool()
                if deb_pool is not None:
''', '''                deb_pool, deb_w = deb_stage1_pool()
                if deb_pool is not None:
                    # v14-H4: T3(행 수·라벨별), T5(잘린 비율), 탐침(probe.json, 시간 멈춤, 대체 백본) (설계 3.3절·5.4절)
                    _cnt = deb_pool.model.value_counts()
                    print(f"T3 Stage 1 행 {len(deb_pool):,}개 ({CFG['deb_pool_mode']}) | 라벨별 최소 {_cnt.min():,} / 최대 {_cnt.max():,} | "
                          + ", ".join(f"{l} {_cnt.get(l, 0)}" for l in LABELS), flush=True)
                    h4_trunc_report(f"Stage 1 풀({CFG['deb_pool_mode']})", deb_pool.text.values, dtok)
                    if probe is None and CFG["h4_probe"]:  # 앞 실행의 probe.json이 있으면 위에서 이미 씀(체크포인트의 스텝 수와 맞추려고)
                        _ids1 = deb_tokenize(dtok, deb_pool.text.tolist())
                        probe, model = h4_probe(model, dtok, device, _ids1, deb_pool.model.map(L2I).values, deb_w, len(deb_pool),
                                                CFG["deb_stage1_epochs"])
                        del _ids1
                        gc.collect()
                        if probe["fallback"]:  # 대체 백본: 구조 저장(ntl_mbert_base)도 base config로
                            model.backbone.config.save_pretrained(base_out)
                    if CFG["h4_stage1_val"] == "fold0":
                        _val1 = (train.text.values[holdout_idx].tolist(), y[holdout_idx])
                    else:
                        _val1 = (train.text.tolist(), y)
''')
sub(22, '''                                               val=(train.text.tolist(), y), val_points=CFG["deb_val_points"][0],
                                               warmup_frac=CFG["deb_stage1_warmup"], seed_offset=CFG["deb_stage1_seed_offset"])
                    if not finished and CFG["deb_stage1_ckpt_min"] > 0:
                        raise SystemExit("DeBERTa Stage 1이 끝나지 않았습니다. 체크포인트(" + DEB_STAGE1_CKPT + ")에서 이어 하세요.")''',
    '''                                               val=_val1, val_points=CFG["deb_val_points"][0],
                                               warmup_frac=CFG["deb_stage1_warmup"], seed_offset=CFG["deb_stage1_seed_offset"])
                    _st = DEB_STATS.get("deb-stage1", {})
                    print(f"T4 Stage 1 스텝 {_st.get('step')}/{_st.get('n_steps')} (행 {_st.get('rows'):,} ÷ {CFG['deb_batch_size'] * CFG['deb_grad_accum']} 올림"
                          f" = {math.ceil(math.ceil(_st.get('rows', 0) / CFG['deb_batch_size']) / CFG['deb_grad_accum'])}) | 비정상 손실로 건너뜀 "
                          f"{_st.get('skipped')}회 ({_st.get('skipped', 0) / max(1, _st.get('step', 0) * CFG['deb_grad_accum']):.4%}) | "
                          f"fp16 overflow {_st.get('overflow')}회 | 예산·NTL_STOP_AT 미완료 {not finished}", flush=True)
                    if not finished and (CFG["deb_stage1_ckpt_min"] > 0 or CFG["h4_require_stage1_done"]):
                        h4_fail("ModernBERT Stage 1이 끝나지 않았습니다" + (f". 체크포인트({DEB_STAGE1_CKPT})에서 이어 하세요."
                                                                         if CFG["deb_stage1_ckpt_min"] > 0 else " (체크포인트 없음)."))''')
sub(22, '''                    if device.type == "cuda":
                        print(f"DeBERTa Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")''',
    '''                    if device.type == "cuda":
                        print(f"ModernBERT Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")''')
sub(22, '''        s1 = deb_predict(model, dtok, device, train.text.values[holdout_idx])
        print(f"DeBERTa Stage 1 fold 0 BA: {balanced_accuracy_score(y[holdout_idx], s1.argmax(1)):.4f} | {elapsed()}")
        deb_oof, deb_test = deb_cv(model, dtok, device)''', '''        s1 = deb_predict(model, dtok, device, train.text.values[holdout_idx])
        print(f"ModernBERT Stage 1 fold 0 BA: {balanced_accuracy_score(y[holdout_idx], s1.argmax(1)):.4f} | {elapsed()}")
        h4_t1 = time.time()
        deb_oof, deb_test = deb_cv(model, dtok, device)''')
sub(22, '''    print(f"DeBERTa OOF BA: {balanced_accuracy_score(y, deb_oof.argmax(1)):.4f} "
          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], deb_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
    if device.type == "cuda":
        print(f"DeBERTa 구간 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")''',
    '''    if CFG["deb_fold_subset"] is None:
        print(f"ModernBERT OOF BA: {balanced_accuracy_score(y, deb_oof.argmax(1)):.4f} "
              f"(fold 0: {balanced_accuracy_score(y[holdout_idx], deb_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
    else:  # v14-H4 P0: 학습한 fold만
        for _k in CFG["deb_fold_subset"]:
            _b = cv_folds[_k][1]
            print(f"ModernBERT fold {_k} BA ({len(_b)}행): {balanced_accuracy_score(y[_b], deb_oof[_b].argmax(1)):.4f} | {elapsed()}")
    _peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    if device.type == "cuda":
        print(f"ModernBERT 구간 GPU 메모리 최대 사용량: {_peak:.1f}GB")
    if "h4_t1" in globals():  # v14-H4: 시간 기록 (이 실행분)
        _times = dict(tag=CFG["deb_file_tag"], run=CFG["h4_run"], deb_backbone=CFG["deb_backbone"],
                      stage1_and_prep_min=round((h4_t1 - h4_t0) / 60, 2), stage2_min=round((time.time() - h4_t1) / 60, 2),
                      total_min=round((time.time() - h4_t0) / 60, 2), notebook_min=round((time.time() - T0) / 60, 2),
                      gpu_peak_gib=None if _peak is None else round(_peak, 3), batch=[CFG["deb_batch_size"], CFG["deb_grad_accum"]],
                      grad_ckpt=CFG["deb_grad_ckpt"], deb_amp=CFG["deb_amp"], stats=DEB_STATS)
        with open(WORK_DIR / DEB_TIMES_FILE, "w") as f:
            json.dump(_times, f, ensure_ascii=False, indent=1)
        print("시간 기록:", WORK_DIR / DEB_TIMES_FILE, json.dumps({k: v for k, v in _times.items() if k != "stats"}, ensure_ascii=False), flush=True)''')
sub(22, '''else:
    print("DeBERTa를 건너뜁니다. GPU와 DeBERTa 입력(사전학습 모델 또는 ntl_deb_base + 저장 결과)을 확인하세요.")''',
    '''    print(f"== H4 {CFG['h4_run']} DONE ==", elapsed(), flush=True)  # v14-H4 끝 표시 줄
else:
    h4_fail("ModernBERT를 건너뜁니다. GPU와 ModernBERT 입력(사전학습 모델 또는 ntl_mbert_base + 저장 결과)을 확인하세요.")''')

# ---------------------------------------------------------------- 저장과 diff
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
dst = ROOT / "name_that_llm_v14_H4.ipynb"
with open(dst, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("원본:", SRC.name, "md5", got)
print("저장:", dst.name, "md5", hashlib.md5(dst.read_bytes()).hexdigest())
print("\n==== 원본(name_that_llm_v11_H4.ipynb)과의 코드 셀 줄 단위 diff ====")
n_add = n_del = 0
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    new = "".join(c["source"])
    if new == ORIG[i]:
        continue
    for line in difflib.unified_diff(ORIG[i].splitlines(), new.splitlines(), f"v11_H4 cell {i}", f"v14_H4 cell {i}", lineterm="", n=1):
        print(line)
        if line.startswith("+") and not line.startswith("+++"):
            n_add += 1
        elif line.startswith("-") and not line.startswith("---"):
            n_del += 1
print(f"==== diff 끝: 코드 줄 +{n_add} / -{n_del} ====")
