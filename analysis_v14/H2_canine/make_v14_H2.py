"""name_that_llm_v11_H4.ipynb -> name_that_llm_v14_H2.ipynb (실험 14-H2: 문자 수준 인코더 CANINE-C를 세 번째 신경망 분기 자리에서 학습).

설계: analysis_v14/H2_canine/design.md 3장. H4 노트북(md5 aeb225d1d56138d4ad50e2893922c05a, 읽기만)에서 바뀌는 것:
- DeBERTa 셀(21·22)의 백본만 google/canine-c로 바꿉니다(분류기 클래스·학습 루프·Stage 1/2·이어 하기는 그대로).
  입력은 문자(코드 포인트) 그대로, max_len 2048, 마지막 층 평균 풀링, 동적 패딩 4의 배수, 실효 배치 16(탐침으로 16 x 1 또는 8 x 2).
- CFG(셀 8): lr Stage 1 3e-5 / Stage 2 2e-5, warmup 0.1, Stage 1 seed 42(+epoch), 사전학습에서 시작(deb_stage1_init=None),
  파일 이름 ntl_canine_<tag>_*, 새 키 deb_fold_subset(P0 fold 0만), deb_stage2_seed_offset(H2s +100), deb_pad_multiple, h2_*(탐침·시간 멈춤·끝 표시).
- 탐침·fp16 점검·시간 멈춤(설계 3.3절), Stage 1 곡선은 fold 0 540행 10점, T2 config assert, T5 잘린 비율, 끝 표시/실패 표시 줄.
- 기본값은 본 학습(H2, tag v14h2, 풀 전체). P0(v14h2p0)와 H2s(v14h2s)는 실행 사본(colab/make_deb_run.py)이 NTL_CFG로 덮어씁니다.
- LoRA·n-gram 학습은 Colab 실행 사본에서 끕니다(use_lora=false, n-gram 셀은 sample_pool까지만).

사용: .venv/bin/python analysis_v14/H2_canine/make_v14_H2.py            # name_that_llm_v14_H2.ipynb를 새로 만들고 원본과의 코드 diff 출력
      .venv/bin/python analysis_v14/H2_canine/make_v14_H2.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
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
put(0, f"""> **v14-H2 · 문자 수준 인코더 CANINE-C 분기 학습용** · {RESULT}
>
> 이 노트북은 실험 14-H2의 **학습용**입니다. v11-H4 노트북의 DeBERTa 셀(4-2장)에서 **백본만 문자 수준 인코더 `google/canine-c`로** 바꿨습니다. 입력은 지문의 문자(유니코드 코드 포인트) 그대로이고 최대 2,048자입니다. 분류기 구조(마지막 층 평균 풀링 → dropout → Linear), Stage 1(Open Pool) → Stage 2(train fold) 순서, 이어 하기는 DeBERTa와 같습니다. 학습률은 Stage 1 3e-5 / Stage 2 2e-5이고, 사전학습 가중치에서 시작합니다. 기본값은 본 학습(풀 전체, 파일 이름 `ntl_canine_v14h2_*`)이며, P0(라벨당 2,500개 표본, fold 0만, `v14h2p0`)와 Stage 2 시드 반복(H2s, `v14h2s`)은 Colab 실행 사본이 설정을 덮어씁니다. 블렌드에 넣는 일은 서버 평가(`analysis_v14/H2_canine/h2_eval.py`)가 합니다. 설계는 `analysis_v14/H2_canine/design.md`, 노트북을 만든 스크립트는 `analysis_v14/H2_canine/make_v14_H2.py`입니다.
""")

# ---------------------------------------------------------------- 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v14-H2: 문자 수준 인코더 CANINE-C 분기 학습)\n\n"
    "> v14-H2 변경점: \"4-2. DeBERTa 분류기\" 셀의 백본을 CANINE-C로 바꿨습니다(아래 \"v14-H2\" 절 참고). "
    "이 노트북은 CANINE 분기 학습용이고, 블렌드는 서버에서 계산합니다.\n>\n")

# ---------------------------------------------------------------- 6. Colab 준비 셀
sub(6, '''    snapshot_download("microsoft/deberta-v3-large", local_dir="/content/models/deberta-v3-large",
                      allow_patterns=["config.json", "spm.model", "tokenizer_config.json", "pytorch_model.bin"])
''', '''    # v14-H2: DeBERTa 대신 문자 수준 인코더 CANINE-C(약 0.5GB)를 받습니다. TF·Flax 가중치는 받지 않습니다.
    snapshot_download("google/canine-c", local_dir="/content/models/canine-c",
                      ignore_patterns=["*.h5", "*.msgpack", "*.ot", "tf_*", "flax_*", "rust_*", "*.onnx"])
''')
sub(6, '        NTL_DEB_MODEL="/content/models/deberta-v3-large",\n', '        NTL_DEB_MODEL="/content/models/canine-c",  # v14-H2\n')
sub(6, '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''', '''    # v14-H2: 이어 할 파일(ntl_canine_*, canine_curve_*, probe.json)이 있으면 알려 줍니다. 시작 가중치는 없습니다(사전학습에서 시작).
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_canine_*") + _glob.glob("/content/out/canine_curve_*")
                   + _glob.glob("/content/out/probe.json"))
    print("v14-H2: /content/out에 있는 CANINE 파일(있으면 그 자리에서 이어 함):", _have or "없음")
''')

# ---------------------------------------------------------------- 8. CFG
for old, new in [
    ("    deb_max_len=512,             # [CLS], [SEP] 포함 토큰 수. train 지문의 99%가 약 420토큰 이하\n",
     "    deb_max_len=2048,            # v14-H2: CANINE은 문자 수. [CLS], [SEP] 포함. train 최대 1,900자, Open Pool 2,048자 넘는 행 0.0%\n"),
    ("    deb_batch_size=8,\n", "    deb_batch_size=16,           # v14-H2: 탐침(설계 3.3절)이 16 x 1 또는 8 x 2로 정함\n"),
    ("    deb_grad_accum=2,            # 실효 배치 16\n", "    deb_grad_accum=1,            # 실효 배치 16\n"),
    ("    deb_stage1_epochs=1, deb_stage1_lr=1e-5, deb_stage1_budget_h=14.0,  # v11-H4: Stage 1b는 v10(2e-5)의 절반. 예산은 실행 한 번 기준\n",
     "    deb_stage1_epochs=1, deb_stage1_lr=3e-5, deb_stage1_budget_h=7.0,  # v14-H2: base 크기라 DeBERTa-large(2e-5)보다 높임. 예산은 실행 한 번 기준(P0 2.3)\n"),
    ('    deb_file_tag="v11h4",        # v11-H4: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10은 ntl_deb_v10_*). 대조군 C0는 "v11c0"\n',
     '    deb_file_tag="v14h2",        # v14-H2: 파일 이름 ntl_canine_<tag>_*, 곡선 canine_curve_<tag>.csv. P0 "v14h2p0", Stage 2 시드 반복 "v14h2s"\n'),
    ('    deb_stage1_init="ntl_deb_v10_stage1.pt",  # v11-H4: Stage 1(b) 시작 가중치. 입력 폴더 또는 WORK_DIR에서 찾음. None이면 v10처럼 사전학습 모델에서 시작\n',
     '    deb_stage1_init=None,        # v14-H2: 사전학습 CANINE-C에서 시작. H2s는 "ntl_canine_v14h2_stage1.pt"(H2 Stage 1 결과)를 그대로 씀\n'),
    ("    deb_stage1b=True,            # v11-H4: True = 시작 가중치에서 Stage 1을 1 epoch 더(Stage 1b). False = 시작 가중치를 그대로 Stage 1 결과로 씀(C0)\n",
     "    deb_stage1b=True,            # v11-H4: True = 시작 가중치에서 Stage 1을 1 epoch 더(Stage 1b). False = 시작 가중치를 그대로 Stage 1 결과로 씀(v14-H2 H2s)\n"),
    ("    deb_stage1_warmup=0.05,      # v11-H4: Stage 1 전용 warmup 비율 (Stage 2는 deb_warmup 그대로)\n",
     "    deb_stage1_warmup=0.1,       # v14-H2: Stage 1 warmup 10% (Stage 2는 deb_warmup 그대로)\n"),
    ("    deb_stage1_seed_offset=1,    # v11-H4: Stage 1 배치 순서 seed = seed + 이 값 + epoch (v10 Stage 1은 0 = seed 42)\n",
     "    deb_stage1_seed_offset=0,    # v14-H2: Stage 1 배치 순서 seed = seed + 이 값 + epoch = 42 + epoch\n"),
    ("    deb_stage1_epochs_total=2,   # v11-H4: 기록용. 저장 가중치 cfg에 남아 v10 가중치(1 epoch)와 구별됨\n",
     "    deb_stage1_epochs_total=1,   # 기록용 (v14-H2: 사전학습에서 1 epoch)\n"),
    ("    deb_val_points=[30, 10],     # v10: 학습 중 검증 손실을 재는 횟수 [Stage 1, Stage 2 fold]. Stage 1은 train 전체, fold는 그 fold의 검증 지문\n",
     "    deb_val_points=[10, 10],     # v14-H2: [Stage 1, Stage 2 fold]. Stage 1은 fold 0 540행(h2_stage1_val), fold는 그 fold의 검증 지문\n"),
    ("    deb_stage2_epochs=2, deb_stage2_lr=1e-5, deb_stage2_budget_h=0.5,\n",
     "    deb_stage2_epochs=2, deb_stage2_lr=2e-5, deb_stage2_budget_h=0.5,  # v14-H2: Stage 2 lr 2e-5\n"),
    ('    deb_save_folds=False,        # fold 가중치 저장 여부 (fold당 약 0.9GB). Kaggle에서 "folds"로 추론하려면 True\n',
     '    deb_save_folds=True,         # v14-H2: 본 학습은 fold 가중치 저장 (fold당 약 0.26GB, 커널 OOF 재계산용). P0·H2s는 False\n'
     '    # v14-H2 (설계 3.2·3.3절)\n'
     '    deb_backbone="google/canine-c",  # 기록용. 실제 폴더는 NTL_DEB_MODEL 또는 입력의 model_type "canine" config\n'
     '    deb_pad_multiple=4,          # 동적 패딩 폭을 이 수의 배수로 올림 (CANINE 다운샘플 4배)\n'
     '    deb_fold_subset=None,        # None이면 fold 5개 + 전체 학습. [0]이면 fold 0만(P0, 전체 학습 없음)\n'
     '    deb_stage2_seed_offset=0,    # Stage 2 배치 순서 seed = seed + 이 값 + epoch. H2s는 100\n'
     '    h2_run="MAIN",               # 끝 표시 줄 "== H2 <값> DONE ==" (P0 / MAIN / H2S)\n'
     '    h2_expect_config=dict(model_type="canine", hidden_size=768, downsampling_rate=4),  # T2 config assert\n'
     '    h2_probe=True,               # Stage 1 전 메모리 탐침과 fp16 점검 (probe.json). 같은 폴더에 probe.json이 있으면 그 결과를 씀\n'
     '    h2_probe_max_gib=14.0,       # 16 x 1 탐침 최대 메모리가 이보다 크거나 OOM이면 8 x 2\n'
     '    h2_probe_steps=30, h2_probe_skip=5,  # 실제 배치 30스텝으로 s/스텝 (앞 5스텝 제외)\n'
     '    h2_probe_fake=None,          # CPU 점검 전용: {"peak": {"16x1": GiB, ...}, "nonfinite": ["auto"]}로 메모리·NaN을 흉내 냄\n'
     '    h2_stage1_max_h=None,        # 예상 Stage 1 시간(s/스텝 x 스텝)이 이보다 크면 시작하지 않고 멈춤. P0 2.0\n'
     '    h2_stage1_val="fold0",       # Stage 1 곡선을 fold 0 540행으로 잼 ("train"이면 v10처럼 train 전체)\n'
     '    h2_require_stage1_done=True,  # Stage 1이 예산·NTL_STOP_AT에 걸려 끝나지 않으면 실패로 멈춤 (체크포인트가 없어도)\n'),
]:
    sub(8, old, new)

# ---------------------------------------------------------------- 20. 설명
sub(20, "### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)\n", """### v14-H2: 백본을 문자 수준 인코더 CANINE-C로

이 셀들은 DeBERTa 대신 **CANINE-C**(`google/canine-c`, 약 132M, 은닉 768, 깊은 층 12개)를 학습합니다. CANINE은 서브워드 토크나이저 없이 유니코드 코드 포인트를 바로 받습니다. 문자 층 하나 → 4배 다운샘플 → 깊은 층 12개 → 업샘플 → 문자 층 하나 순서라 깊은 층은 문자 수의 1/4 길이에서 돕니다.

| 항목 | v14-H2 | DeBERTa(v10/H4) |
|---|---|---|
| 입력 | 지문 문자 그대로, 최대 2,048자([CLS]·[SEP] 포함) | 512토큰 |
| 풀링 | 마지막 층(문자 수준) 평균, 패딩 제외 | 같음 |
| lr | Stage 1 3e-5 / Stage 2 2e-5, 헤드 × 20, warmup 10% | 2e-5 / 1e-5 |
| 배치 | 실효 16 (탐침으로 16 × 1 또는 8 × 2) | 8 × 2 |
| 패딩 | 배치 안 최대 길이를 4의 배수로 올림 | 배치 안 최대 길이 |

- **탐침**: Stage 1 전에 가장 긴 지문으로 채운 마이크로 배치 16으로 3번 학습해 봅니다. OOM이거나 최대 메모리가 14.0GiB를 넘으면 8 × 2를 씁니다. 그다음 실제 배치 30스텝(앞 5스텝 제외)으로 s/스텝을 잽니다. 손실이 한 번이라도 NaN/inf면 fp32로 바꿔 다시 잽니다. 결과는 `probe.json`입니다.
- **시간 멈춤**: `h2_stage1_max_h`가 있으면 예상 Stage 1 시간이 그보다 길 때 시작하지 않습니다(P0 2.0시간).
- Stage 1 곡선은 fold 0의 540행으로 10번 잽니다(기록만). 마지막 가중치를 씁니다.
- 끝나면 `== H2 P0 DONE ==` / `== H2 MAIN DONE ==` / `== H2 H2S DONE ==`, 실패하면 `== H2 FAIL ==`을 출력합니다.

### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)
""")

# ---------------------------------------------------------------- 21. 정의 셀
sub(21, '''# v11-H4: 파일 이름을 deb_file_tag로 정합니다(v10 ntl_deb_v10_*, v7 ntl_deb_*와 섞이지 않게). 대조군 C0는 "v11c0"
_T = CFG["deb_file_tag"]
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = f"ntl_deb_{_T}_stage1.pt", f"ntl_deb_{_T}_full.pt", f"ntl_deb_{_T}_oof.npz"
DEB_STAGE1_CKPT, DEB_OOF_PARTIAL, DEB_CURVE_FILE = f"ntl_deb_{_T}_stage1_ckpt.pt", f"ntl_deb_{_T}_oof_partial.npz", f"deb_curve_{_T}.csv"
DEB_FOLD_FILES = [f"ntl_deb_{_T}_fold{k}.pt" for k in range(CFG["n_folds"])]
DEB_BASE_DIR = "ntl_deb_base"  # 토크나이저와 config만 (가중치 없음)
''', '''# v14-H2: 이 셀의 "DeBERTa" 분기 자리에서 문자 수준 인코더 CANINE-C를 학습합니다(함수 이름은 v10 그대로 둠).
# 파일 이름은 ntl_canine_<deb_file_tag>_* (v11-H4 ntl_deb_*와 섞이지 않게). P0 "v14h2p0", 본 학습 "v14h2", Stage 2 시드 반복 "v14h2s"
_T = CFG["deb_file_tag"]
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = f"ntl_canine_{_T}_stage1.pt", f"ntl_canine_{_T}_full.pt", f"ntl_canine_{_T}_oof.npz"
DEB_STAGE1_CKPT, DEB_OOF_PARTIAL, DEB_CURVE_FILE = f"ntl_canine_{_T}_stage1_ckpt.pt", f"ntl_canine_{_T}_oof_partial.npz", f"canine_curve_{_T}.csv"
DEB_FOLD_FILES = [f"ntl_canine_{_T}_fold{k}.pt" for k in range(CFG["n_folds"])]
DEB_FOLD_OOF_FILES = [f"ntl_canine_{_T}_oof_fold{k}.npz" for k in range(CFG["n_folds"])]  # v14-H2: fold 부분 실행(P0)의 fold별 OOF
DEB_BASE_DIR = "ntl_canine_base"  # 토크나이저와 config만 (가중치 없음)
DEB_PROBE_FILE, DEB_TIMES_FILE = "probe.json", f"ntl_canine_{_T}_times.json"
DEB_STATS = {}  # v14-H2: 단계별 스텝·건너뜀·시간 (T4 점검, times.json)


def h2_fail(msg):
    """v14-H2: 실패 표시 줄을 찍고 멈춥니다(papermill이 실행을 멈추고, 체인은 끝 표시 줄이 없으므로 실패로 봅니다)."""
    print(f"== H2 FAIL == {msg}", flush=True)
    raise SystemExit(msg)


try:  # v14-H2: 셀에서 예외가 나면 실패 표시 줄을 먼저 찍습니다(Jupyter 커널에서만).
    get_ipython().set_custom_exc((Exception,), lambda shell, etype, value, tb, tb_offset=None: (
        print(f"== H2 FAIL == {etype.__name__}: {value}", flush=True), shell.showtraceback((etype, value, tb), tb_offset=tb_offset)))
except NameError:
    pass
''')
sub(21, '''            if json.load(open(cfg_path)).get("model_type") == "deberta-v2":  # DeBERTa-v3도 이 이름을 씁니다.
                found.append(str(Path(cfg_path).parent))
        except (OSError, ValueError):
            continue
    found.sort(key=lambda d: (not has_weights(d), "large" not in d))''', '''            if json.load(open(cfg_path)).get("model_type") == "canine":  # v14-H2
                found.append(str(Path(cfg_path).parent))
        except (OSError, ValueError):
            continue
    found.sort(key=lambda d: not has_weights(d))''')
sub(21, '''    except Exception as e:
        # 학습(Colab)과 추론(Kaggle)의 transformers 버전이 다르면 저장된 tokenizer_config.json을 못 읽을 수 있습니다
        # (5.x에서 저장한 것을 4.x에서 읽으면 AttributeError). tokenizer.json을 직접 읽으면 토큰 id가 학습 때와 같습니다.
        from transformers import PreTrainedTokenizerFast
        print(f"AutoTokenizer 로드 실패({type(e).__name__}): tokenizer.json을 직접 읽습니다.")
        tok = PreTrainedTokenizerFast(tokenizer_file=str(Path(base_dir) / "tokenizer.json"), pad_token="[PAD]",
                                      cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]", mask_token="[MASK]")
    if has_weights(base_dir):
        backbone = AutoModel.from_pretrained(base_dir)
    else:
        backbone = AutoModel.from_config(AutoConfig.from_pretrained(base_dir))  # 학습한 가중치로 곧 덮어씁니다.
    backbone = backbone.float()
''', '''    except Exception as e:
        # v14-H2: CanineTokenizer는 어휘 파일이 없어 직접 만들어도 같습니다(코드 포인트 그대로, [CLS] 0xE000, [SEP] 0xE001, [PAD] 0).
        from transformers import CanineTokenizer
        print(f"AutoTokenizer 로드 실패({type(e).__name__}): CanineTokenizer()를 직접 만듭니다.")
        tok = CanineTokenizer(model_max_length=CFG["deb_max_len"])
    if has_weights(base_dir):
        backbone = AutoModel.from_pretrained(base_dir)
    else:
        backbone = AutoModel.from_config(AutoConfig.from_pretrained(base_dir))  # 학습한 가중치로 곧 덮어씁니다.
    backbone = backbone.float()
    _c = backbone.config  # v14-H2 T2: config assert (설계 5.4절)
    _got = dict(model_type=_c.model_type, hidden_size=_c.hidden_size, downsampling_rate=getattr(_c, "downsampling_rate", None))
    print(f"T2 백본 config: model_type {_got['model_type']} / hidden_size {_got['hidden_size']} / downsampling_rate "
          f"{_got['downsampling_rate']} / 층 {_c.num_hidden_layers} / 기대 {CFG['h2_expect_config']}", flush=True)
    if _got != dict(CFG["h2_expect_config"]):
        h2_fail(f"T2 config가 기대와 다릅니다: {_got}")
''')
sub(21, '''    print(f"DeBERTa: {base_dir} | 파라미터 {n:,}개 (전부 학습) | 연산 정밀도 {amp or torch.float32} | 풀링 {CFG['deb_pooling']}")''',
    '''    print(f"CANINE: {base_dir} | 파라미터 {n:,}개 (전부 학습) | 연산 정밀도 {amp or torch.float32} | 풀링 {CFG['deb_pooling']}")''')
sub(21, '''def deb_tokenize(tok, texts, chunk=10000):
    """v10: 풀 전체(약 23만 개)를 다루므로 나눠서 토크나이즈하고 int32 배열로 보관합니다(값은 v9와 같음)."""
    texts, out = list(texts), []
    for i in range(0, len(texts), chunk):
        out += [np.asarray(s, dtype=np.int32) for s in
                tok(texts[i:i + chunk], truncation=True, max_length=CFG["deb_max_len"])["input_ids"]]
    return out


def deb_collate(ids_list, idx, pad_id, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
''', '''_DEB_TOK_CHECKED = []


def deb_tokenize(tok, texts, chunk=10000):
    """v14-H2: CANINE 입력 = [CLS](0xE000) + 지문의 코드 포인트 + [SEP](0xE001), 최대 deb_max_len개(앞에서부터 자름).
    CanineTokenizer는 파이썬으로 한 글자씩 처리해 풀 전체(약 23만 개)에 느리므로 같은 규칙을 numpy로 만듭니다.
    처음 호출 때 앞 64개와 가장 긴 8개를 토크나이저 출력과 비교해 다르면 멈춥니다."""
    texts = list(texts)
    keep = CFG["deb_max_len"] - 2
    cls_, sep_ = np.array([tok.cls_token_id], dtype=np.int32), np.array([tok.sep_token_id], dtype=np.int32)
    out = [np.concatenate((cls_, np.frombuffer(s[:keep].encode("utf-32-le"), dtype=np.uint32).astype(np.int32), sep_)) for s in texts]
    if not _DEB_TOK_CHECKED and texts:
        pick = sorted(set(range(min(64, len(texts)))) | set(np.argsort([-len(s) for s in texts])[:8].tolist()))
        ref = tok([texts[i] for i in pick], truncation=True, max_length=CFG["deb_max_len"])["input_ids"]
        bad = [i for i, r in zip(pick, ref) if list(out[i]) != list(r)]
        print(f"CANINE 입력 확인: numpy 변환 = CanineTokenizer 출력 ({len(pick)}개 중 다른 것 {len(bad)}개, 가장 긴 입력 {max(len(out[i]) for i in pick)}개)",
              flush=True)
        if bad:
            h2_fail(f"CANINE 입력 변환이 토크나이저와 다릅니다: 행 {bad[:5]}")
        _DEB_TOK_CHECKED.append(True)
    return out


def deb_collate(ids_list, idx, pad_id, device):
    seqs = [ids_list[i] for i in idx]
    width = -(-max(map(len, seqs)) // CFG["deb_pad_multiple"]) * CFG["deb_pad_multiple"]  # v14-H2: 4의 배수로 올림
''')
sub(21, '''    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "''',
    '''    DEB_STATS[name] = dict(step=step, n_steps=n_steps, rows=len(texts), skipped=skipped, overflow=overflow, done=True,
                           minutes=round((time.time() - start) / 60, 2), batch=[bs, accum])  # v14-H2 (T4)
    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, fp16 overflow로 건너뛴 갱신 {overflow}회, "''')
sub(21, '''                why = "시간 예산" if time.time() - start > budget_h * 3600 else "NTL_STOP_AT"
''', '''                why = "시간 예산" if time.time() - start > budget_h * 3600 else "NTL_STOP_AT"
                DEB_STATS[name] = dict(step=step, n_steps=n_steps, rows=len(texts), skipped=skipped, overflow=overflow, done=False,
                                       minutes=round((time.time() - start) / 60, 2), batch=[bs, accum], why=why)  # v14-H2 (T4)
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
    '''    subset = CFG["deb_fold_subset"]  # v14-H2: None이면 fold 5개 + 전체, [0]이면 fold 0만(P0)
    for k, (a, b) in enumerate(cv_folds):
        if subset is not None and k not in subset:
            continue
        if k in done:
            print(f"fold {k}: (저장된 OOF) CANINE BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}")
            continue
        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}",
                              val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1],
                              seed_offset=CFG["deb_stage2_seed_offset"])
        if not fin:  # v11-H4: 덜 학습된 fold로 OOF를 만들지 않음. 끝난 fold는 부분 파일에 있으므로 다시 실행하면 이어 함
            h2_fail(f"CANINE Stage 2 fold {k}가 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")''')
sub(21, '''        print(f"fold {k}: DeBERTa BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | {elapsed()}", flush=True)
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of)''',
    '''        if subset is not None:  # v14-H2 P0: fold별 OOF 조각 (키 oof [n_fold x 18], idx = 2,699행 기준 위치, ids, y)
            np.savez(WORK_DIR / DEB_FOLD_OOF_FILES[k], oof=oof[b], idx=b, ids=train.id.astype(str).values[b].astype("U"), y=y[b])
            print("저장:", WORK_DIR / DEB_FOLD_OOF_FILES[k], flush=True)
        print(f"fold {k}: CANINE BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | {elapsed()}", flush=True)
    if subset is not None:  # v14-H2: fold 부분 실행은 전체 OOF·전체 학습 모델을 만들지 않음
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
            h2_fail("CANINE 전체 학습이 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        save_deb(model, DEB_FULL_FILE)
    test_logits = deb_predict(model, tok, device, test.text.values)
    # v14-H2: OOF 파일에 테스트 로짓도 넣습니다(키 oof, test, y, fold, ids, test_ids).
    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, test=test_logits, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of,
             test_ids=test.id.astype(str).values.astype("U"))
    return oof, test_logits''')

# 탐침·T5 함수 (셀 21 끝에 덧붙임)
put(21, get(21).rstrip("\n") + '''


# ---- v14-H2: 메모리 탐침, fp16 점검, s/스텝 (설계 3.3절) ----
def h2_probe_choose(results, max_gib):
    """탐침 규칙: 16 x 1이 OOM이 아니고 최대 메모리 ≤ max_gib(GPU가 없으면 메모리 기준 없음)면 16 x 1, 아니면 8 x 2."""
    r = results.get("16x1")
    if r is not None and not r["oom"] and (r["peak_gib"] is None or r["peak_gib"] <= max_gib):
        return 16, 1
    return 8, 2


def _h2_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _h2_probe_steps(model, tok, device, ids_list, batches, labels, weights, accum, n_steps, fake_bad):
    """옵티마이저까지 포함해 n_steps번 갱신합니다. (스텝별 초, 비정상 손실 수)를 돌려줍니다. 가중치는 부르는 쪽이 되돌립니다."""
    optim = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp_dtype == torch.float16)
    times, bad, mb = [], 0, 0
    model.train()
    for s in range(n_steps):
        _h2_sync(device)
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
        _h2_sync(device)
        times.append(time.time() - t)
    del optim, scaler
    gc.collect()
    return times, bad


def h2_probe(model, tok, device, ids_list, labels, weights, n_rows, epochs):
    """설계 3.3절. 결과: CFG의 deb_batch_size·deb_grad_accum·deb_amp를 정하고 WORK_DIR/probe.json에 씁니다.
    모델 가중치는 탐침 전 상태로 되돌립니다(옵티마이저는 버림)."""
    fake = CFG.get("h2_probe_fake") or {}
    state0 = deb_state(model, half=False)
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)
    w_t = torch.ones(len(labels)) if weights is None else torch.tensor(np.asarray(weights, dtype=np.float32))
    lengths = np.array([len(s) for s in ids_list])
    longest = int(np.argmax(lengths))
    # 설계 3.3절: 2,048자(특수 문자 포함)로 채운 입력. 가장 긴 지문의 문자를 되풀이해 deb_max_len을 채웁니다.
    syn = [np.concatenate((ids_list[longest][:1], np.resize(ids_list[longest][1:-1], CFG["deb_max_len"] - 2),
                           ids_list[longest][-1:])).astype(np.int32)]
    syn_lab, syn_w = labels_t[[longest]], w_t[[longest]]
    out = dict(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None, n_rows=n_rows,
               longest_chars=len(syn[0]), longest_pool_chars=int(lengths[longest]), max_gib=CFG["h2_probe_max_gib"], tries=[])
    for attempt in range(2):  # 0: deb_amp 그대로(auto -> T4 fp16), 1: fp32로 다시
        amp_name = CFG["deb_amp"]  # "auto"(T4에서 fp16 autocast) 또는 "fp32". CPU에서는 둘 다 fp32로 돌고 이름만 다름
        mem = {}
        for bs, accum in ((16, 1), (8, 2)):
            key = f"{bs}x{accum}"
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            r = dict(batch=key, amp=amp_name, oom=False, peak_gib=None)
            try:
                # 2,048자로 채운 마이크로 배치 bs개로 3번 갱신(옵티마이저 포함)
                _h2_probe_steps(model, tok, device, syn, [np.zeros(bs, dtype=int)] * (3 * accum), syn_lab, syn_w, accum, 3, False)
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
            mem[key] = r
            print(f"[probe] {amp_name} {key} {out['longest_chars']}자 입력 3번 학습: OOM {r['oom']}, 최대 메모리 {r['peak_gib']}GiB"
                  + (" (가짜 값)" if r.get("fake") else ""), flush=True)
            if key == "16x1" and h2_probe_choose(mem, CFG["h2_probe_max_gib"]) == (16, 1):
                break
        bs, accum = h2_probe_choose(mem, CFG["h2_probe_max_gib"])
        if (bs, accum) == (8, 2) and mem.get("8x2", {}).get("oom"):
            h2_fail(f"탐침: 8 x 2도 OOM입니다 ({amp_name}).")
        model.load_state_dict(state0)
        batches = make_batches(lengths, bs, True, seed=CFG["seed"] + CFG["deb_stage1_seed_offset"])  # Stage 1 첫 epoch와 같은 순서
        n = CFG["h2_probe_steps"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times, bad = _h2_probe_steps(model, tok, device, ids_list, batches, labels_t, w_t, accum, n, amp_name in fake.get("nonfinite", []))
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else None
        sps = float(np.mean(times[CFG["h2_probe_skip"]:]))
        n_steps = epochs * math.ceil(math.ceil(n_rows / bs) / accum)
        tr = dict(amp=amp_name, memory=list(mem.values()), chosen=f"{bs}x{accum}", batch_size=bs, grad_accum=accum,
                  speed_steps=n, speed_skip=CFG["h2_probe_skip"], s_per_step=round(sps, 4), nonfinite=bad, peak_gib_speed=peak,
                  stage1_steps=n_steps, est_stage1_h=round(sps * n_steps / 3600, 3))
        out["tries"].append(tr)
        print(f"[probe] {amp_name} 고른 설정 {bs} x {accum} | 실제 배치 {n}스텝(앞 {CFG['h2_probe_skip']}스텝 제외) {sps:.3f}초/스텝 | "
              f"비정상 손실 {bad}개 | 최대 메모리 {peak}GiB | Stage 1 {n_steps}스텝 예상 {sps * n_steps / 3600:.2f}시간", flush=True)
        model.load_state_dict(state0)
        model.zero_grad(set_to_none=True)
        if bad == 0:
            break
        if attempt == 0 and CFG["deb_amp"] != "fp32":
            print("[probe] fp16 점검: 비정상 손실이 있어 fp32로 바꿔 탐침을 다시 합니다.", flush=True)
            model.amp_dtype = None
            CFG["deb_amp"] = "fp32"
            continue
        h2_fail(f"탐침: {amp_name}에서도 비정상 손실 {bad}개 (설계 3.3절: 멈추고 S2에 알림)")
    final = out["tries"][-1]
    out.update(chosen=final["chosen"], batch_size=final["batch_size"], grad_accum=final["grad_accum"], deb_amp=CFG["deb_amp"],
               s_per_step=final["s_per_step"], stage1_steps=final["stage1_steps"], est_stage1_h=final["est_stage1_h"])
    CFG["deb_batch_size"], CFG["deb_grad_accum"] = final["batch_size"], final["grad_accum"]
    with open(WORK_DIR / DEB_PROBE_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[probe] 결과 -> {WORK_DIR / DEB_PROBE_FILE}: {final['chosen']}, deb_amp {CFG['deb_amp']}, {final['s_per_step']}초/스텝", flush=True)
    del state0
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def h2_trunc_report(name, texts):
    """T5: deb_max_len(특수 문자 2개 포함)을 넘어 잘리는 지문 비율."""
    n = np.array([len(s) for s in texts])
    cut = int((n > CFG["deb_max_len"] - 2).sum())
    print(f"T5 {name}: {len(n):,}개 중 {CFG['deb_max_len']}자(특수 문자 포함)를 넘어 잘리는 지문 {cut}개 ({cut / max(1, len(n)):.4%}) | "
          f"문자 수 중앙값 {int(np.median(n))}, 99% {int(np.percentile(n, 99))}, 최대 {int(n.max())}", flush=True)
    return cut / max(1, len(n))
''')

# ---------------------------------------------------------------- 22. 실행 셀
sub(22, '''    model, dtok = build_deberta(deb_dir, device)
''', '''    model, dtok = build_deberta(deb_dir, device)
    h2_t0 = time.time()
    h2_trunc_report("train", train.text.values)  # v14-H2 T5
    probe = None
    if (WORK_DIR / DEB_PROBE_FILE).exists():  # v14-H2: 이어 하기·H2s는 같은 폴더의 탐침 결과(배치, fp16/fp32)를 씀
        probe = json.load(open(WORK_DIR / DEB_PROBE_FILE))
        CFG["deb_batch_size"], CFG["deb_grad_accum"], CFG["deb_amp"] = probe["batch_size"], probe["grad_accum"], probe["deb_amp"]
        if CFG["deb_amp"] == "fp32":
            model.amp_dtype = None
        print(f"[probe] 앞 실행의 탐침 결과를 씁니다: {probe['chosen']}, deb_amp {probe['deb_amp']}, {probe['s_per_step']}초/스텝", flush=True)
''')
sub(22, '''                deb_pool, deb_w = deb_stage1_pool()
                if deb_pool is not None:
''', '''                deb_pool, deb_w = deb_stage1_pool()
                if deb_pool is not None:
                    # v14-H2: T3(행 수·라벨별), T5(잘린 비율), 탐침(probe.json), 시간 멈춤 (설계 3.3절·5.4절)
                    _cnt = deb_pool.model.value_counts()
                    print(f"T3 Stage 1 행 {len(deb_pool):,}개 ({CFG['deb_pool_mode']}) | 라벨별 최소 {_cnt.min():,} / 최대 {_cnt.max():,} | "
                          + ", ".join(f"{l} {_cnt.get(l, 0)}" for l in LABELS), flush=True)
                    h2_trunc_report(f"Stage 1 풀({CFG['deb_pool_mode']})", deb_pool.text.values)
                    _ids1 = deb_tokenize(dtok, deb_pool.text.tolist())
                    if probe is None and CFG["h2_probe"]:  # 앞 실행의 probe.json이 있으면 위에서 이미 씀(체크포인트의 스텝 수와 맞추려고)
                        probe = h2_probe(model, dtok, device, _ids1, deb_pool.model.map(L2I).values, deb_w, len(deb_pool),
                                         CFG["deb_stage1_epochs"])
                    del _ids1
                    gc.collect()
                    if probe is not None and CFG["h2_stage1_max_h"] is not None and probe["est_stage1_h"] > CFG["h2_stage1_max_h"]:
                        h2_fail(f"시간 멈춤: 예상 Stage 1 시간 {probe['est_stage1_h']:.2f}시간 > {CFG['h2_stage1_max_h']}시간 "
                                f"({probe['s_per_step']}초/스텝 x {probe['stage1_steps']}스텝)")
                    if CFG["h2_stage1_val"] == "fold0":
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
                    if not finished and (CFG["deb_stage1_ckpt_min"] > 0 or CFG["h2_require_stage1_done"]):
                        h2_fail("CANINE Stage 1이 끝나지 않았습니다" + (f". 체크포인트({DEB_STAGE1_CKPT})에서 이어 하세요."
                                                                     if CFG["deb_stage1_ckpt_min"] > 0 else " (체크포인트 없음)."))''')
sub(22, '''                    if device.type == "cuda":
                        print(f"DeBERTa Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")''',
    '''                    if device.type == "cuda":
                        print(f"CANINE Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")''')
sub(22, '''        s1 = deb_predict(model, dtok, device, train.text.values[holdout_idx])
        print(f"DeBERTa Stage 1 fold 0 BA: {balanced_accuracy_score(y[holdout_idx], s1.argmax(1)):.4f} | {elapsed()}")
        deb_oof, deb_test = deb_cv(model, dtok, device)''', '''        s1 = deb_predict(model, dtok, device, train.text.values[holdout_idx])
        print(f"CANINE Stage 1 fold 0 BA: {balanced_accuracy_score(y[holdout_idx], s1.argmax(1)):.4f} | {elapsed()}")
        h2_t1 = time.time()
        deb_oof, deb_test = deb_cv(model, dtok, device)''')
sub(22, '''    print(f"DeBERTa OOF BA: {balanced_accuracy_score(y, deb_oof.argmax(1)):.4f} "
          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], deb_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
    if device.type == "cuda":
        print(f"DeBERTa 구간 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")''',
    '''    if CFG["deb_fold_subset"] is None:
        print(f"CANINE OOF BA: {balanced_accuracy_score(y, deb_oof.argmax(1)):.4f} "
              f"(fold 0: {balanced_accuracy_score(y[holdout_idx], deb_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
    else:  # v14-H2 P0: 학습한 fold만
        for _k in CFG["deb_fold_subset"]:
            _b = cv_folds[_k][1]
            print(f"CANINE fold {_k} BA ({len(_b)}행): {balanced_accuracy_score(y[_b], deb_oof[_b].argmax(1)):.4f} | {elapsed()}")
    _peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    if device.type == "cuda":
        print(f"CANINE 구간 GPU 메모리 최대 사용량: {_peak:.1f}GB")
    if "h2_t1" in globals():  # v14-H2: 시간 기록 (이 실행분)
        _times = dict(tag=CFG["deb_file_tag"], run=CFG["h2_run"], stage1_and_prep_min=round((h2_t1 - h2_t0) / 60, 2),
                      stage2_min=round((time.time() - h2_t1) / 60, 2), total_min=round((time.time() - h2_t0) / 60, 2),
                      notebook_min=round((time.time() - T0) / 60, 2), gpu_peak_gib=None if _peak is None else round(_peak, 3),
                      batch=[CFG["deb_batch_size"], CFG["deb_grad_accum"]], deb_amp=CFG["deb_amp"], stats=DEB_STATS)
        with open(WORK_DIR / DEB_TIMES_FILE, "w") as f:
            json.dump(_times, f, ensure_ascii=False, indent=1)
        print("시간 기록:", WORK_DIR / DEB_TIMES_FILE, json.dumps({k: v for k, v in _times.items() if k != "stats"}, ensure_ascii=False), flush=True)''')
sub(22, '''else:
    print("DeBERTa를 건너뜁니다. GPU와 DeBERTa 입력(사전학습 모델 또는 ntl_deb_base + 저장 결과)을 확인하세요.")''',
    '''    print(f"== H2 {CFG['h2_run']} DONE ==", elapsed(), flush=True)  # v14-H2 끝 표시 줄
else:
    h2_fail("CANINE을 건너뜁니다. GPU와 CANINE 입력(사전학습 모델 또는 ntl_canine_base + 저장 결과)을 확인하세요.")''')

# ---------------------------------------------------------------- 저장과 diff
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
dst = ROOT / "name_that_llm_v14_H2.ipynb"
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
    for line in difflib.unified_diff(ORIG[i].splitlines(), new.splitlines(), f"v11_H4 cell {i}", f"v14_H2 cell {i}", lineterm="", n=1):
        print(line)
        if line.startswith("+") and not line.startswith("+++"):
            n_add += 1
        elif line.startswith("-") and not line.startswith("---"):
            n_del += 1
print(f"==== diff 끝: 코드 줄 +{n_add} / -{n_del} ====")
