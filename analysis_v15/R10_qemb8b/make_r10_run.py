"""v15-R10: 학습 노트북(name_that_llm_v12_H6.ipynb) -> Colab 실행 사본 (S1 = Stage 1, S2 = Stage 2 fold 0. GPU 한 장, 프로세스 하나).
analysis_v12/H6_qwen8b_lora/make_h6_run.py(stage1·stage2 모드)와 analysis_v15/R3_8b_seed/make_r3_run.py(Colab 한 장)를 복사해 고쳤습니다.
원본 둘과 학습 노트북은 그대로입니다.

바꾸는 것 하나: 백본 Qwen/Qwen3-8B-Base -> Qwen/Qwen3-Embedding-8B (공식 원본, revision 고정, VM에서 받고 sha256 확인).
v12-H6 K1·K2와 같은 것: n-gram 학습과 LoRA 셀 뒤의 모든 셀은 뺍니다. fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold)을 그대로 씁니다.
  표본 풀(라벨당 2,500, seed 42), Stage 1·Stage 2 설정, 풀링·입력(echo, add_special_tokens=False, 오른쪽 패딩)은 학습 노트북 그대로입니다.
  학습 식(train_stage, 손실, 옵티마이저, 스케줄, 배치 만들기)은 고치지 않습니다.
v15-R10에서 다른 것 (모두 "실행 사본 전용" 주석):
- 배치 설정은 v12-H6 탐침이 고른 P2(마이크로 배치 1 x 누적 8, checkpointing 끔)를 NTL_CFG에 고정하고 탐침은 끕니다(lora_mem_probe False).
  이어 하기와 Stage 2가 읽는 probe.json은 v12-H6 K1의 것(md5 확인)을 입력에 둡니다.
- Stage 1 체크포인트 간격 30분(stage1_ckpt_min). 태그 v15r10_qemb8b.
- build_classifier 뒤에 T2b(읽은 trunk 가중치 = safetensors 파일 값)를 더합니다. 학습 코드가 읽기 경고를 끄기 때문입니다.
- S1 시작 셀: T3(Stage 1 표본 md5), T5(토큰 id 해시 = Base 토크나이저로 계산한 기대값, r10_expect.json),
  Stage 1 시간 예산 = NTL_STOP_AT - NTL_S1_MARGIN_MIN(기본 10분)까지. 예산에 닿으면 원 코드가 체크포인트를 저장하고 멈춥니다.
  끝 표시: "== R10 STAGE1 DONE ==" / 이어 할 멈춤 "== R10 STAGE1 STOP ==" / 실패 "== R10 FAIL ==".
- 두 군의 시작 셀: T6(Stage 2 fold 0 배치 순서 해시 = v12-H6 K2 원 로그 57470f0cb9dc). S1에서도 봐서 Stage 1을 돌리기 전에 어긋남을 잡습니다.
- S2 시작 셀: 실행 폴더의 Stage 1 가중치 확인.
  fold 0만(lora_fold_subset [0], lora_test "folds"). 시작 전에 NTL_STOP_AT까지 NTL_FOLD_MIN_LEFT_MIN(기본 36)분보다 적게 남았으면 멈춥니다.
  끝 표시: "== R10 STAGE2 DONE ==" / 이어 할 멈춤 "== R10 STOP ==" / 실패 "== R10 FAIL ==".
CPU 점검 전용 장치(Colab에서는 설정하지 않음): NTL_R10_CPU_CHECK=1이면 베이스를 받지 않고 경로를 건드리지 않으며 8B config assert를 끕니다.
  NTL_R10_CFG_OVER(JSON)로 NTL_CFG를 덮어쓰고, NTL_R10_EXPECT(JSON)·NTL_R10_FOLD0_HASH로 기대값을 바꿉니다.

사용: make_r10_run.py <학습 nb> <실행 사본 nb> S1|S2
"""
import ast, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r10lib as L

src, dst, GROUP = sys.argv[1], sys.argv[2], sys.argv[3]
assert GROUP in ("S1", "S2"), GROUP
ROOT = HERE.parents[1]
nb = json.load(open(src, encoding="utf-8"))
TAG = L.TAG
EXPECT = json.load(open(HERE / "r10_expect.json"))  # prep_r10.py가 만든 기대값(Base 토크나이저로 계산)
EXPECT = {k: EXPECT[k] for k in ("n_rows", "rows_md5", "tok_hash_stage1", "tok_hash_train", "max_len_echo_stage1")}
assert EXPECT["n_rows"] == 44984 and EXPECT["max_len_echo_stage1"] == 769, EXPECT

_log0 = ROOT / "out/v12/H6/stage2/h6_stage2_gpu0.log"
if _log0.exists():  # 원 로그가 있으면 T6 기대값이 로그와 같은지 봄
    assert f"[stage2-fold0] 첫 epoch 배치 순서 해시: seed 42 {L.REF_FOLD0_HASH} / 실행 seed 42 {L.REF_FOLD0_HASH}" in _log0.read_text()
_pj = ROOT / "out/v12/H6/stage1/probe.json"
if _pj.exists():
    _p = json.load(open(_pj))
    assert (_p["chosen"], _p["batch_size"], _p["grad_accum"], _p["lora_grad_ckpt"]) == ("P2", 1, 8, False), _p

BASE = {"batch_size": 1, "grad_accum": 8, "lora_grad_ckpt": False, "lora_mem_probe": False,  # v12-H6 탐침이 고른 P2를 고정
        "ngram_train_weights": [12.0], "use_deberta": False, "lora_file_tag": TAG, "stage1_ckpt_min": 30, "lora_test": "folds"}
GROUPS = {"S1": dict(lora_fold_subset=[]),                       # Stage 1만 (v12-H6 K1과 같음)
          "S2": dict(lora_fold_subset=[0], stage2_budget_h=2.0)}  # Stage 2 fold 0만. 2.0은 v12-H6 K2와 같은 안전 장치(fold 하나 약 30분)
CFGX = {**BASE, **GROUPS[GROUP]}


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


HOOK = L.TOK_HASH_SRC + '''

def r10_check_weights(model, base_dir):
    """실행 사본 전용(v15-R10) T2b: 읽은 trunk 가중치가 safetensors 파일 값과 같은지 봅니다.
    학습 코드가 transformers 읽기 경고를 끄므로, 키 이름이 안 맞아 무작위 초기화로 넘어가는 일을 여기서 막습니다."""
    from safetensors import safe_open
    files = sorted(glob.glob(os.path.join(str(base_dir), "*.safetensors")))
    assert files, f"{base_dir}에 safetensors 파일이 없습니다."
    where = {}
    for f in files:
        with safe_open(f, framework="pt") as sf:
            for k in sf.keys():
                where[k] = f
    hit = {}
    for n, p in model.trunk.named_parameters():
        if n.endswith(".A.weight") or n.endswith(".B.weight"):
            continue  # LoRA (새로 만든 것)
        k = n.replace(".base.weight", ".weight")
        hit[n] = next((c for c in (k, "model." + k) if c in where), None)
    missing = [n for n, h in hit.items() if h is None]
    assert not missing, f"T2b: 파일에 없는 trunk 파라미터 {len(missing)}개 (예 {missing[:5]}). 무작위 초기화된 가중치입니다."
    keep = len(model.trunk.layers)
    want = (["embed_tokens.weight"]
            + [f"layers.0.{s}" for s in ("self_attn.q_proj.base.weight", "mlp.gate_proj.weight", "input_layernorm.weight")]
            + [f"layers.{keep // 2}.self_attn.v_proj.base.weight"]
            + [f"layers.{keep - 1}.{s}" for s in ("self_attn.o_proj.base.weight", "mlp.down_proj.weight", "post_attention_layernorm.weight")])
    params = dict(model.trunk.named_parameters())
    assert all(n in hit for n in want), [n for n in want if n not in hit]
    bad = []
    for n in want:
        with safe_open(where[hit[n]], framework="pt") as sf:
            ref = sf.get_tensor(hit[n])
        got = params[n].detach().cpu()
        if got.shape != ref.shape or not torch.equal(got, ref.to(got.dtype)):
            bad.append(n)
        del ref, got
    n_prefix = sum(h.startswith("model.") for h in hit.values())
    n_layers_file = 1 + max(int(k.split("layers.")[1].split(".")[0]) for k in where if "layers." in k)
    print(f"T2b 읽은 가중치: trunk 파라미터 {len(hit)}개 이름이 모두 파일에 있음 (파일 {len(files)}개, 키 {len(where)}개, 층 {n_layers_file}개, "
          f"'model.' 접두 {n_prefix}개) | 표본 {len(want)}개 값 비교: 다름 {len(bad)}개 {bad} | dtype {params[want[0]].dtype}", flush=True)
    assert not bad, f"T2b: 읽은 값이 파일과 다른 텐서 {bad}"


_r10_build_classifier = build_classifier


def build_classifier(base_dir, device):  # 실행 사본 전용(v15-R10): 원 함수 뒤에 T2b만 더함
    model, tok = _r10_build_classifier(base_dir, device)
    r10_check_weights(model, base_dir)
    return model, tok


if os.environ.get("NTL_R10_CPU_CHECK") == "1":  # 실행 사본 전용: CPU 점검(작은 가짜 모델)에서만 8B config assert를 끔
    def check_backbone_config(mc):
        print(f"CPU 점검: 8B config assert 끔 (hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers})")
'''

pre, run_cell = [], None  # pre: LoRA 실행 셀 앞의 코드 셀들
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] != "code":
        continue
    if "drive.mount" in s or s.startswith("plt.rcParams.update") or s.startswith("# Colab 전용 준비"):
        continue
    if s.startswith("cv_folds = list("):
        z = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
        ref = "".join(map(str, z["fold"].astype(int)))
        assert len(ref) == 2699 and set(ref) == set("01234")
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', f'''# 실행 사본 전용(v15-R10, v12-H6 K1·K2와 같음): fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 아래 2,699자리)을 그대로 씁니다.
_ref = np.array(list("{ref}"), dtype=int)
assert len(_ref) == len(train)
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _ref).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_ref != k)[0], np.where(_ref == k)[0]) for k in range(CFG["n_folds"])]
print("T1 fold별 검증 행:", [len(b) for _, b in cv_folds])
print(f"프롬프트 그룹 KFold BA: {{quick_cv(cv_folds):.4f}}")''')
    elif s.startswith("FUNCTION_WORDS = set("):
        s = s.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
        assert "def sample_pool" in s
    elif s.startswith("import torch"):
        assert "def check_backbone_config" in s and "def run_stage1" in s and "def cv_after_stage1" in s
        if GROUP == "S2":
            s = rep(s, '''            model.load_state_dict(stage1_state, strict=False)
            train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                        CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
''', '''            # 실행 사본 전용(v15-R10): fold 하나(약 32분)가 NTL_STOP_AT 안에 끝날 때만 시작합니다. 아니면 멈추고 다음 VM에서 이어 합니다.
            _left_min = (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60
            _need_min = float(os.environ.get("NTL_FOLD_MIN_LEFT_MIN", "36"))
            if _left_min < _need_min:
                raise RuntimeError(f"fold {k}: NTL_STOP_AT까지 {_left_min:.0f}분 < {_need_min:.0f}분. 다음 VM에서 이어 합니다.")
            model.load_state_dict(stage1_state, strict=False)
            _done = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                                CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
            assert _done or os.environ.get("NTL_R10_CPU_CHECK") == "1", (  # 실행 사본 전용. CPU 점검만 시간 예산으로 fold를 끊음
                f"fold {k}: 시간 예산 {CFG['stage2_budget_h']}시간에 닿아 끝까지 돌지 못했습니다(가중치를 저장하지 않음).")
''')
        s = s.rstrip("\n") + "\n" + HOOK
    elif s.startswith("holdout_idx = cv_folds[0][1]"):
        s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                "if device.type == \"cuda\":\n"
                "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\",\n"
                "          \"| GPU 수\", torch.cuda.device_count())")
        s = rep(s, 'print("LoRA를 건너뜁니다. GPU와 Qwen3 입력을 확인하세요. n-gram만으로 제출 파일을 만듭니다.")',
                'raise RuntimeError("LoRA를 돌리지 못했습니다(GPU 또는 Qwen3 입력 없음).")  # 실행 사본 전용(v15-R10)')
        assert '"""' not in s and "'''" not in s  # 아래에서 줄마다 들여 쓰므로 여러 줄 문자열이 없어야 함
        run_cell = s
        break
    pre.append(s)
assert run_cell is not None and len(pre) == 5, len(pre)

PRELUDE = f'''# Colab 실행 사본 전용(v15-R10 {GROUP}): 경로, 베이스 받기와 sha256 확인(T0), 설정 덮어쓰기. 학습 노트북의 Colab 준비 셀 자리.
import hashlib, json, os, subprocess, time
_CFGX = {CFGX!r}
_CPU = os.environ.get("NTL_R10_CPU_CHECK") == "1"  # CPU 점검(작은 가짜 모델) 전용. Colab에서는 설정하지 않음
if _CPU:
    _CFGX.update(json.loads(os.environ.get("NTL_R10_CFG_OVER", "{{}}")))
    print("CPU 점검: 베이스를 받지 않고 경로를 그대로 둠 | NTL_INPUT", os.environ.get("NTL_INPUT"), "| NTL_WORK", os.environ.get("NTL_WORK"))
else:
    _BASE, _REPO, _REV = "/content/models/Qwen3-Embedding-8B", {L.HF_REPO!r}, {L.HF_REV!r}
    _SHA = {L.BASE_SHA!r}
    _MD5 = {L.BASE_MD5!r}
    os.environ["HF_HUB_DISABLE_XET"] = "1"  # v15-H3: Xet 내려받기가 멈춘 적이 있어 끔
    _t = time.time()
    if not os.path.exists(_BASE + "/.r10_sha_ok"):
        from huggingface_hub import snapshot_download
        snapshot_download(_REPO, revision=_REV, local_dir=_BASE)
        print(f"베이스 받음: {{_REPO}} revision {{_REV}} -> {{_BASE}} | {{(time.time() - _t) / 60:.1f}}분", flush=True)
        for _name, _want in _SHA.items():
            _got = subprocess.run(["sha256sum", f"{{_BASE}}/{{_name}}"], capture_output=True, text=True).stdout.split()[0]
            assert _got == _want, f"베이스 파일 {{_name}}의 sha256이 다릅니다: {{_got}} != {{_want}}"
        for _name, _want in _MD5.items():
            _got = hashlib.md5(open(f"{{_BASE}}/{{_name}}", "rb").read()).hexdigest()
            assert _got == _want, f"베이스 파일 {{_name}}의 md5가 다릅니다: {{_got}} != {{_want}}"
        open(_BASE + "/.r10_sha_ok", "w").write(_REV)
    print(f"T0 베이스 {{_REPO}} revision {{open(_BASE + '/.r10_sha_ok').read()}}: safetensors {{len(_SHA)}}개 sha256, config·tokenizer md5 같음 | {{(time.time() - _t) / 60:.1f}}분", flush=True)
    os.makedirs("/content/out/R10", exist_ok=True)
    os.environ.update(NTL_INPUT="/content/data", NTL_BASE_MODEL=_BASE, NTL_WORK="/content/out/R10")
    print("입력:", sorted(os.path.join(d, f) for d, _, fs in os.walk("/content/data") for f in fs))
    print("실행 폴더 /content/out/R10:", sorted(os.listdir("/content/out/R10")))
os.environ["NTL_CFG"] = json.dumps(_CFGX)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("v15-R10 군 {GROUP} | NTL_CFG", os.environ["NTL_CFG"], "| NTL_STOP_AT", os.environ.get("NTL_STOP_AT"))
'''

COMMON_START = f'''import hashlib
_CPU = os.environ.get("NTL_R10_CPU_CHECK") == "1"
_pj = find_optional(PROBE_FILE)
assert _pj is not None, "입력에 probe.json이 없습니다(v12-H6 K1 탐침 결과)."
_pj_md5, _pd = hashlib.md5(open(_pj, "rb").read()).hexdigest(), json.load(open(_pj))
assert _pj_md5 == {L.PROBE_MD5!r}, f"probe.json md5가 다릅니다: {{_pj_md5}}"
assert (_pd["chosen"], _pd["batch_size"], _pd["grad_accum"], _pd["lora_grad_ckpt"]) == ("P2", 1, 8, False), _pd
assert (CFG["batch_size"], CFG["grad_accum"], CFG["lora_grad_ckpt"], CFG["lora_mem_probe"]) == (1, 8, False, False), CFG
assert CFG["seed"] == 42 and CFG["lora_stage2_seed"] == 42 and CFG["lora_file_tag"] == {TAG!r}, CFG
assert (CFG["keep_layers"], CFG["depths"], CFG["lora_r"], CFG["lora_alpha"], CFG["lora_dropout"], CFG["max_len"], CFG["echo_input"], CFG["head_lr_mult"]) == (
    18, [2, 4, 6, 9, 12, 15, 18], 16, 32, 0.05, 384, True, 5), CFG
assert (CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage2_epochs"], CFG["stage2_lr"], CFG["lora_pool_mode"], CFG["lora_pool_balance"],
        CFG["lora_drop_train_prompt_ids"]) == (1, 2e-4, 2, 5e-5, "sample", True, True), CFG
assert not any(find_optional(f) for f in FOLD_FILES + [FULL_FILE, STAGE1_FILE]), "입력에 이 태그의 가중치가 이미 있습니다."
_EXPECT = {EXPECT!r}
if _CPU and os.environ.get("NTL_R10_EXPECT"):
    _EXPECT = json.loads(os.environ["NTL_R10_EXPECT"])
from transformers import AutoTokenizer
_tok = AutoTokenizer.from_pretrained(find_base_model(), padding_side="right")  # build_classifier와 같은 호출
if _tok.pad_token is None:
    _tok.pad_token = _tok.eos_token
print("토크나이저:", type(_tok).__name__, "| pad", _tok.pad_token, _tok.pad_token_id, "| eos", _tok.eos_token, _tok.eos_token_id, "| padding_side", _tok.padding_side,
      "| 특수 토큰 없이 'hello world':", _tok("hello world", add_special_tokens=False)["input_ids"], "| echo 구분자:", _tok(ECHO_SEP, add_special_tokens=False)["input_ids"])
_ids, _st = tokenize_all(_tok, train.text.tolist())
_h = r10_tok_hash(_ids, _st)
print(f"T5 train {{len(_ids):,}}행 토큰 id 해시 {{_h}} (기대 {{_EXPECT['tok_hash_train']}}, Base 토크나이저로 계산) | echo 뒤 최대 {{max(map(len, _ids))}}토큰", flush=True)
assert _h == _EXPECT["tok_hash_train"], "T5: train의 토큰 id가 Base 판과 다릅니다."
# T6은 S1에서도 봅니다(Stage 1 약 5.4시간을 쓰기 전에 Stage 2 입력이 Base 판과 같은지 확인)
_a0 = cv_folds[0][0]
_ids0, _ = tokenize_all(_tok, train.text.values[_a0].tolist())
_h0 = batch_order_hash(make_batches(np.array([len(s) for s in _ids0]), 1, True, seed=42))
_h0_want = os.environ.get("NTL_R10_FOLD0_HASH", {L.REF_FOLD0_HASH!r}) if _CPU else {L.REF_FOLD0_HASH!r}
print(f"T6 Stage 2 fold 0 첫 epoch 배치 순서 해시(seed 42, 마이크로 배치 1) {{_h0}} (기대 {{_h0_want}}: v12-H6 K2 원 로그) | 학습 행 {{len(_a0):,}}", flush=True)
assert _h0 == _h0_want, "T6: Stage 2 fold 0 배치 순서가 v12-H6 K2와 다릅니다."
'''

START_S1 = f'''# 실행 사본 전용(v15-R10 S1): 입력 확인(T3 Stage 1 표본, T5 토큰 id, T6 배치 순서 해시), Stage 1 시간 예산, 시작 표시 줄
''' + COMMON_START + f'''assert CFG["lora_fold_subset"] == [] and (_CPU or CFG["lora_pool_per_label"] == 2500), CFG
assert pool is not None, "입력에 Open Pool(ntl_open_pool.parquet)이 없습니다."
_lp, _ = lora_stage1_pool()
_rows = r10_rows_md5(_lp.text.tolist())
print(f"T3 Stage 1 표본 {{len(_lp):,}}행, 지문 md5 목록의 md5 {{_rows}} (기대 {{_EXPECT['n_rows']:,}}행 {{_EXPECT['rows_md5']}}, v12-H6 K1 stage1_rows.npz와 같은 표본)", flush=True)
assert (len(_lp), _rows) == (_EXPECT["n_rows"], _EXPECT["rows_md5"]), "T3: Stage 1 표본이 v12-H6 K1과 다릅니다."
_ids, _st = tokenize_all(_tok, _lp.text.tolist())
_h = r10_tok_hash(_ids, _st)
print(f"T5 Stage 1 표본 토큰 id 해시 {{_h}} (기대 {{_EXPECT['tok_hash_stage1']}}) | echo 뒤 최대 {{max(map(len, _ids))}}토큰 (기대 {{_EXPECT['max_len_echo_stage1']}})", flush=True)
assert _h == _EXPECT["tok_hash_stage1"], "T5: Stage 1 표본의 토큰 id가 Base 판과 다릅니다."
_n_steps = stage1_n_steps(len(_lp), CFG["batch_size"], CFG["grad_accum"])
del _lp, _ids, _st
if (WORK_DIR / STAGE1_CKPT).exists():
    _c = torch.load(WORK_DIR / STAGE1_CKPT, map_location="cpu", weights_only=False)
    print(f"이어 할 체크포인트: {{_c['step']}}/{{_c['n_steps']}} 스텝, 마이크로 배치 {{_c.get('batch_size')}} x 누적 {{_c.get('grad_accum')}}, loss {{_c['running']:.3f}}")
    assert _c["n_steps"] == _n_steps and (_c.get("batch_size"), _c.get("grad_accum")) == (1, 8), (_c["n_steps"], _n_steps)
    del _c
if os.environ.get("NTL_STOP_AT"):  # Stage 1 시간 예산: VM 멈춤 시각 - 여유(체크포인트 저장·서버로 받기)까지. 닿으면 원 코드가 체크포인트를 저장하고 멈춤
    _budget_h = (float(os.environ["NTL_STOP_AT"]) - time.time()) / 3600 - float(os.environ.get("NTL_S1_MARGIN_MIN", "10")) / 60
    if _budget_h <= 0:
        print("== R10 STAGE1 STOP ==", "NTL_STOP_AT까지 남은 시간이 여유보다 적어 시작하지 않습니다.", elapsed(), flush=True)
        raise RuntimeError("Stage 1: NTL_STOP_AT까지 남은 시간이 모자랍니다. 다음 VM에서 이어 합니다.")
    CFG["stage1_budget_h"] = _budget_h
print("== R10 STAGE1 START ==", CFG["lora_file_tag"], "| Stage 1", _n_steps, "스텝 | 실행 폴더", WORK_DIR.resolve(), "| 이미 있는 파일",
      sorted(p.name for p in WORK_DIR.iterdir() if p.name.startswith("ntl_lora_")), "| stage1_budget_h", round(CFG["stage1_budget_h"], 3),
      "| stage1_ckpt_min", CFG["stage1_ckpt_min"], "| NTL_STOP_AT", os.environ.get("NTL_STOP_AT"), "|", elapsed(), flush=True)
'''

START_S2 = f'''# 실행 사본 전용(v15-R10 S2): 입력 확인(Stage 1 가중치, T5 토큰 id, T6 배치 순서 해시)과 시작 표시 줄
''' + COMMON_START + f'''assert CFG["lora_fold_subset"] == [0] and CFG["lora_test"] == "folds", CFG
_s1 = WORK_DIR / STAGE1_FILE
assert _s1.exists(), f"실행 폴더에 {{STAGE1_FILE}}가 없습니다(Stage 1이 끝나지 않음)."
_c = torch.load(_s1, map_location="cpu", weights_only=True)["cfg"]
print("Stage 1 가중치:", _s1, "md5", hashlib.md5(open(_s1, "rb").read()).hexdigest(), "| cfg 태그", _c["lora_file_tag"], "| 배치", _c["batch_size"], "x", _c["grad_accum"],
      "| 표본", _c["lora_pool_mode"], _c["lora_pool_per_label"])
assert (_c["lora_file_tag"], _c["batch_size"], _c["grad_accum"], _c["lora_pool_mode"], _c["echo_input"]) == ({TAG!r}, 1, 8, "sample", True), _c
print("== R10 STAGE2 START ==", CFG["lora_file_tag"], "| stage2 seed", CFG["lora_stage2_seed"], "| fold", CFG["lora_fold_subset"], "| 실행 폴더", WORK_DIR.resolve(),
      "| 이미 있는 fold 가중치", [f for f in FOLD_FILES if (WORK_DIR / f).exists()], "| NTL_STOP_AT", os.environ.get("NTL_STOP_AT"), "|", elapsed(), flush=True)
'''

cells = [code_cell(PRELUDE)] + [code_cell(s) for s in pre] + [code_cell(START_S1 if GROUP == "S1" else START_S2)]
body = "".join("    " + l if l.strip() else l for l in run_cell.splitlines(keepends=True))
cells.append(code_cell(
    "# 실행 사본 전용(v15-R10): 실패·멈춤 표시를 찍기 위해 실행 셀을 try로 감쌌습니다(내용은 학습 노트북의 LoRA 실행 셀과 같음).\n"
    f"try:\n{body}"
    "except BaseException as _e:\n"
    "    _m = f\"{type(_e).__name__}: {_e}\"\n"
    "    print(\"== R10 STOP ==\" if \"이어 합니다\" in _m else \"== R10 FAIL ==\", CFG[\"lora_file_tag\"], \"|\", _m, \"|\", elapsed(), flush=True)\n"
    "    raise\n"))
if GROUP == "S1":
    cells.append(code_cell(
        "# 실행 사본 전용(v15-R10 S1): Stage 1 검증 점과 끝 표시 줄 (v12-H6 K1의 끝 셀과 같은 판단)\n"
        "_val = [json.loads(l) for l in open(WORK_DIR / STAGE1_VAL_FILE)] if (WORK_DIR / STAGE1_VAL_FILE).exists() else []\n"
        "print(\"Stage 1 검증 점(fold 0):\", [(d[\"step\"], round(d[\"val_loss\"], 4), round(d[\"val_ba\"], 4)) for d in _val])\n"
        "print(\"실행 폴더 파일:\", sorted((p.name, p.stat().st_size) for p in WORK_DIR.iterdir() if p.is_file()))\n"
        "if (WORK_DIR / STAGE1_FILE).exists():\n"
        "    print(\"== R10 STAGE1 DONE ==\", STAGE1_FILE, \"md5\", hashlib.md5(open(WORK_DIR / STAGE1_FILE, \"rb\").read()).hexdigest(), elapsed(), flush=True)\n"
        "elif (WORK_DIR / STAGE1_CKPT).exists():\n"
        "    _c = torch.load(WORK_DIR / STAGE1_CKPT, map_location=\"cpu\", weights_only=False)\n"
        "    print(\"== R10 STAGE1 STOP ==\", f\"체크포인트 {_c['step']}/{_c['n_steps']} 스텝에서 멈춤. 다음 VM에서 이어 합니다.\", elapsed(), flush=True)\n"
        "else:\n"
        "    print(\"== R10 FAIL ==\", \"Stage 1 가중치도 체크포인트도 없음\", elapsed(), flush=True)\n"
        "    raise RuntimeError(\"Stage 1 가중치도 체크포인트도 없습니다.\")\n"))
else:
    cells.append(code_cell(
        "# 실행 사본 전용(v15-R10 S2): fold 0 조각 확인과 끝 표시 줄 (fold 1~4·full은 만들지 않으므로 합치지 않음)\n"
        "try:\n"
        "    _z = np.load(WORK_DIR / OOF_PIECE_FILES[0])\n"
        "    _b0 = cv_folds[0][1]\n"
        "    assert _z[\"oof\"].shape == (len(_b0), K) and np.isfinite(_z[\"oof\"]).all() and (_z[\"idx\"] == _b0).all() and (_z[\"y\"] == y[_b0]).all()\n"
        "    assert (_z[\"ids\"] == train.id.astype(str).values[_b0]).all() and (WORK_DIR / FOLD_FILES[0]).exists()\n"
        "    _have = sorted(p.name for p in WORK_DIR.iterdir() if p.name.startswith(\"ntl_lora_\"))\n"
        "    assert not any((WORK_DIR / f).exists() for f in FOLD_FILES[1:] + [FULL_FILE, TEST_FULL_FILE, LORA_OOF_FILE]), _have\n"
        "    print(\"조각:\", WORK_DIR / OOF_PIECE_FILES[0], {k: _z[k].shape for k in _z.files}, \"| 실행 폴더\", _have)\n"
        "    print(f\"R10 fold 0 Stage 2 단독 BA {balanced_accuracy_score(_z['y'], _z['oof'].argmax(1)):.4f} (540행, 조각에서 다시 계산)\", flush=True)\n"
        "except BaseException as _e:\n"
        "    print(\"== R10 FAIL ==\", CFG[\"lora_file_tag\"], \"|\", f\"{type(_e).__name__}: {_e}\", \"|\", elapsed(), flush=True)\n"
        "    raise\n"
        "print(\"== R10 STAGE2 DONE ==\", CFG[\"lora_file_tag\"], elapsed(), flush=True)\n"))

nb["cells"] = cells
for c in cells:
    ast.parse("".join(c["source"]))
    c["outputs"], c["execution_count"] = [], None
nb.setdefault("metadata", {})["ntl_r10"] = {"group": GROUP, "ntl_cfg": CFGX, "work": "/content/out/R10", "base": L.HF_REPO, "revision": L.HF_REV,
                                            "expect": EXPECT, "probe_md5": L.PROBE_MD5, "ref_fold0_hash": L.REF_FOLD0_HASH}
Path(dst).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dst, len(cells), "cells | 군", GROUP, "| NTL_CFG", CFGX)
