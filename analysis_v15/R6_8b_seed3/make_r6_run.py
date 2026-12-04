"""v15-R6: 학습 노트북(name_that_llm_v12_H6.ipynb) -> Colab 실행 사본 (Stage 2만, GPU 한 장, 프로세스 하나).
v15-R3의 analysis_v15/R3_8b_seed/make_r3_run.py를 복사해 Stage 2 seed(1042 -> 2042)와 이름(R3 -> R6, 태그, 경로)만 바꿨습니다(R3 원본은 그대로).
analysis_v12/H6_qwen8b_lora/make_h6_run.py의 stage2 모드를 복사해 고쳤습니다(원본과 학습 노트북은 그대로).

v12-H6 K2와 같은 것: n-gram 학습과 LoRA 셀 뒤의 모든 셀은 뺍니다. fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold,
  2,699자리)을 노트북에 넣어 그 fold를 씁니다(T1). Stage 1 가중치와 probe.json은 입력에서 읽습니다. stage2_budget_h 2.0.
  NTL_CFG의 batch_size 4 / grad_accum 2는 K2와 같은 값이고, 실제 배치 설정은 probe.json(P2: 1 x 8)이 덮어씁니다.
v15-R6에서 바뀐 것 (모두 "실행 사본 전용" 주석):
- Colab 경로. 베이스는 VM에서 Hugging Face Qwen/Qwen3-8B-Base (revision 고정)로 받고 safetensors 5개의 sha256을 확인합니다(T0).
- 프로세스 두 개(GPU 2장) 대신 한 프로세스가 lora_fold_subset [0, 1, 2, 3, 4]를 차례로 돕니다. full 모델은 만들지 않습니다(lora_test "folds").
- Stage 1 파일 이름은 태그와 관계없이 ntl_lora_v12h6_8b_stage1.pt이고 md5를 확인합니다(T3). probe.json도 md5 확인.
- fold를 학습하기 전에 NTL_STOP_AT까지 NTL_FOLD_MIN_LEFT_MIN(기본 33)분보다 적게 남았으면 멈춥니다("== R6 STOP ==").
  다음 VM에서 같은 사본을 다시 돌리면 실행 폴더에 되돌려 놓은 fold 가중치를 쓰고 남은 fold만 학습합니다(학습 노트북의 이어 하기).
- 실행 셀을 try로 감싸 실패하면 "== R6 FAIL ==", 이어 할 멈춤이면 "== R6 STOP ==". 끝 표시 "== R6 TRAIN DONE <tag> ==".
군:
- S2042: 태그 v15r6_s2042, lora_stage2_seed 2042 (바꾸는 것 하나). 학습 식(train_stage)은 고치지 않습니다.
- REF42: 재현 점검. seed 42로 fold 0을 NTL_R6_MAX_STEPS(108)스텝만 돌리고 원 로그(Kaggle K2)의 값과 비교합니다.
  train_stage의 로그 줄 뒤에 "그 스텝에서 멈춤" 세 줄만 넣습니다(이 군에서만). 가중치·OOF를 저장하지 않습니다.
  끝 표시 "== R6 REF42 OK ==" (같음) / "== R6 REF42 NEAR ==" (가까움) / "== R6 REF42 FAIL ==" (다름, 예외로 멈춤).
CPU 점검 전용 장치(Colab에서는 설정하지 않음): NTL_R6_CPU_CHECK=1이면 베이스를 받지 않고 경로를 건드리지 않으며 8B config assert를 끕니다.
  NTL_R6_CFG_OVER(JSON)로 NTL_CFG를 덮어쓰고, NTL_R6_S1_MD5·NTL_R6_PROBE_MD5·NTL_R6_REF_EXPECT로 기대값을 바꿉니다.

사용: make_r6_run.py <학습 nb> <실행 사본 nb> S2042|REF42
"""
import ast, json, sys
from pathlib import Path

import numpy as np

src, dst, GROUP = sys.argv[1], sys.argv[2], sys.argv[3]
assert GROUP in ("S2042", "REF42"), GROUP
ROOT = Path(__file__).resolve().parents[2]
nb = json.load(open(src, encoding="utf-8"))

HF_REPO, HF_REV = "Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
# out/v15/H3/s2_feas.json의 files(v15-H3에서 받은 파일의 sha256 = HF가 적은 sha256, config·tokenizer md5)에서 옮김
BASE_SHA = {
    "model-00001-of-00005.safetensors": "9983f1b9ef2f60e7c3730d9bc11ada914e6ec630639b5b020a89bd158cd0446b",
    "model-00002-of-00005.safetensors": "9aa12339835bf7a093d3d0b0a0d2d77f8538301cfc7f8e7ec7a585858ebf7a1f",
    "model-00003-of-00005.safetensors": "c7dd5a191c8da555def0714550375b3c0117751add408fcdda0c2a79ac0186bc",
    "model-00004-of-00005.safetensors": "ad8b708792105133e03fe19e2d56c89c709f677f01285f8b3ede8947d59fd9fe",
    "model-00005-of-00005.safetensors": "fbf24915d47ea030bb68ab0b9488f4515a907185baa6dc26837c9c3f2326a550",
}
BASE_MD5 = {"config.json": "182547cc7bded056a3781d6484686f41", "tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd"}
S1_NAME = "ntl_lora_v12h6_8b_stage1.pt"
S1_MD5 = "07c0e300e5f1c48de18001b83bbb1ebe"     # out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1.pt
PROBE_MD5 = "5139f6ab6583592ec85252278bc67b74"  # out/v12/H6/stage1/probe.json (P2: 마이크로 배치 1 x 누적 8)
# 원 로그 out/v12/H6/stage2/h6_stage2_gpu0.log, h6_stage2_gpu1.log (Kaggle T4, seed 42)
REF_HASH = {0: "57470f0cb9dc", 1: "1a382f18d371", 2: "a92fc7f5ff94", 3: "724b5e4d4e8f", 4: "fd058ca6321d"}
REF_EXPECT = {"hash": REF_HASH[0], "grad": 2.710, "loss": {"54": 1.687, "108": 1.476}}
REF_STEPS = 108
_feas = ROOT / "out/v15/H3/s2_feas.json"
if _feas.exists():  # 서버에 기록이 있으면 위 값이 그 기록과 같은지 봄
    _f = json.load(open(_feas))
    assert _f["revision"] == HF_REV
    assert BASE_SHA == {k: v["sha256"] for k, v in _f["files"].items() if k.endswith(".safetensors")}
    assert all(v["sha256"] == v["hf_sha256"] and v["ok"] for k, v in _f["files"].items() if k.endswith(".safetensors"))
    assert all(_f["files"][k]["md5"] == v for k, v in BASE_MD5.items())
_log0 = ROOT / "out/v12/H6/stage2/h6_stage2_gpu0.log"
if _log0.exists():  # 원 로그가 있으면 위 기대값이 로그와 같은지 봄
    _t = _log0.read_text()
    assert f"[stage2-fold0] 첫 epoch 배치 순서 해시: seed 42 {REF_HASH[0]} / 실행 seed 42 {REF_HASH[0]}" in _t
    assert "[stage2-fold0] 첫 갱신 LoRA B grad norm 2.710e+00" in _t
    assert "[stage2-fold0] 54/540 loss 1.687 " in _t and "[stage2-fold0] 108/540 loss 1.476 " in _t

GROUPS = {
    "S2042": dict(lora_file_tag="v15r6_s2042", lora_stage2_seed=2042),
    "REF42": dict(lora_file_tag="v15r6_ref42", lora_stage2_seed=42),
}
BASE = {"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": False,
        "stage2_budget_h": 2.0,  # v12-H6 K2와 같음(안전 장치, fold 하나 약 30분)
        "lora_fold_subset": [0, 1, 2, 3, 4] if GROUP == "S2042" else [0], "lora_test": "folds"}
CFGX = {**BASE, **GROUPS[GROUP]}
TAG = CFGX["lora_file_tag"]


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


CPU_HOOK = ('\nif os.environ.get("NTL_R6_CPU_CHECK") == "1":  # 실행 사본 전용: CPU 점검(작은 가짜 모델)에서만 8B config assert를 끔\n'
            '    def check_backbone_config(mc):\n'
            '        print(f"CPU 점검: 8B config assert 끔 (hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers})")\n')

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
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', f'''# 실행 사본 전용(v15-R6, v12-H6 K2와 같음): fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 아래 2,699자리)을 그대로 씁니다.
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
        assert "def check_backbone_config" in s and "def merge_lora_pieces" in s
        s = rep(s, '''STAGE1_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1.pt"\n''',
                f'STAGE1_FILE = "{S1_NAME}"  # 실행 사본 전용(v15-R6): 태그와 관계없이 v12-H6 Stage 1 가중치를 읽음(다시 쓰지 않음)\n')
        if GROUP == "S2042":
            s = rep(s, '''            model.load_state_dict(stage1_state, strict=False)
            train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                        CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
''', '''            # 실행 사본 전용(v15-R6): fold 하나(약 32분)가 NTL_STOP_AT 안에 끝날 때만 시작합니다. 아니면 멈추고 다음 VM에서 이어 합니다.
            _left_min = (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60
            _need_min = float(os.environ.get("NTL_FOLD_MIN_LEFT_MIN", "33"))
            if _left_min < _need_min:
                raise RuntimeError(f"fold {k}: NTL_STOP_AT까지 {_left_min:.0f}분 < {_need_min:.0f}분. 다음 VM에서 이어 합니다.")
            model.load_state_dict(stage1_state, strict=False)
            _done = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                                CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
            assert _done or os.environ.get("NTL_R6_CPU_CHECK") == "1", (  # 실행 사본 전용. CPU 점검만 시간 예산으로 fold를 끊음
                f"fold {k}: 시간 예산 {CFG['stage2_budget_h']}시간에 닿아 끝까지 돌지 못했습니다(가중치를 저장하지 않음).")
''')
        else:
            s = rep(s, '''            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
''', '''            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
            if 0 < int(os.environ.get("NTL_R6_MAX_STEPS", "0")) <= step:  # 실행 사본 전용(v15-R6 REF42): 재현 점검은 여기서 멈춤
                print(f"[{name}] R6 REF42: {step}/{n_steps} 스텝에서 멈춤(재현 점검)", flush=True)
                model.eval()
                return False
''')
        s = s.rstrip("\n") + "\n" + CPU_HOOK
    elif s.startswith("holdout_idx = cv_folds[0][1]"):
        s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                "if device.type == \"cuda\":\n"
                "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\",\n"
                "          \"| GPU 수\", torch.cuda.device_count())")
        s = rep(s, 'print("LoRA를 건너뜁니다. GPU와 Qwen3 입력을 확인하세요. n-gram만으로 제출 파일을 만듭니다.")',
                'raise RuntimeError("LoRA를 돌리지 못했습니다(GPU 또는 Qwen3 입력 없음).")  # 실행 사본 전용(v15-R6)')
        assert '"""' not in s and "'''" not in s  # 아래에서 줄마다 들여 쓰므로 여러 줄 문자열이 없어야 함
        run_cell = s
        break
    pre.append(s)
assert run_cell is not None and len(pre) == 5, len(pre)

PRELUDE = f'''# Colab 실행 사본 전용(v15-R6 {GROUP}): 경로, 베이스 받기와 sha256 확인(T0), 설정 덮어쓰기. 학습 노트북의 Colab 준비 셀 자리.
import hashlib, json, os, subprocess, time
_CFGX = {CFGX!r}
_CPU = os.environ.get("NTL_R6_CPU_CHECK") == "1"  # CPU 점검(작은 가짜 모델) 전용. Colab에서는 설정하지 않음
if _CPU:
    _CFGX.update(json.loads(os.environ.get("NTL_R6_CFG_OVER", "{{}}")))
    print("CPU 점검: 베이스를 받지 않고 경로를 그대로 둠 | NTL_INPUT", os.environ.get("NTL_INPUT"), "| NTL_WORK", os.environ.get("NTL_WORK"))
else:
    _BASE, _REPO, _REV = "/content/models/Qwen3-8B-Base", {HF_REPO!r}, {HF_REV!r}
    _SHA = {BASE_SHA!r}
    _MD5 = {BASE_MD5!r}
    os.environ["HF_HUB_DISABLE_XET"] = "1"  # v15-H3: Xet 내려받기가 멈춘 적이 있어 끔
    _t = time.time()
    if not os.path.exists(_BASE + "/.r6_sha_ok"):
        from huggingface_hub import snapshot_download
        snapshot_download(_REPO, revision=_REV, local_dir=_BASE)
        print(f"베이스 받음: {{_REPO}} revision {{_REV}} -> {{_BASE}} | {{(time.time() - _t) / 60:.1f}}분", flush=True)
        for _name, _want in _SHA.items():
            _got = subprocess.run(["sha256sum", f"{{_BASE}}/{{_name}}"], capture_output=True, text=True).stdout.split()[0]
            assert _got == _want, f"베이스 파일 {{_name}}의 sha256이 다릅니다: {{_got}} != {{_want}}"
        for _name, _want in _MD5.items():
            _got = hashlib.md5(open(f"{{_BASE}}/{{_name}}", "rb").read()).hexdigest()
            assert _got == _want, f"베이스 파일 {{_name}}의 md5가 다릅니다: {{_got}} != {{_want}}"
        open(_BASE + "/.r6_sha_ok", "w").write(_REV)
    print(f"T0 베이스 {{_REPO}} revision {{open(_BASE + '/.r6_sha_ok').read()}}: safetensors {{len(_SHA)}}개 sha256, config·tokenizer md5 같음 | {{(time.time() - _t) / 60:.1f}}분", flush=True)
    os.makedirs("/content/out/R6", exist_ok=True)
    os.environ.update(NTL_INPUT="/content/data", NTL_BASE_MODEL=_BASE, NTL_WORK="/content/out/R6")
    print("입력:", sorted(os.path.join(d, f) for d, _, fs in os.walk("/content/data") for f in fs))
    print("실행 폴더 /content/out/R6:", sorted(os.listdir("/content/out/R6")))
os.environ["NTL_CFG"] = json.dumps(_CFGX)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("v15-R6 군 {GROUP} | NTL_CFG", os.environ["NTL_CFG"], "| NTL_STOP_AT", os.environ.get("NTL_STOP_AT"))
'''

START = f'''# 실행 사본 전용(v15-R6 {GROUP}): 입력 확인(T3)과 시작 표시 줄
import hashlib
_s1 = find_optional(STAGE1_FILE)
assert _s1 is not None, f"입력에 {{STAGE1_FILE}}가 없습니다."
_pj = find_optional(PROBE_FILE)
assert _pj is not None, "입력에 probe.json이 없습니다(v12-H6 K1 탐침 결과)."
_s1_md5, _pj_md5 = hashlib.md5(open(_s1, "rb").read()).hexdigest(), hashlib.md5(open(_pj, "rb").read()).hexdigest()
_s1_want = os.environ.get("NTL_R6_S1_MD5", {S1_MD5!r}) if os.environ.get("NTL_R6_CPU_CHECK") == "1" else {S1_MD5!r}
_pj_want = os.environ.get("NTL_R6_PROBE_MD5", {PROBE_MD5!r}) if os.environ.get("NTL_R6_CPU_CHECK") == "1" else {PROBE_MD5!r}
print("T3 Stage 1 가중치(입력):", _s1, "md5", _s1_md5, "(기대", _s1_want + ")", "| 탐침 결과:", _pj, "md5", _pj_md5,
      "| 고른 설정", json.load(open(_pj)).get("chosen"))
assert _s1_md5 == _s1_want, f"Stage 1 가중치 md5가 다릅니다: {{_s1_md5}} != {{_s1_want}}"
assert _pj_md5 == _pj_want, f"probe.json md5가 다릅니다: {{_pj_md5}} != {{_pj_want}}"
assert not any(find_optional(f) for f in FOLD_FILES + [FULL_FILE]), "입력에 이 태그의 fold 가중치가 이미 있습니다."
assert CFG["seed"] == 42 and CFG["lora_stage2_seed"] == {CFGX["lora_stage2_seed"]} and CFG["lora_file_tag"] == {TAG!r}, CFG
assert CFG["lora_fold_subset"] == {CFGX["lora_fold_subset"]!r} and CFG["lora_test"] == "folds", CFG
assert (CFG["stage2_epochs"], CFG["stage2_lr"], CFG["head_lr_mult"], CFG["keep_layers"], CFG["max_len"], CFG["echo_input"]) == (2, 5e-5, 5, 18, 384, True), CFG
print("== R6 START ==", CFG["lora_file_tag"], "| stage2 seed", CFG["lora_stage2_seed"], "| CFG seed", CFG["seed"], "| fold", CFG["lora_fold_subset"],
      "| lora_test", CFG["lora_test"], "| 실행 폴더", WORK_DIR.resolve(), "| 이미 있는 fold 가중치",
      [f for f in FOLD_FILES if (WORK_DIR / f).exists()], "| NTL_STOP_AT", os.environ.get("NTL_STOP_AT"), "|", elapsed(), flush=True)
'''

cells = [code_cell(PRELUDE)] + [code_cell(s) for s in pre] + [code_cell(START)]

if GROUP == "S2042":
    body = "".join("    " + l if l.strip() else l for l in run_cell.splitlines(keepends=True))
    cells.append(code_cell(
        "# 실행 사본 전용(v15-R6): 실패·멈춤 표시를 찍기 위해 실행 셀을 try로 감쌌습니다(내용은 학습 노트북의 LoRA 실행 셀과 같음).\n"
        f"try:\n{body}"
        "except BaseException as _e:\n"
        "    _m = f\"{type(_e).__name__}: {_e}\"\n"
        "    print(\"== R6 STOP ==\" if \"이어 합니다\" in _m else \"== R6 FAIL ==\", CFG[\"lora_file_tag\"], \"|\", _m, \"|\", elapsed(), flush=True)\n"
        "    raise\n"))
    cells.append(code_cell(
        "# 실행 사본 전용(v15-R6): fold별 OOF 조각을 합칩니다(v12-H6 K2의 merge_lora_pieces 그대로, test는 fold 평균).\n"
        "try:\n"
        "    lora_oof, lora_test = merge_lora_pieces()\n"
        "    _z = np.load(WORK_DIR / LORA_OOF_FILE)\n"
        "    print(\"OOF 파일:\", WORK_DIR / LORA_OOF_FILE, {k: _z[k].shape for k in _z.files})\n"
        "    _have = {p.name for p in WORK_DIR.iterdir()}\n"
        "    print(\"저장된 가중치:\", sorted(n for n in _have if n.startswith(\"ntl_lora_\" + CFG[\"lora_file_tag\"] + \"_\") and n.endswith(\".pt\")))\n"
        "    assert set(FOLD_FILES) <= _have, sorted(set(FOLD_FILES) - _have)\n"
        "    assert FULL_FILE not in _have and TEST_FULL_FILE not in _have, \"full 모델은 만들지 않습니다.\"\n"
        "    assert _z[\"oof\"].shape == (len(train), K) and np.isfinite(_z[\"oof\"]).all()\n"
        "except BaseException as _e:\n"
        "    print(\"== R6 FAIL ==\", CFG[\"lora_file_tag\"], \"|\", f\"{type(_e).__name__}: {_e}\", \"|\", elapsed(), flush=True)\n"
        "    raise\n"
        "print(f\"== R6 TRAIN DONE {CFG['lora_file_tag']} ==\", elapsed(), flush=True)\n"))
else:
    cells.append(code_cell(f'''# 실행 사본 전용(v15-R6 REF42): Stage 2 fold 0을 seed 42로 {REF_STEPS}스텝만 돌려 원 로그(Kaggle K2, out/v12/H6/stage2/h6_stage2_gpu0.log)와 비교합니다.
# cv_after_stage1의 fold 0과 같은 호출입니다(Stage 1 가중치 -> 탐침 설정 -> train_stage). 가중치·OOF는 저장하지 않습니다.
import contextlib, io, re, sys
_EXPECT = {REF_EXPECT!r}
if os.environ.get("NTL_R6_CPU_CHECK") == "1" and os.environ.get("NTL_R6_REF_EXPECT"):
    _EXPECT = json.loads(os.environ["NTL_R6_REF_EXPECT"])
os.environ.setdefault("NTL_R6_MAX_STEPS", "{REF_STEPS}")


class _Tee(io.TextIOBase):
    def __init__(self, buf, out):
        self.buf, self.out = buf, out

    def write(self, s):
        self.out.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.out.flush()


def r6_ref_compare(txt, expect):
    """train_stage 로그(txt)를 원 로그 값(expect)과 비교해 ("OK" | "NEAR" | "FAIL", 비교 줄)을 돌려줍니다(design 5.2)."""
    h = re.search(r"\\[stage2-fold0\\] 첫 epoch 배치 순서 해시: seed 42 (\\w+) / 실행 seed 42 (\\w+)", txt)
    g = re.search(r"\\[stage2-fold0\\] 첫 갱신 LoRA B grad norm ([\\d.e+-]+)", txt)
    l = {{int(a): float(b) for a, b in re.findall(r"\\[stage2-fold0\\] (\\d+)/540 loss ([\\d.]+)", txt)}}
    if not (h and g and all(int(k) in l for k in expect["loss"])):
        return "FAIL", f"R6 REF42 비교 | 로그 줄을 찾지 못함 (해시 {{bool(h)}}, grad norm {{bool(g)}}, 손실 {{sorted(l)}})"
    hash_ok = h.group(1) == h.group(2) == expect["hash"]
    dg = abs(float(g.group(1)) / expect["grad"] - 1)
    dl = max(abs(l[int(k)] - v) for k, v in expect["loss"].items())
    line = (f"R6 REF42 비교 | 배치 순서 해시 {{h.group(1)}} (원 로그 {{expect['hash']}}) {{'같음' if hash_ok else '다름'}} | "
            f"첫 갱신 grad norm {{float(g.group(1)):.3e}} (원 로그 {{expect['grad']:.3e}}, 차이 {{dg:.2%}}) | "
            + " | ".join(f"{{k}}/540 손실 {{l[int(k)]:.3f}} (원 로그 {{v:.3f}}, 차이 {{l[int(k)] - v:+.3f}})" for k, v in expect["loss"].items())
            + f" | 손실 차이 최대 {{dl:.3f}}")
    if hash_ok and dg <= 0.01 and dl <= 0.005 + 1e-9:
        return "OK", line
    if hash_ok and dg <= 0.10 and dl <= 0.05 + 1e-9:
        return "NEAR", line
    return "FAIL", line


try:
    base_dir = find_base_model()
    device = pick_device()
    run_lora = CFG["use_lora"] and base_dir is not None and (device.type == "cuda" or CFG["force_lora"])
    print(f"device={{device}}, base={{base_dir}}, LoRA 실행={{run_lora}}")
    assert run_lora, "LoRA를 돌리지 못했습니다(GPU 또는 Qwen3 입력 없음)."
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0), "| torch", torch.__version__,
              "| transformers", __import__("transformers").__version__)
    model, tok = build_classifier(base_dir, device)
    load_lora(model, _s1)
    assert apply_probe(find_saved(PROBE_FILE), model)
    _a, _b = cv_folds[0]
    _buf, _out = io.StringIO(), sys.stdout
    with contextlib.redirect_stdout(_Tee(_buf, _out)):
        _done = train_stage(model, tok, device, train.text.values[_a].tolist(), y[_a],
                            CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], "stage2-fold0")
    _txt = _buf.getvalue()
    assert not _done and "R6 REF42:" in _txt, "재현 점검이 정한 스텝에서 멈추지 않았습니다."
    _state, _line = r6_ref_compare(_txt, _EXPECT)
    print(_line, flush=True)
    if _state == "FAIL":
        raise RuntimeError("원 로그와 다름: " + _line)
    print(f"== R6 REF42 {{_state}} ==", "같음(grad norm 차이 <= 1%, 손실 차이 <= 0.005)" if _state == "OK"
          else "가까움(grad norm 차이 <= 10%, 손실 차이 <= 0.05)", elapsed(), flush=True)
except BaseException as _e:
    print("== R6 REF42 FAIL ==", f"{{type(_e).__name__}}: {{_e}}", "|", elapsed(), flush=True)
    raise
'''))

nb["cells"] = cells
for c in cells:
    ast.parse("".join(c["source"]))
    c["outputs"], c["execution_count"] = [], None
nb.setdefault("metadata", {})["ntl_r6"] = {"group": GROUP, "ntl_cfg": CFGX, "work": "/content/out/R6", "base": HF_REPO, "revision": HF_REV,
                                           "stage1_md5": S1_MD5, "probe_md5": PROBE_MD5, "ref_hash": REF_HASH}
Path(dst).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dst, len(cells), "cells | 군", GROUP, "| NTL_CFG", CFGX)
