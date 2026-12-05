"""v15-R6b: 학습 노트북(name_that_llm_v12_H4.ipynb) -> Colab 실행 사본 (4B LoRA Stage 2만, fold 0~4, full 없음).
analysis_v12/H4_lora_seed_avg/colab/make_lora_run.py(v12-H4 s43·s44의 Kaggle 사본을 만든 도구)를 복사해 고쳤습니다(원본과 학습 노트북은 그대로).
Colab 쪽 틀(첫 셀, 시작 셀, try로 감싼 실행 셀, REF 군)은 analysis_v15/R6_8b_seed3/make_r6_run.py의 것을 옮겼습니다.

v12-H4 Kaggle 사본과 같은 것: n-gram 학습과 LoRA 셀 뒤의 모든 셀은 뺍니다. fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold,
  2,699자리)을 노트북에 넣어 그 fold를 씁니다. Stage 1은 하지 않고 입력의 ntl_lora_v9_stage1.pt를 읽습니다.
  NTL_CFG의 batch_size 4 / grad_accum 2 / ngram_train_weights [12.0] / use_deberta false도 같습니다.
v15-R6b에서 바뀐 것 (모두 "실행 사본 전용" 주석):
- lora_stage2_seed 45, lora_file_tag v15r6b_s45 (바꾸는 것 하나와 파일 이름).
- lora_test "folds": train 전체 학습 모델(full)을 만들지 않습니다. full은 원래 fold 5개가 끝난 뒤에 돌므로 fold 학습에는 닿지 않습니다.
- Colab 경로. 베이스는 VM에서 Hugging Face Qwen/Qwen3-4B-Base (revision 고정)로 받고 safetensors 3개의 sha256과
  config·tokenizer의 git blob 해시를 확인합니다(T0). 한 사본이 시드 하나만 돕니다(H4는 43 -> 44 두 번).
- Stage 1 가중치의 md5를 확인합니다(T3).
- fold를 학습하기 전에 NTL_STOP_AT까지 NTL_FOLD_MIN_LEFT_MIN(기본 20)분보다 적게 남았으면 멈춥니다("== R6b STOP ==").
  다음 VM에서 같은 사본을 다시 돌리면 실행 폴더에 되돌려 놓은 fold 가중치를 쓰고 남은 fold만 학습합니다(학습 노트북의 이어 하기).
- 실행 셀을 try로 감싸 실패하면 "== R6b FAIL ==", 이어 할 멈춤이면 "== R6b STOP ==". 끝 표시 "== R6b TRAIN DONE <tag> ==".
군:
- S<seed>: 태그 v15r6b_s<seed>, lora_stage2_seed <seed>. 실제로 돌리는 것은 S45뿐입니다(S43은 diff_check.py가 비교용으로만 만듦).
  학습 식(train_stage)은 고치지 않습니다.
- REF43: 재현 점검. seed 43으로 fold 0을 NTL_R6B_MAX_STEPS(108)스텝만 돌리고 v12-H4 Kaggle 로그의 값과 비교합니다.
  train_stage의 로그 줄 뒤에 "그 스텝에서 멈춤" 네 줄만 넣습니다(이 군에서만). 가중치·OOF를 저장하지 않습니다.
  끝 표시 "== R6b REF43 OK ==" (같음) / "== R6b REF43 NEAR ==" (가까움) / "== R6b REF43 FAIL ==" (다름, 예외로 멈춤).
CPU 점검 전용 장치(Colab에서는 설정하지 않음): NTL_R6B_CPU_CHECK=1이면 베이스를 받지 않고 경로를 건드리지 않습니다.
  NTL_R6B_CFG_OVER(JSON)로 NTL_CFG를 덮어쓰고, NTL_R6B_S1_MD5·NTL_R6B_REF_EXPECT로 기대값을 바꿉니다.

사용: make_r6b_run.py <학습 nb> <실행 사본 nb> S45|REF43
"""
import ast, json, re, sys
from pathlib import Path

import numpy as np

src, dst, GROUP = sys.argv[1], sys.argv[2], sys.argv[3]
assert GROUP == "REF43" or re.fullmatch(r"S\d+", GROUP), GROUP
ROOT = Path(__file__).resolve().parents[2]
nb = json.load(open(src, encoding="utf-8"))

HF_REPO, HF_REV = "Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"
# Hugging Face API(/api/models/Qwen/Qwen3-4B-Base/revision/<rev>?blobs=true, 12-05)가 적은 값. safetensors는 LFS sha256, 나머지는 git blob sha1
BASE_SHA = {
    "model-00001-of-00003.safetensors": "4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241",
    "model-00002-of-00003.safetensors": "f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826",
    "model-00003-of-00003.safetensors": "c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965",
}
BASE_BLOB = {"config.json": "df6b6d9d0d1ce7d1456641adb64a5aefe1c4c9bc", "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
             "tokenizer_config.json": "6a3829ee9491f36113e64df37573be81df0366f5"}
S1_NAME = "ntl_lora_v9_stage1.pt"
S1_MD5 = "8dc7e64718c355674cf5af37126e1fa7"  # out/v9/ntl_lora_v9_stage1.pt (v12-H4 design 3.3)
# 원 로그 analysis_v12/H4_lora_seed_avg/logs/kaggle_train_v1.log (Kaggle T4, torch 2.11.0+cu130, transformers 5.20.2)
REF_HASH42 = {0: "036883cbd234", 1: "cd3d3ad9a86e", 2: "5e75bb32e3ee", 3: "6deceadb1f84", 4: "42c162270d50"}
REF_EXPECT = {"hash42": REF_HASH42[0], "hash": "e9879d16e55b", "loss": {"54": 1.405, "108": 1.258}}
REF_STEPS = 108
_log = ROOT / "analysis_v12/H4_lora_seed_avg/logs/kaggle_train_v1.log"
if _log.exists():  # 원 로그가 있으면 위 기대값이 로그와 같은지 봄
    _t = _log.read_text()
    assert f"[stage2-fold0] 첫 epoch 배치 순서 해시: seed 42 {REF_EXPECT['hash42']} / 실행 seed 43 {REF_EXPECT['hash']}" in _t
    assert "[stage2-fold0] 54/540 loss 1.405 " in _t and "[stage2-fold0] 108/540 loss 1.258 " in _t
    assert all(f"[stage2-fold{k}] 첫 epoch 배치 순서 해시: seed 42 {h} " in _t for k, h in REF_HASH42.items())

SEED = 43 if GROUP == "REF43" else int(GROUP[1:])
TAG = "v15r6b_ref43" if GROUP == "REF43" else f"v15r6b_s{SEED}"
# v12-H4 Kaggle 사본의 NTL_CFG(batch_size, grad_accum, ngram_train_weights, use_deberta, lora_stage2_seed, lora_file_tag)에 lora_test만 더함
BASE = {"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": False}
CFGX = {**BASE, "lora_stage2_seed": SEED, "lora_file_tag": TAG, "lora_test": "folds"}


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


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
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', f'''# 실행 사본 전용(v12-H4, Kaggle): fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 아래 2,699자리)을 그대로 씁니다.
_ref = np.array(list("{ref}"), dtype=int)
assert len(_ref) == len(train)
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _ref).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_ref != k)[0], np.where(_ref == k)[0]) for k in range(CFG["n_folds"])]
print(f"프롬프트 그룹 KFold BA: {{quick_cv(cv_folds):.4f}}")''')
    elif s.startswith("FUNCTION_WORDS = set("):
        s = s.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
        assert "def sample_pool" in s
    elif s.startswith("import torch"):
        assert "def cv_after_stage1" in s and 'STAGE1_FILE = "ntl_lora_v9_stage1.pt"' in s and "lora_file_tag" in s
        if GROUP != "REF43":
            s = rep(s, '''            model.load_state_dict(stage1_state, strict=False)
            train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                        CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
''', '''            # 실행 사본 전용(v15-R6b): fold 하나(약 17분)가 NTL_STOP_AT 안에 끝날 때만 시작합니다. 아니면 멈추고 다음 VM에서 이어 합니다.
            _left_min = (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60
            _need_min = float(os.environ.get("NTL_FOLD_MIN_LEFT_MIN", "20"))
            if _left_min < _need_min:
                raise RuntimeError(f"fold {k}: NTL_STOP_AT까지 {_left_min:.0f}분 < {_need_min:.0f}분. 다음 VM에서 이어 합니다.")
            model.load_state_dict(stage1_state, strict=False)
            train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                        CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
''')
        else:
            s = rep(s, '''            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
''', '''            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
            if 0 < int(os.environ.get("NTL_R6B_MAX_STEPS", "0")) <= step:  # 실행 사본 전용(v15-R6b REF43): 재현 점검은 여기서 멈춤
                print(f"[{name}] R6b REF43: {step}/{n_steps} 스텝에서 멈춤(재현 점검)", flush=True)
                model.eval()
                return "ref_stop"
''')
    elif s.startswith("holdout_idx = cv_folds[0][1]"):
        s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                "if device.type == \"cuda\":\n"
                "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\")")
        s = rep(s, 'print("LoRA를 건너뜁니다. GPU와 Qwen3 입력을 확인하세요. n-gram만으로 제출 파일을 만듭니다.")',
                'raise RuntimeError("LoRA를 돌리지 못했습니다(GPU 또는 Qwen3 입력 없음).")  # 실행 사본 전용(v15-R6b)')
        assert '"""' not in s and "'''" not in s  # 아래에서 줄마다 들여 쓰므로 여러 줄 문자열이 없어야 함
        run_cell = s
        break
    pre.append(s)
assert run_cell is not None and len(pre) == 5, len(pre)

PRELUDE = f'''# Colab 실행 사본 전용(v15-R6b {GROUP}): 경로, 베이스 받기와 해시 확인(T0), 설정 덮어쓰기. 학습 노트북의 Colab 준비 셀 자리.
import hashlib, json, os, subprocess, time
_CFGX = {CFGX!r}
_CPU = os.environ.get("NTL_R6B_CPU_CHECK") == "1"  # CPU 점검(작은 가짜 모델) 전용. Colab에서는 설정하지 않음
if _CPU:
    _CFGX.update(json.loads(os.environ.get("NTL_R6B_CFG_OVER", "{{}}")))
    print("CPU 점검: 베이스를 받지 않고 경로를 그대로 둠 | NTL_INPUT", os.environ.get("NTL_INPUT"), "| NTL_WORK", os.environ.get("NTL_WORK"))
else:
    _BASE, _REPO, _REV = "/content/models/Qwen3-4B-Base", {HF_REPO!r}, {HF_REV!r}
    _SHA = {BASE_SHA!r}
    _BLOB = {BASE_BLOB!r}
    os.environ["HF_HUB_DISABLE_XET"] = "1"  # v15-H3: Xet 내려받기가 멈춘 적이 있어 끔
    _t = time.time()
    if not os.path.exists(_BASE + "/.r6b_sha_ok"):
        from huggingface_hub import snapshot_download
        snapshot_download(_REPO, revision=_REV, local_dir=_BASE)
        print(f"베이스 받음: {{_REPO}} revision {{_REV}} -> {{_BASE}} | {{(time.time() - _t) / 60:.1f}}분", flush=True)
        for _name, _want in _SHA.items():
            _got = subprocess.run(["sha256sum", f"{{_BASE}}/{{_name}}"], capture_output=True, text=True).stdout.split()[0]
            assert _got == _want, f"베이스 파일 {{_name}}의 sha256이 다릅니다: {{_got}} != {{_want}}"
        for _name, _want in _BLOB.items():
            _d = open(f"{{_BASE}}/{{_name}}", "rb").read()
            _got = hashlib.sha1(b"blob %d\\0" % len(_d) + _d).hexdigest()
            assert _got == _want, f"베이스 파일 {{_name}}의 git blob 해시가 다릅니다: {{_got}} != {{_want}}"
        open(_BASE + "/.r6b_sha_ok", "w").write(_REV)
    print(f"T0 베이스 {{_REPO}} revision {{open(_BASE + '/.r6b_sha_ok').read()}}: safetensors {{len(_SHA)}}개 sha256, config·tokenizer git blob 해시 같음 | {{(time.time() - _t) / 60:.1f}}분", flush=True)
    os.makedirs("/content/out/R6b", exist_ok=True)
    os.environ.update(NTL_INPUT="/content/data", NTL_BASE_MODEL=_BASE, NTL_WORK="/content/out/R6b")
    print("입력:", sorted(os.path.join(d, f) for d, _, fs in os.walk("/content/data") for f in fs))
    print("실행 폴더 /content/out/R6b:", sorted(os.listdir("/content/out/R6b")))
os.environ["NTL_CFG"] = json.dumps(_CFGX)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("v15-R6b 군 {GROUP} | NTL_CFG", os.environ["NTL_CFG"], "| NTL_STOP_AT", os.environ.get("NTL_STOP_AT"))
'''

START = f'''# 실행 사본 전용(v15-R6b {GROUP}): 입력 확인(T3)과 시작 표시 줄
import hashlib
_s1 = find_optional(STAGE1_FILE)
assert _s1 is not None, f"입력에 {{STAGE1_FILE}}가 없습니다(Stage 1을 다시 학습하지 않음)."
_s1_md5 = hashlib.md5(open(_s1, "rb").read()).hexdigest()
_s1_want = os.environ.get("NTL_R6B_S1_MD5", {S1_MD5!r}) if os.environ.get("NTL_R6B_CPU_CHECK") == "1" else {S1_MD5!r}
print("T3 Stage 1 가중치(입력):", _s1, "md5", _s1_md5, "(기대", _s1_want + ")")
assert _s1_md5 == _s1_want, f"Stage 1 가중치 md5가 다릅니다: {{_s1_md5}} != {{_s1_want}}"
assert pool is None, "Open Pool이 입력에 있습니다(Stage 1을 하지 않으므로 올리지 않음)."
assert not any(find_optional(f) for f in FOLD_FILES + [FULL_FILE]), "입력에 이 태그의 가중치가 이미 있습니다."
assert CFG["seed"] == 42 and CFG["lora_stage2_seed"] == {SEED} and CFG["lora_file_tag"] == {TAG!r} and CFG["lora_test"] == "folds", CFG
assert (CFG["stage2_epochs"], CFG["stage2_lr"], CFG["head_lr_mult"], CFG["keep_layers"], CFG["max_len"], CFG["echo_input"],
        CFG["lora_r"], CFG["lora_alpha"], CFG["lora_dropout"], CFG["n_folds"]) == (2, 5e-5, 5, 18, 384, True, 16, 32, 0.05, 5), CFG
assert os.environ.get("NTL_R6B_CPU_CHECK") == "1" or (CFG["batch_size"], CFG["grad_accum"], CFG["stage2_budget_h"]) == (4, 2, 1.0), CFG
print("== R6b START ==", CFG["lora_file_tag"], "| stage2 seed", CFG["lora_stage2_seed"], "| CFG seed", CFG["seed"], "| 배치", CFG["batch_size"], "x", CFG["grad_accum"],
      "| lora_test", CFG["lora_test"], "| 실행 폴더", WORK_DIR.resolve(), "| 이미 있는 fold 가중치",
      [f for f in FOLD_FILES if (WORK_DIR / f).exists()], "| NTL_STOP_AT", os.environ.get("NTL_STOP_AT"), "|", elapsed(), flush=True)
'''

cells = [code_cell(PRELUDE)] + [code_cell(s) for s in pre] + [code_cell(START)]

if GROUP != "REF43":
    body = "".join("    " + l if l.strip() else l for l in run_cell.splitlines(keepends=True))
    cells.append(code_cell(
        "# 실행 사본 전용(v15-R6b): 실패·멈춤 표시를 찍기 위해 실행 셀을 try로 감쌌습니다(내용은 학습 노트북의 LoRA 실행 셀과 같음).\n"
        f"try:\n{body}"
        "except BaseException as _e:\n"
        "    _m = f\"{type(_e).__name__}: {_e}\"\n"
        "    print(\"== R6b STOP ==\" if \"이어 합니다\" in _m else \"== R6b FAIL ==\", CFG[\"lora_file_tag\"], \"|\", _m, \"|\", elapsed(), flush=True)\n"
        "    raise\n"))
    cells.append(code_cell(
        "# 실행 사본 전용(v15-R6b): 산출물 확인과 끝 표시\n"
        "try:\n"
        "    _z = np.load(WORK_DIR / LORA_OOF_FILE)\n"
        "    print(\"OOF 파일:\", WORK_DIR / LORA_OOF_FILE, {k: _z[k].shape for k in _z.files})\n"
        "    _have = {p.name for p in WORK_DIR.iterdir()}\n"
        "    print(\"저장된 가중치:\", sorted(n for n in _have if n.startswith(\"ntl_lora_\" + CFG[\"lora_file_tag\"] + \"_\") and n.endswith(\".pt\")))\n"
        "    assert set(FOLD_FILES) <= _have, sorted(set(FOLD_FILES) - _have)\n"
        "    assert FULL_FILE not in _have, \"full 모델은 만들지 않습니다.\"\n"
        "    assert _z[\"oof\"].shape == (len(train), K) and np.isfinite(_z[\"oof\"]).all() and (_z[\"y\"] == y).all()\n"
        "except BaseException as _e:\n"
        "    print(\"== R6b FAIL ==\", CFG[\"lora_file_tag\"], \"|\", f\"{type(_e).__name__}: {_e}\", \"|\", elapsed(), flush=True)\n"
        "    raise\n"
        "print(f\"== R6b TRAIN DONE {CFG['lora_file_tag']} ==\", elapsed(), flush=True)\n"))
else:
    cells.append(code_cell(f'''# 실행 사본 전용(v15-R6b REF43): Stage 2 fold 0을 seed 43으로 {REF_STEPS}스텝만 돌려 v12-H4 Kaggle 로그(kaggle_train_v1.log)와 비교합니다.
# cv_after_stage1의 fold 0과 같은 호출입니다(Stage 1 가중치 -> train_stage). 가중치·OOF는 저장하지 않습니다.
import contextlib, io, re, sys
_EXPECT = {REF_EXPECT!r}
if os.environ.get("NTL_R6B_CPU_CHECK") == "1" and os.environ.get("NTL_R6B_REF_EXPECT"):
    _EXPECT = json.loads(os.environ["NTL_R6B_REF_EXPECT"])
os.environ.setdefault("NTL_R6B_MAX_STEPS", "{REF_STEPS}")


class _Tee(io.TextIOBase):
    def __init__(self, buf, out):
        self.buf, self.out = buf, out

    def write(self, s):
        self.out.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.out.flush()


def r6b_ref_compare(txt, expect):
    """train_stage 로그(txt)를 원 로그 값(expect)과 비교해 ("OK" | "NEAR" | "FAIL", 비교 줄)을 돌려줍니다(design 5.2)."""
    h = re.search(r"\\[stage2-fold0\\] 첫 epoch 배치 순서 해시: seed 42 (\\w+) / 실행 seed 43 (\\w+)", txt)
    l = {{int(a): float(b) for a, b in re.findall(r"\\[stage2-fold0\\] (\\d+)/540 loss ([\\d.]+)", txt)}}
    if not (h and all(int(k) in l for k in expect["loss"])):
        return "FAIL", f"R6b REF43 비교 | 로그 줄을 찾지 못함 (해시 {{bool(h)}}, 손실 {{sorted(l)}})"
    hash_ok = h.group(1) == expect["hash42"] and h.group(2) == expect["hash"]
    dl = max(abs(l[int(k)] - v) for k, v in expect["loss"].items())
    line = (f"R6b REF43 비교 | 배치 순서 해시 seed 42 {{h.group(1)}} / seed 43 {{h.group(2)}} (원 로그 {{expect['hash42']}} / {{expect['hash']}}) {{'같음' if hash_ok else '다름'}} | "
            + " | ".join(f"{{k}}/540 손실 {{l[int(k)]:.3f}} (원 로그 {{v:.3f}}, 차이 {{l[int(k)] - v:+.3f}})" for k, v in expect["loss"].items())
            + f" | 손실 차이 최대 {{dl:.3f}}")
    if hash_ok and dl <= 0.005 + 1e-9:
        return "OK", line
    if hash_ok and dl <= 0.05 + 1e-9:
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
    _a, _b = cv_folds[0]
    _s1ba = balanced_accuracy_score(y[_b], predict_logits(model, tok, device, train.text.values[_b]).argmax(1))
    print(f"stage1 fold 0 BA: {{_s1ba:.4f}} | {{elapsed()}} (원 로그 0.5611)", flush=True)
    _buf, _out = io.StringIO(), sys.stdout
    with contextlib.redirect_stdout(_Tee(_buf, _out)):
        _ret = train_stage(model, tok, device, train.text.values[_a].tolist(), y[_a],
                           CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], "stage2-fold0")
    _txt = _buf.getvalue()
    assert _ret == "ref_stop" and "R6b REF43:" in _txt, "재현 점검이 정한 스텝에서 멈추지 않았습니다."
    _state, _line = r6b_ref_compare(_txt, _EXPECT)
    print(_line, flush=True)
    if _state == "FAIL":
        raise RuntimeError("원 로그와 다름: " + _line)
    print(f"== R6b REF43 {{_state}} ==", "같음(해시 같음, 손실 차이 <= 0.005)" if _state == "OK"
          else "가까움(해시 같음, 손실 차이 <= 0.05)", elapsed(), flush=True)
except BaseException as _e:
    print("== R6b REF43 FAIL ==", f"{{type(_e).__name__}}: {{_e}}", "|", elapsed(), flush=True)
    raise
'''))

nb["cells"] = cells
for c in cells:
    ast.parse("".join(c["source"]))
    c["outputs"], c["execution_count"] = [], None
nb.setdefault("metadata", {})["ntl_r6b"] = {"group": GROUP, "ntl_cfg": CFGX, "work": "/content/out/R6b", "base": HF_REPO, "revision": HF_REV,
                                            "stage1_md5": S1_MD5, "ref_expect": REF_EXPECT}
Path(dst).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dst, len(cells), "cells | 군", GROUP, "| NTL_CFG", CFGX)
