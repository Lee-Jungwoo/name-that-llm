"""name_that_llm_v9.ipynb -> name_that_llm_v12_H4.ipynb (v12-H4: LoRA Stage 2를 시드만 바꿔 다시 학습).

설계: analysis_v12/H4_lora_seed_avg/design.md 3.1·3.2절. 바꾸는 것은 세 가지뿐입니다.
1. CFG 새 키: lora_stage2_seed=42 (Stage 2 배치 순서·dropout 난수), lora_file_tag="v9" (fold·full·OOF 파일 이름).
   CFG["seed"](42)는 fold 분할·np.random·풀 표본을 정하므로 바꾸지 않습니다.
2. train_stage: name이 "stage2"로 시작하면 배치 seed = lora_stage2_seed + epoch, 시작할 때 torch.manual_seed /
   torch.cuda.manual_seed_all(lora_stage2_seed). 첫 epoch 배치 순서 해시를 seed 42와 실행 seed로 각각 출력합니다.
   Stage 1 경로는 그대로(CFG["seed"] + epoch)입니다.
3. 파일 이름: ntl_lora_{lora_file_tag}_fold{k}.pt, _full.pt, _oof.npz. STAGE1_FILE은 ntl_lora_v9_stage1.pt 그대로.
그 밖에 머리말(셀 0)과 4장 설명(셀 17)에 v12-H4 문단을 넣습니다. 끝에 v9 노트북과의 코드 셀 줄 단위 diff를 출력합니다.

사용: .venv/bin/python analysis_v12/H4_lora_seed_avg/make_v12_H4.py
"""
import ast, difflib, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "name_that_llm_v9.ipynb"
DST = ROOT / "name_that_llm_v12_H4.ipynb"
SRC_MD5 = hashlib.md5(SRC.read_bytes()).hexdigest()
print("원본:", SRC.name, "md5", SRC_MD5)
nb = json.load(open(SRC, encoding="utf-8"))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


# 셀 위치가 v9와 같은지 먼저 확인
assert get(0).startswith("> **v9 · ")
assert get(6).startswith("# Colab 전용 준비")
assert get(8).startswith("import gc, glob, json")
assert get(17).startswith("## 4. LoRA 분류기")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
old_code = {i: get(i) for i, c in enumerate(cells) if c["cell_type"] == "code"}

# 0. 머리말 (v9 머리말은 그 아래 인용으로 남김)
put(0, """> **v12-H4 학습 노트북 · v9 + LoRA Stage 2 시드 바꾸기** · 학습 전
>
> v9 노트북에서 LoRA Stage 2의 난수만 새 설정 `lora_stage2_seed`로 정하게 바꾼 학습용 노트북입니다. 기본값(42, 파일 태그 `"v9"`)이면 배치 순서와 파일 이름이 v9와 같습니다. v12-H4는 이 값을 43, 44로 바꿔 Stage 2를 두 번 더 학습하고, 세 시드(42, 43, 44)의 LoRA log 확률 평균을 블렌드에 씁니다(`analysis_v12/H4_lora_seed_avg/design.md`).
>
> - fold 분할을 정하는 `CFG["seed"]`(42)는 바꾸지 않습니다.
> - Stage 1은 다시 학습하지 않고 v9 가중치 `ntl_lora_v9_stage1.pt`를 씁니다.
> - fold·full·OOF 파일 이름은 `ntl_lora_{lora_file_tag}_...`입니다. 실행 때 태그는 `v12h4_s43`, `v12h4_s44`입니다.
> - 노트북을 만든 스크립트는 `analysis_v12/H4_lora_seed_avg/make_v12_H4.py`입니다.

아래는 v9 노트북의 머리말입니다.

""" + get(0))

# 17. 4장 설명: v12-H4 문단
sub(17, "### v9: Stage 1을 Open Pool 전체로\n", """### v12-H4: Stage 2 시드

Stage 2를 시드만 바꿔 다시 학습할 수 있게 했습니다. 바뀌는 것은 Stage 2의 난수 두 가지입니다.

| 설정 | 정하는 것 | 기본값 (= v9) |
|---|---|---|
| `lora_stage2_seed` | Stage 2 배치 순서(`make_batches`의 seed = `lora_stage2_seed + epoch`)와 dropout 난수(Stage 2 호출마다 `torch.manual_seed`) | 42 |
| `lora_file_tag` | fold·full·OOF 파일 이름 `ntl_lora_{tag}_fold{k}.pt`, `_full.pt`, `_oof.npz` | `"v9"` |

- `CFG["seed"]`는 fold 분할, `np.random`, 풀 표본에도 쓰이므로 그대로 둡니다. Stage 1의 배치 순서도 그대로 `CFG["seed"]`를 씁니다.
- v9는 torch 난수를 고정하지 않았습니다. 그래서 기본값으로 돌려도 dropout 난수는 v9와 같지 않습니다.
- Stage 2를 시작할 때마다 첫 epoch 배치 순서의 해시를 `CFG["seed"]`와 실행 seed로 각각 출력합니다. 시드가 실제로 바뀌었는지 로그로 확인하기 위해서입니다.
- Stage 1 가중치 파일 이름은 `ntl_lora_v9_stage1.pt` 그대로입니다.

### v9: Stage 1을 Open Pool 전체로
""")

# 8. CFG 새 키
sub(8, """    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,
""", """    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,
    lora_stage2_seed=42,         # v12-H4: Stage 2 배치 순서(seed + epoch)와 dropout 난수. 42면 배치 순서가 v9와 같음. CFG["seed"](fold 분할)는 그대로
    lora_file_tag="v9",          # v12-H4: fold·full·OOF 파일 이름 ntl_lora_{tag}_*. Stage 1 파일 이름은 v9 그대로
""")

# 18. train_stage: Stage 2 난수
sub(18, """def make_batches(lengths, batch_size, shuffle, seed=0):""", """def batch_order_hash(batches):
    \"\"\"v12-H4: 배치 순서(배치 경계 포함)의 md5 앞 12자리. 시드가 실제로 바뀌었는지 로그로 확인할 때 씁니다.\"\"\"
    import hashlib
    h = hashlib.md5()
    for b in batches:
        h.update(np.asarray(b, dtype=np.int64).tobytes() + b"|")
    return h.hexdigest()[:12]


def make_batches(lengths, batch_size, shuffle, seed=0):""")
sub(18, """    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
""", """    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    batch_seed = CFG["seed"]
    if name.startswith("stage2"):  # v12-H4: Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함
        batch_seed = CFG["lora_stage2_seed"]
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        print(f"[{name}] 첫 epoch 배치 순서 해시: seed {CFG['seed']} "
              f"{batch_order_hash(make_batches(lengths, CFG['batch_size'], True, seed=CFG['seed']))} / 실행 seed {batch_seed} "
              f"{batch_order_hash(make_batches(lengths, CFG['batch_size'], True, seed=batch_seed))}", flush=True)
""")
sub(18, """        batches = make_batches(lengths, CFG["batch_size"], True, seed=CFG["seed"] + epoch)""",
    """        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch)""")

# 18. 파일 이름
sub(18, """FOLD_FILES = [f"ntl_lora_v9_fold{k}.pt" for k in range(CFG["n_folds"])]
FULL_FILE = "ntl_lora_v9_full.pt"
STAGE1_FILE = "ntl_lora_v9_stage1.pt"
STAGE1_CKPT = "ntl_lora_v9_stage1_ckpt.pt"
LORA_OOF_FILE = "ntl_lora_v9_oof.npz"
""", """# v12-H4: fold·full·OOF 파일 이름에 lora_file_tag를 씀(기본 "v9"). Stage 1은 v9 파일 이름 그대로
FOLD_FILES = [f"ntl_lora_{CFG['lora_file_tag']}_fold{k}.pt" for k in range(CFG["n_folds"])]
FULL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_full.pt"
STAGE1_FILE = "ntl_lora_v9_stage1.pt"
STAGE1_CKPT = "ntl_lora_v9_stage1_ckpt.pt"
LORA_OOF_FILE = f"ntl_lora_{CFG['lora_file_tag']}_oof.npz"
""")

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
with open(DST, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
assert hashlib.md5(SRC.read_bytes()).hexdigest() == SRC_MD5, "원본 노트북이 바뀌었습니다."
print("저장:", DST.name, "md5", hashlib.md5(DST.read_bytes()).hexdigest())

# v9와의 코드 셀 diff (설계 3.2절의 1~3만 있어야 함)
print("\n== v9 대비 코드 셀 diff ==")
n_changed = 0
for i, old in old_code.items():
    new = get(i)
    if new == old:
        continue
    n_changed += 1
    print(f"--- 셀 {i}")
    for line in difflib.unified_diff(old.splitlines(), new.splitlines(), "v9", "v12_H4", n=0, lineterm=""):
        print(line)
print(f"바뀐 코드 셀: {n_changed}개 (셀 {[i for i in old_code if get(i) != old_code[i]]})")
