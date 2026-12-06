"""v16-H2: Kaggle 커널 폴더(노트북 + kernel-metadata.json)를 만듭니다 (design.md 6장).
노트북 셀 하나 = 행 id 목록(h2_rows.py) + h2_measure.py 원문. 학습·제출 없음.
사용: make_h2_kernel.py <출력 폴더>  (예: analysis_v16/H2_14b_infer_t4/kernel)
      make_h2_kernel.py --cell <파일>  (CPU smoke용: 같은 셀 원문만 씀)
      make_h2_kernel.py <출력 폴더> --script --slug ntl-v16k1-probe-h2b  (2차, design.md 10.4)
2차(design.md 10.3): 셀에 H11 tokenizer_config.json 원문과, 서버에서 H11 토크나이저 파일로 만든 fold 0 앞 200행의 행별 id md5를 넣습니다.
transformers가 필요하므로 smoke venv python으로 돌립니다.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from h2_rows import pick_rows  # noqa: E402

OWNER = "blkbeansoymilk"
SLUG = "ntl-v16h2-14b-t4"  # 옛 슬러그 ntl-v16h2-14b-infer는 지우고 다시 만들어도 QUEUED에 머묾(같은 메타 탐침은 즉시 RUNNING) → 새 슬러그
DATASETS = [f"{OWNER}/ntl-v15-h3k-weights"]  # bitsandbytes 0.50.2 PyPI wheel만 씀
MODELS = ["qwen-lm/qwen-3/Transformers/14b-base/1"]
for src in DATASETS:
    assert src.startswith(OWNER + "/"), src  # 우리 계정 것만 (사용자 결정 12-03/04/05)
assert MODELS == ["qwen-lm/qwen-3/Transformers/14b-base/1"]  # Qwen 공식 베이스만

f0, other = pick_rows(ROOT / "data/name-that-llm/train.csv", ROOT / "analysis_v4/oof_v4.npz")
src = (HERE / "h2_measure.py").read_text()

# H11 토크나이저 (design.md 10.3): tokenizer.json 3f99a313…, tokenizer_config.json 5a655ca7… (H6 설계 2.1절 = H11 vm_get_base.py)
TOKD = ROOT / "out/v15/H9/smoke/tok8b"
H11_TOK_MD5S = {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}
for f, m in H11_TOK_MD5S.items():
    assert hashlib.md5((TOKD / f).read_bytes()).hexdigest() == m, f
import ast  # noqa: E402

import numpy as np  # noqa: E402
import os  # noqa: E402
import pandas as pd  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tree = ast.parse(src)
ns = dict(np=np, os=os)
for node in tree.body:  # h2_measure.py의 CFG와 tokenize를 그대로 씀
    if (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CFG") or (isinstance(node, ast.FunctionDef) and node.name == "tokenize"):
        exec(compile(ast.Module([node], []), "h2_measure.py", "exec"), ns)
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
pos = {s: i for i, s in enumerate(tr.id.astype(str))}
texts200 = tr.text.astype(str).values[[pos[s] for s in f0[:200]]].tolist()
ids200, st200, _, _ = ns["tokenize"](AutoTokenizer.from_pretrained(TOKD, padding_side="right"), texts200)
tok_md5 = [hashlib.md5(np.asarray(a, np.int32).tobytes() + str(int(b)).encode()).hexdigest() for a, b in zip(ids200, st200)]
tok_ref = f"서버 transformers {transformers.__version__}, {TOKD.relative_to(ROOT)} (tokenizer.json 3f99a313, tokenizer_config.json 5a655ca7), fold 0 앞 200행"
CELL = (f"# v16-H2 측정 셀: 행 id(h2_rows.py) + H11 토크나이저 대조 값 + h2_measure.py 원문 (md5 {hashlib.md5(src.encode()).hexdigest()})\n"
        f"F0_IDS = {json.dumps(f0)}\nOTHER_IDS = {json.dumps(other)}\n"
        f"H11_TOKCFG = {json.dumps((TOKD / 'tokenizer_config.json').read_text(), ensure_ascii=False)}\n"
        f"H11_TOK_MD5 = {json.dumps(tok_md5)}\nH11_TOK_REF = {json.dumps(tok_ref, ensure_ascii=False)}\n\n" + src)
compile(CELL, "cell", "exec")

if sys.argv[1] == "--cell":
    Path(sys.argv[2]).write_text(CELL)
    print(f"셀 원문: {sys.argv[2]} (fold 0 {len(f0)}행 + 다른 fold {len(other)}행, 토크나이저 대조 {len(tok_md5)}행)")
    sys.exit(0)

MD = """**v16-H2 재는 일**: Qwen3-14B-Base(Kaggle Models 공식) 앞 27층 L27A 판독기를 **seed 42 무작위 LoRA·머리**로 올려 T4 두 장 추론을 잽니다.
fp16 두 장 나누기(F)와 nf4-fp16 한 장에 하나(N)의 장별 최대 메모리, 초/행·fold 모델, 은닉 상태 28개의 NaN·inf와 최대 |h|.
학습·제출 없음. 입력은 Qwen 공식 베이스, 대회 데이터, 우리 계정 데이터셋(bitsandbytes wheel)뿐이고 남이 학습한 가중치는 없습니다. 설계: `analysis_v16/H2_14b_infer_t4/design.md`."""

SCRIPT = "--script" in sys.argv  # 스크립트 커널: 노트북 H2만 QUEUED에 머물고 같은 메타 스크립트 탐침은 즉시 RUNNING (12-07 00시)
if SCRIPT and "--slug" not in sys.argv:
    SLUG += "-s"
if "--slug" in sys.argv:
    SLUG = sys.argv[sys.argv.index("--slug") + 1]
    assert SLUG.startswith("ntl-v16"), SLUG
out = Path(sys.argv[1])
nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(True)},
                {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": CELL.splitlines(True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}},  # b3 노트북 틀 (S1 msg_5a2de2369966)
      "nbformat": 4, "nbformat_minor": 4}
meta = {"id": f"{OWNER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.py" if SCRIPT else f"{SLUG}.ipynb", "language": "python",
        "kernel_type": "script" if SCRIPT else "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": DATASETS, "kernel_sources": [], "competition_sources": ["name-that-llm"], "model_sources": MODELS,
        # docker_image 고정 뺌: 고정한 de153e6d… 이미지는 12-06 저녁부터 Kaggle에서 QUEUED에 머묾(S1 R14 탐침, msg_ef6053304a87).
        # 최신 기본 이미지에서 bitsandbytes wheel 설치가 실패하면 커널이 그 오류를 적고 N을 안 잼(F는 그대로 잼).
        "machine_shape": "NvidiaTeslaT4"}
out.mkdir(parents=True, exist_ok=True)
if SCRIPT:
    (out / f"{SLUG}.py").write_text(CELL)
else:
    json.dump(nb, open(out / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
json.dump(meta, open(out / "kernel-metadata.json", "w"), ensure_ascii=False, indent=2)
print(f"만듦: {out} ({SLUG}), 행 fold 0 {len(f0)} + 다른 fold {len(other)}, h2_measure.py md5 {hashlib.md5(src.encode()).hexdigest()}")
