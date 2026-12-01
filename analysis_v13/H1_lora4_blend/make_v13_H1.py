"""v13-H1 노트북: v11 + 두 번째 LoRA(v4 4B)를 네 번째 분기 0.2로 섞음 (design.md 3.1절 1~4번).

바탕: name_that_llm_v11.ipynb (고치지 않음). 바꾸는 것은 다음뿐입니다.
1. 셀 0 머리말 한 줄 (마크다운)
2. 셀 8 CFG: use_lora4, lora4_fold_files, lora4_full_file, blend3 = ng 0.2 / lora 0.4 / lora4 0.2 / deb 0.2
3. 셀 19 뒤 새 코드 셀 "v4 LoRA 추론 (v13-H1, 네 번째 분기)": v4 전용 로더 load_lora_v4, fold 5개 OOF + full test,
   ntl_lora_v4_oof.npz 저장 (키 oof, test, y, fold, ids, test_ids)
4. 셀 24(블렌드, 새 노트북에서는 셀 25): lora4 분기와 자기 온도 T_LORA4, blend3 네 키 합 1 assert,
   oof_v10.npz에 lora4_logits 추가
셀 26(게이트)은 바꾸지 않습니다(특화 LR 입력은 v11과 같은 ng·v9·deb).
마지막에 v11 노트북과 코드 셀을 줄 단위로 비교해 바뀐 줄을 출력합니다(점검용).

사용: .venv/bin/python analysis_v13/H1_lora4_blend/make_v13_H1.py > analysis_v13/H1_lora4_blend/logs/make_v13_H1.log
  -> name_that_llm_v13_H1.ipynb, analysis_v13/H1_lora4_blend/kernel/name-that-llm-v13-h1.ipynb, kernel/kernel-metadata.json
"""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = ROOT / "name_that_llm_v11.ipynb"
OUT = ROOT / "name_that_llm_v13_H1.ipynb"
KERNEL = HERE / "kernel/name-that-llm-v13-h1.ipynb"
META_SRC = ROOT / "analysis_v11/v11_final/kernel/kernel-metadata.json"
META = HERE / "kernel/kernel-metadata.json"

src_bytes = SRC.read_bytes()
src = json.loads(src_bytes)
nb = json.loads(json.dumps(src))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new):
    s = get(i)
    assert s.count(old) == 1, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert len(cells) == 36
assert cells[0]["cell_type"] == "markdown" and get(0).startswith("> **v11 · v10 + H4 DeBERTa(Stage 1b)")
assert get(8).startswith("import gc, glob, json")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
assert cells[20]["cell_type"] == "markdown" and get(20).startswith("## 4-2. DeBERTa 분류기")
assert get(24).startswith("import itertools")
assert get(26).startswith("from scipy.special import log_softmax, logsumexp")
assert get(32).startswith("def sinkhorn_balance(")

# 1. 셀 0: 머리말 한 줄 (마크다운)
put(0, "> **v13-H1 · v11 + 두 번째 LoRA(v4 4B, `ntl-lora-weights-v4-echo-cv`)를 네 번째 분기로 섞음 · "
    "블렌드 ng 0.2 / LoRA v9 0.4 / LoRA v4 0.2 / DeBERTa 0.2** (v11: ng 0.2 / v9 0.6 / deb 0.2)\n>\n"
    "> 만든 스크립트: `analysis_v13/H1_lora4_blend/make_v13_H1.py` (v11 노트북 + v4 추론 셀). "
    "설계: `analysis_v13/H1_lora4_blend/design.md`.\n>\n> ---\n>\n" + get(0))

# 2. 셀 8: CFG
sub(8, "    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,\n",
    "    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,\n"
    "    # v13-H1: 두 번째 LoRA (v4 4B, 데이터셋 ntl-lora-weights-v4-echo-cv). 추론만 함. True인데 가중치·GPU가 없으면 멈춤\n"
    "    use_lora4=True,\n"
    "    lora4_fold_files=[f\"ntl_lora_fold{k}.pt\" for k in range(5)],  # fold 모델 5개 -> OOF\n"
    "    lora4_full_file=\"ntl_lora_full.pt\",  # train 전체 모델 1개 -> test 로짓 (v11 lora_test=\"full\"과 같은 방식)\n")
sub(8, "    blend3=dict(ng=0.2, lora=0.6, deb=0.2),  #",
    "    blend3=dict(ng=0.2, lora=0.4, lora4=0.2, deb=0.2),  # v13-H1: LoRA 몫을 v9 0.4 + v4 0.2로 나눔 (v11은 ng 0.2 / lora 0.6 / deb 0.2). 아래는 v11까지의 설명.")

# 3. 셀 19 뒤 새 셀: v4 LoRA 추론
LORA4_CELL = '''# v13-H1: v4 LoRA 추론 (네 번째 분기). v4 가중치(ntl-lora-weights-v4-echo-cv)로 fold 모델 5개 OOF와 full 모델 test 로짓을 계산합니다.
LORA4_OOF_FILE = "ntl_lora_v4_oof.npz"
LORA4_CFG_KEYS = ("keep_layers", "depths", "max_len", "lora_r", "lora_alpha")
lora4_oof, lora4_test = None, None


def load_lora_v4(model, path):
    """v4 가중치 전용 로더. v11 load_lora는 lora_pool_mode="full"만 받으므로 따로 둡니다(load_lora는 그대로)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["cfg"]
    assert cfg.get("echo_input", False) is True and CFG["echo_input"] is True, (
        f"{path}: echo_input={cfg.get('echo_input')}, 지금 설정 {CFG['echo_input']}")
    mode = cfg.get("lora_pool_mode", "sample")
    assert mode == "sample", f"{path}는 lora_pool_mode={mode!r}로 학습된 가중치입니다(v4는 없거나 \\"sample\\")."
    for key in LORA4_CFG_KEYS:
        assert cfg[key] == CFG[key], f"{path}: {key}={cfg[key]!r}, 지금 설정 {CFG[key]!r}"
    assert list(ckpt["labels"]) == LABELS, f"{path}: 라벨 순서가 다릅니다."
    need = {n for n, p in model.named_parameters() if p.requires_grad}
    have = set(ckpt["state"])
    assert have == need, f"{path}: 학습 파라미터와 가중치 키가 다릅니다 (없는 키 {sorted(need - have)[:3]}, 남는 키 {sorted(have - need)[:3]})"
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys


def save_lora4_npz(path, oof, test_logits):
    """v9 LoRA OOF 파일(ntl_lora_v9_oof.npz)과 같은 키로 저장합니다."""
    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    np.savez(path, oof=oof, test=test_logits, y=y, fold=fold_of,
             ids=train.id.astype(str).values.astype("U"), test_ids=test.id.astype(str).values.astype("U"))


if CFG["use_lora4"]:
    assert device.type == "cuda", f"v13-H1: v4 LoRA 추론에 GPU가 없습니다(device={device}). v11로 조용히 돌아가지 않도록 멈춥니다."
    assert base_dir is not None, "v13-H1: Qwen3 기반 모델을 찾지 못했습니다."
    names4 = list(CFG["lora4_fold_files"]) + [CFG["lora4_full_file"]]
    assert len(names4) == CFG["n_folds"] + 1
    paths4 = [find_optional(f) for f in names4]
    lost = [f for f, p in zip(names4, paths4) if p is None]
    if lost:
        raise FileNotFoundError(f"v13-H1: v4 가중치가 없습니다: {lost} (데이터셋 ntl-lora-weights-v4-echo-cv를 확인하세요)")
    print("v4 가중치:", [str(p) for p in paths4])
    model, tok = build_classifier(base_dir, device)  # v9 셀이 지운 모델 대신 같은 Qwen3-4B-Base, 같은 CFG로 다시 만듦
    lora4_oof = np.zeros((len(train), K), dtype=np.float32)
    for k, ((_, b), p) in enumerate(zip(cv_folds, paths4[:-1])):
        load_lora_v4(model, p)
        lora4_oof[b] = predict_logits(model, tok, device, train.text.values[b])
        print(f"v4 fold {k}: LoRA BA {balanced_accuracy_score(y[b], lora4_oof[b].argmax(1)):.4f} | {elapsed()}")
    load_lora_v4(model, paths4[-1])
    lora4_test = predict_logits(model, tok, device, test.text.values)
    print(f"v4 LoRA OOF BA {balanced_accuracy_score(y, lora4_oof.argmax(1)):.4f} "
          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], lora4_oof[holdout_idx].argmax(1)):.4f}) | "
          f"test 로짓 {lora4_test.shape} (full 모델 1개) | {elapsed()}")
    save_lora4_npz(WORK_DIR / LORA4_OOF_FILE, lora4_oof, lora4_test)
    print("저장:", WORK_DIR / LORA4_OOF_FILE)
    del model
    gc.collect()
    torch.cuda.empty_cache()
else:
    print("v4 LoRA를 건너뜁니다 (use_lora4=False).")
'''
ast.parse(LORA4_CELL)
new_cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": LORA4_CELL.splitlines(keepends=True)}
cells.insert(20, new_cell)
I_BLEND, I_GATE = 25, 27
assert get(I_BLEND).startswith("import itertools") and get(I_GATE).startswith("from scipy.special import log_softmax, logsumexp")

# 4. 블렌드 셀
sub(I_BLEND, '''    print("DeBERTa 온도:", T_DEB)
''', '''    print("DeBERTa 온도:", T_DEB)
lora4_lp = lora4_test_lp = None
if lora4_oof is not None:  # v13-H1: 네 번째 분기 (v4 LoRA), 자기 온도
    T_LORA4 = best_temperature(lora4_oof, y)
    lora4_lp, lora4_test_lp = log_softmax_np(lora4_oof, T_LORA4), log_softmax_np(lora4_test, T_LORA4)
    oof_lps["lora4"], test_lps["lora4"] = lora4_lp, lora4_test_lp
    print("v4 LoRA 온도:", T_LORA4)
''')
sub(I_BLEND, '''if "deb" in oof_lps:
    fixed = CFG["blend3"]
''', '''if "deb" in oof_lps:
    fixed = CFG["blend3"]
    # v13-H1: 네 키(ng, lora, lora4, deb), 합 1. 몫이 0이 아닌 분기는 모두 있어야 함
    assert abs(sum(fixed.values()) - 1) < 1e-9, fixed
    assert all(k in oof_lps for k, v in fixed.items() if v), (fixed, list(oof_lps))
''')
sub(I_BLEND, '{"ng": oof_ng, "lora": lora_oof, "deb": deb_oof}.items()',
    '{"ng": oof_ng, "lora": lora_oof, "deb": deb_oof, "lora4": lora4_oof}.items()')

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
OUT.write_text(text, encoding="utf-8")
KERNEL.parent.mkdir(parents=True, exist_ok=True)
KERNEL.write_text(text, encoding="utf-8")
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
print("저장:", OUT.relative_to(ROOT), md5(OUT), "|", KERNEL.relative_to(ROOT), md5(KERNEL), "| 같음:", md5(OUT) == md5(KERNEL))
assert md5(OUT) == md5(KERNEL)
assert SRC.read_bytes() == src_bytes, "v11 노트북이 바뀌었습니다."
print("v11 노트북 md5 (바꾸지 않음):", hashlib.md5(src_bytes).hexdigest())

meta = json.load(open(META_SRC, encoding="utf-8"))
meta.update(id="blkbeansoymilk/name-that-llm-v13-h1", title="name-that-llm-v13-h1", code_file="name-that-llm-v13-h1.ipynb")
assert meta["is_private"] is True and meta["enable_gpu"] is True
meta["dataset_sources"] = meta["dataset_sources"] + ["blkbeansoymilk/ntl-lora-weights-v4-echo-cv"]
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))

print("\n== v11 노트북 대비 코드 셀 diff (새 노트북 셀 번호. 셀 20은 새 셀이라 v11 셀과 비교하지 않음)")
old_cells = src["cells"][:20] + [None] + src["cells"][20:]
assert len(old_cells) == len(cells)
n = 0
changed = []
for i, (a, b) in enumerate(zip(old_cells, cells)):
    if b["cell_type"] != "code":
        continue
    if a is None:
        changed.append(i)
        print(f"-- 셀 {i} (새 셀, {len(b['source'])}줄)")
        print("".join(b["source"]))
        n += len(b["source"])
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    if d:
        changed.append(i)
        print(f"-- 셀 {i} (v11 셀 {i if i < 20 else i - 1})")
        print("\n".join(d[2:]))
        n += sum(1 for l in d[2:] if l[:1] in "+-")
md = [i for i, (a, b) in enumerate(zip(old_cells, cells)) if a is not None and b["cell_type"] != "code" and a["source"] != b["source"]]
print(f"== 바뀐 코드 셀 {changed}, 코드에서 바뀐 줄 {n}개(+/- 합, 새 셀 줄 포함), 바뀐 마크다운 셀 {md}, "
      f"셀 수 {len(src['cells'])} -> {len(cells)}")
assert changed == [8, 20, I_BLEND], changed
assert md == [0], md
