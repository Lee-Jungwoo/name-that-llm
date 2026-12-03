"""v14-H29 노트북: v11 + 작은 묶음(n_i ≤ k) 스칼라 밀어내기 보정 (design.md 3.1, 9장; spec_S3_lb.md, k 9 · a 3.0 고정).

바탕: name_that_llm_v11.ipynb (고치지 않음). 바꾸는 것은 다음뿐입니다.
1. 셀 0 머리말 한 줄 (마크다운)
2. 셀 8 CFG: push_k=9, push_a=3.0 (설명 주석)
3. 셀 30: clusters 계산 뒤·center_by_cluster_gamma 앞에 보정 한 단계
   p = softmax(test_lp), S_i = 같은 묶음 다른 지문 p 합, n_i ≤ push_k인 지문만 test_lp − push_a·S_i, 바뀐 지문 수 출력.
   use_centering이 False면 보정도 하지 않습니다(같은 if 안).
마지막에 v11 노트북과 코드 셀을 줄 단위로 비교해 바뀐 줄을 출력합니다(점검용).

사용: .venv/bin/python analysis_v14/H29_small_push/make_v14_H29.py > analysis_v14/H29_small_push/logs/make_v14_H29.log
  -> name_that_llm_v14_H29.ipynb, analysis_v14/H29_small_push/kernel/name-that-llm-v14-h29.ipynb, kernel/kernel-metadata.json
"""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = ROOT / "name_that_llm_v11.ipynb"
OUT = ROOT / "name_that_llm_v14_H29.ipynb"
KERNEL = HERE / "kernel/name-that-llm-v14-h29.ipynb"
META_SRC = ROOT / "analysis_v11/v11_final/kernel/kernel-metadata.json"
META = HERE / "kernel/kernel-metadata.json"
PUSH_K, PUSH_A = 9, 3.0     # spec_S3_lb.md: (k, a)_full 고정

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
assert get(30).startswith("def topic_clusters(")
assert get(32).startswith("def sinkhorn_balance(")

# 1. 셀 0: 머리말 한 줄
put(0, f"> **v14-H29 · v11 + 작은 묶음 밀어내기: 추정 묶음 크기 n_i ≤ {PUSH_K}인 지문만 test_lp − {PUSH_A:g}·S_i "
    "(S_i = 같은 묶음 다른 지문의 softmax 합), 게이트 뒤·G2 중심화 앞** · 제출 전\n>\n"
    "> 만든 스크립트: `analysis_v14/H29_small_push/make_v14_H29.py` (v11 노트북 + 셀 30 보정 한 단계). "
    "설계: `analysis_v14/H29_small_push/design.md` 3.1·9장.\n>\n> ---\n>\n" + get(0))

# 2. 셀 8: CFG
sub(8, "    cluster_distance=0.9,\n",
    "    cluster_distance=0.9,\n"
    f"    # v14-H29: 작은 묶음 밀어내기 (G2 중심화 앞). 추정 묶음 크기 n_i ≤ push_k인 지문만 test_lp − push_a·S_i,\n"
    "    # S_i = 같은 묶음 다른 지문의 softmax(test_lp) 합. 값은 nested 선택의 (k, a)_full (analysis_v14/H29_small_push/result.md 6장)\n"
    f"    push_k={PUSH_K}, push_a={PUSH_A},\n")

# 3. 셀 30: 보정 한 단계
PUSH = '''    # v14-H29: 작은 묶음(n_i ≤ push_k) 스칼라 밀어내기. 보정 전 test_lp로 한 번만 계산합니다.
    _p = np.exp(test_lp - test_lp.max(1, keepdims=True))
    _p = _p / _p.sum(1, keepdims=True)
    _, _inv, _cnt = np.unique(np.asarray(clusters), return_inverse=True, return_counts=True)
    _tot = np.zeros((len(_cnt), test_lp.shape[1]))
    np.add.at(_tot, _inv, _p)
    _S = _tot[_inv] - _p
    _small = _cnt[_inv] <= CFG["push_k"]
    push_lp = np.where(_small[:, None], test_lp - CFG["push_a"] * _S, test_lp)
    print(f"작은 묶음 밀어내기 (k {CFG['push_k']}, a {CFG['push_a']}): 대상 지문(n_i ≤ k) {int(_small.sum())}개, "
          f"점수가 바뀐 지문 {int((np.abs(push_lp - test_lp).max(1) > 0).sum()) if len(test_lp) else 0}개 / {len(test)}개")
    final_lp = center_by_cluster_gamma(push_lp, clusters, GAMMA_FNS[CFG["center_gamma"]])'''
sub(30, '    final_lp = center_by_cluster_gamma(test_lp, clusters, GAMMA_FNS[CFG["center_gamma"]])', PUSH)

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
meta.update(id="blkbeansoymilk/name-that-llm-v14-h29", title="name-that-llm-v14-h29", code_file="name-that-llm-v14-h29.ipynb")
assert meta["is_private"] is True and meta["enable_gpu"] is True
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))

print("\n== v11 노트북 대비 코드 셀 diff")
n, changed = 0, []
for i, (a, b) in enumerate(zip(src["cells"], cells)):
    if b["cell_type"] != "code":
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    if d:
        changed.append(i)
        print(f"-- 셀 {i}")
        print("\n".join(d[2:]))
        n += sum(1 for l in d[2:] if l[:1] in "+-")
md = [i for i, (a, b) in enumerate(zip(src["cells"], cells)) if b["cell_type"] != "code" and a["source"] != b["source"]]
print(f"== 바뀐 코드 셀 {changed}, 코드에서 바뀐 줄 {n}개(+/- 합), 바뀐 마크다운 셀 {md}, 셀 수 {len(src['cells'])} -> {len(cells)}")
assert changed == [8, 30], changed
assert md == [0], md
