"""v11 최종 구성 노트북: v11-H4 커널 노트북 + H6 G2 γ(n_c) 중심화 (S1 결정, hypotheses.md 'v11 구성 결정').

바탕: analysis_v11/H4_deb_stage1_ep2/kernel/name-that-llm-v11-h4.ipynb (v10 + DeBERTa 가중치만 H4).
H6에서 가져오는 것은 analysis_v11/H6_gamma_nc/make_v11_H6.py가 v10에 한 변경과 같은 두 가지뿐입니다.
- 셀 8 CFG: center_gamma="G2" 키
- 셀 30: center_by_cluster를 gamma_cell.py(글자 그대로)의 center_by_cluster_gamma로 바꾸고, 호출부가 GAMMA_FNS[CFG["center_gamma"]]를 씀
마크다운은 셀 0 머리말 한 줄만 더합니다. 그 밖의 셀은 그대로입니다.
마지막에 H4 커널 노트북과 코드 셀을 줄 단위로 비교해 바뀐 줄을 출력합니다(점검용).

사용: .venv/bin/python analysis_v11/v11_final/make_v11.py [--result "<결과 줄>"]
  -> name_that_llm_v11.ipynb, analysis_v11/v11_final/kernel/name-that-llm-v11.ipynb
"""
import argparse
import ast
import difflib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = ROOT / "analysis_v11/H4_deb_stage1_ep2/kernel/name-that-llm-v11-h4.ipynb"
GAMMA_SRC = (ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8")
OUT = ROOT / "name_that_llm_v11.ipynb"
KERNEL = HERE / "kernel/name-that-llm-v11.ipynb"

ap = argparse.ArgumentParser()
ap.add_argument("--result", default="제출 전")
args = ap.parse_args()

src = json.load(open(SRC, encoding="utf-8"))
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
assert cells[0]["cell_type"] == "markdown" and get(0).startswith("> **v11-H4 LB 탐색 제출")
assert get(8).startswith("import gc, glob, json")
assert get(21).startswith("# v11-H4 제출: DeBERTa 가중치만 H4로")
assert get(30).startswith("def topic_clusters(")
assert get(32).startswith("def sinkhorn_balance(")

# 셀 0: 머리말 한 줄 (마크다운)
put(0, "> **v11 · v10 + H4 DeBERTa(Stage 1b) + H6 G2 중심화 강도 γ(n_c) = 0.5 + 0.5·(n_c − 2)/16** · "
    f"{args.result}\n>\n> 만든 스크립트: `analysis_v11/v11_final/make_v11.py` (v11-H4 커널 노트북 + H6 γ(n_c) 셀).\n>\n> ---\n>\n"
    + get(0))

# 셀 8: CFG 키 (make_v11_H6.py와 같은 줄)
sub(8, "    center_strength=0.5,\n",
    "    center_strength=0.5,         # v11-H6에서는 쓰지 않음 (center_gamma=\"const\"가 이 값 0.5와 같음)\n"
    "    center_gamma=\"G2\",           # v11-H6: 중심화 강도 γ(n_c). \"const\" 0.5 (v10) / \"G1\" 0.5·(n−1)/n / "
    "\"G2\" 0.5 + 0.5·(n−2)/16 (analysis_v11/H6_gamma_nc/design.md)\n")

# 셀 30: γ(n_c) 판 (make_v11_H6.py와 같은 바꿈)
old_fn = '''def center_by_cluster(lp, clusters, strength):
    out = lp.copy()
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        if 2 <= len(idx) <= 18:
            out[idx] = lp[idx] - strength * lp[idx].mean(0)
    return out
'''
sub(30, old_fn, "# v11-H6: 묶음 크기 n_c에 따른 중심화 강도 γ(n_c) (analysis_v11/H6_gamma_nc/gamma_cell.py 그대로)\n" + GAMMA_SRC)
sub(30, '    print(f"테스트 묶음 {len(sizes)}개, 중심화 대상 지문 {sizes[(sizes >= 2) & (sizes <= 18)].sum()}개 / {len(test)}개")\n'
        '    final_lp = center_by_cluster(test_lp, clusters, CFG["center_strength"])',
    '    print(f"테스트 묶음 {len(sizes)}개, 중심화 대상 지문 {sizes[(sizes >= 2) & (sizes <= 18)].sum()}개 / {len(test)}개"\n'
    '          f" | 중심화 강도 γ(n_c) = {CFG[\'center_gamma\']}")\n'
    '    final_lp = center_by_cluster_gamma(test_lp, clusters, GAMMA_FNS[CFG["center_gamma"]])')
assert "center_by_cluster(" not in get(30)
assert GAMMA_SRC in get(30)

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
OUT.write_text(text, encoding="utf-8")
KERNEL.parent.mkdir(parents=True, exist_ok=True)
KERNEL.write_text(text, encoding="utf-8")
print("저장:", OUT, "|", KERNEL)

# 점검: H6 커널 노트북(v10 + G2)의 셀 8·30과 같은지
h6 = json.load(open(ROOT / "analysis_v11/H6_gamma_nc/kernel/name-that-llm-v11-h6.ipynb", encoding="utf-8"))["cells"]
for i in (8, 30):
    print(f"셀 {i}이 H6 커널 노트북 셀 {i}과 글자 그대로 같음: {''.join(h6[i]['source']) == get(i)}")

print("\n== v11-H4 커널 노트북 대비 코드 셀 diff")
n = 0
changed = []
for i, (a, b) in enumerate(zip(src["cells"], nb["cells"])):
    if a["cell_type"] != "code":
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    if d:
        changed.append(i)
        print(f"-- 셀 {i}")
        print("\n".join(d[2:]))
        n += sum(1 for l in d[2:] if l[:1] in "+-")
md = [i for i, (a, b) in enumerate(zip(src["cells"], nb["cells"])) if a["cell_type"] != "code" and a["source"] != b["source"]]
print(f"== 바뀐 코드 셀 {changed}, 코드에서 바뀐 줄 {n}개(+/- 합), 바뀐 마크다운 셀 {md}, 셀 수 {len(src['cells'])} -> {len(nb['cells'])}")
assert changed == [8, 30], changed
