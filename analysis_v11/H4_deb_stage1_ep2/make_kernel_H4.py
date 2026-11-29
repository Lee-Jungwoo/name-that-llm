"""실험 11-H4 LB 탐색 제출용 커널 노트북 (설계 7장): name_that_llm_v10.ipynb에서 DeBERTa 가중치 파일 이름만 바꿉니다.

- 코드에서 바뀌는 것: 4-2장 함수 셀 첫 줄의 DEB_* 파일 이름(ntl_deb_v10_* -> ntl_deb_v11h4_*)과 그 주석뿐입니다.
  커널 입력의 DeBERTa 데이터셋이 ntl-deberta-v10-fullpool -> ntl-deberta-v11h4 로 바뀌고, 저장된 OOF·전체 학습 가중치로 추론만 합니다.
- 그대로: n-gram v8(커널에서 학습), LoRA v9 가중치, blend3, gate_alpha, 점수 중심화(0.5), Sinkhorn, 첫 셀 머리말 말고는 마크다운도 그대로.
- 마지막에 v10 노트북과 코드 셀을 줄 단위로 비교해 바뀐 줄을 출력합니다(보고용).
사용: .venv/bin/python analysis_v11/H4_deb_stage1_ep2/make_kernel_H4.py
"""
import ast, difflib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DST = ROOT / "analysis_v11/H4_deb_stage1_ep2/kernel/name-that-llm-v11-h4.ipynb"
src = json.load(open(ROOT / "name_that_llm_v10.ipynb", encoding="utf-8"))
nb = json.loads(json.dumps(src))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def sub(i, old, new):
    s = get(i)
    assert s.count(old) == 1, (i, old[:60], s.count(old))
    cells[i]["source"] = s.replace(old, new).splitlines(keepends=True)


assert cells[0]["cell_type"] == "markdown" and get(21).startswith("# v10: v7 가중치")
cells[0]["source"] = ("> **v11-H4 LB 탐색 제출 · v10 커널에서 DeBERTa 가중치만 H4(Stage 1 + Stage 1b 1 epoch 더)로 바꿈** · "
                      "로컬 예상 DeBERTa OOF 0.5972, 게이트 뒤 0.6420\n>\n"
                      "> 입력 DeBERTa 데이터셋 `ntl-deberta-v11h4`(`ntl_deb_v11h4_oof.npz`, `ntl_deb_v11h4_full.pt`, `ntl_deb_base/`). "
                      "나머지는 v10 노트북 그대로입니다. 만든 스크립트: `analysis_v11/H4_deb_stage1_ep2/make_kernel_H4.py`.\n>\n> ---\n>\n"
                      ).splitlines(keepends=True) + cells[0]["source"]
sub(21, '''# v10: v7 가중치(ntl_deb_*.pt)와 섞이지 않도록 이름을 바꿈
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = "ntl_deb_v10_stage1.pt", "ntl_deb_v10_full.pt", "ntl_deb_v10_oof.npz"''',
    '''# v11-H4 제출: DeBERTa 가중치만 H4로 (v10: ntl_deb_v10_*)
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = "ntl_deb_v11h4_stage1.pt", "ntl_deb_v11h4_full.pt", "ntl_deb_v11h4_oof.npz"''')

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
DST.parent.mkdir(parents=True, exist_ok=True)
with open(DST, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("저장:", DST)

print("\n== v10 노트북 대비 코드 셀 diff")
n = 0
for i, (a, b) in enumerate(zip(src["cells"], nb["cells"])):
    if a["cell_type"] != "code":
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    if d:
        print(f"-- 셀 {i}")
        print("\n".join(d[2:]))
        n += sum(1 for l in d[2:] if l[:1] in "+-")
md = [i for i, (a, b) in enumerate(zip(src["cells"], nb["cells"])) if a["cell_type"] != "code" and a["source"] != b["source"]]
print(f"== 코드에서 바뀐 줄 {n}개(+/- 합), 바뀐 마크다운 셀 {md}, 셀 수 {len(src['cells'])} -> {len(nb['cells'])}")
