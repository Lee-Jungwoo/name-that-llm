"""name_that_llm_v10.ipynb -> name_that_llm_v11_H6.ipynb (실험 11-H6: 묶음 크기에 따른 중심화 강도 γ(n_c)).

v10에서 바뀌는 것은 다음뿐입니다. 학습·추론·Sinkhorn·제출 셀은 그대로입니다(v10 가중치로 추론만).
- 셀 0·1: v11-H6 한 줄씩
- 셀 8 CFG: center_gamma 키 (군 이름은 인자로 받아 기본값에 넣음. Kaggle에서는 환경 변수를 못 줌)
- 셀 30: center_by_cluster를 gamma_cell.py의 γ(n_c) 판(GAMMA_FNS, center_by_cluster_gamma)으로 바꾸고,
  호출부가 GAMMA_FNS[CFG["center_gamma"]]를 쓰게 함

사용: <python> analysis_v11/H6_gamma_nc/make_v11_H6.py G2                     # name_that_llm_v11_H6.ipynb
      <python> analysis_v11/H6_gamma_nc/make_v11_H6.py G2 --kernel <폴더>      # 커널 폴더에 code_file 이름으로도 복사
      <python> analysis_v11/H6_gamma_nc/make_v11_H6.py G2 --result "<결과 줄>" --out <경로>
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

DESC = {"const": "γ = 0.5 상수 (v10과 같음)",
        "G1": "γ(n_c) = 0.5·(n_c − 1)/n_c",
        "G2": "γ(n_c) = 0.5 + 0.5·(n_c − 2)/16 (n_c 2에서 0.5, 18에서 1.0)"}

ap = argparse.ArgumentParser()
ap.add_argument("group", choices=list(DESC))
ap.add_argument("--result", default="실행 전")
ap.add_argument("--out", default=str(ROOT / "name_that_llm_v11_H6.ipynb"))
ap.add_argument("--kernel", default="")
args = ap.parse_args()
GRP = args.group

nb = json.load(open(ROOT / "name_that_llm_v10.ipynb", encoding="utf-8"))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert get(0).startswith("> **v10 · v9 + DeBERTa Stage 1을 Open Pool 전체로 다시 학습**")
assert get(1).startswith("# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v10:")
assert get(8).startswith("import gc, glob, json")
assert get(30).startswith("def topic_clusters(")
assert get(32).startswith("def sinkhorn_balance(")
assert len(cells) == 36

# 셀 0: 머리말 한 줄
put(0, f"> **v11-H6 · v10 + 묶음 크기에 따른 중심화 강도 (`center_gamma=\"{GRP}\"`: {DESC[GRP]})** · {args.result}\n>\n"
    + get(0))

# 셀 1: 변경점 한 줄 (제목 바로 뒤)
s1 = get(1)
title_end = s1.index("\n\n") + 2
put(1, s1[:title_end] + f"> v11-H6 변경점: 6장 프롬프트 중심화의 강도를 묶음 크기 n_c의 함수 γ(n_c)로 바꿉니다(`{GRP}`: {DESC[GRP]}). "
       "학습·추론·Sinkhorn은 v10과 같습니다.\n>\n" + s1[title_end:])

# 셀 8: CFG 키
sub(8, "    center_strength=0.5,\n",
    "    center_strength=0.5,         # v11-H6에서는 쓰지 않음 (center_gamma=\"const\"가 이 값 0.5와 같음)\n"
    f"    center_gamma=\"{GRP}\",           # v11-H6: 중심화 강도 γ(n_c). \"const\" 0.5 (v10) / \"G1\" 0.5·(n−1)/n / "
    "\"G2\" 0.5 + 0.5·(n−2)/16 (analysis_v11/H6_gamma_nc/design.md)\n")

# 셀 30: center_by_cluster -> γ(n_c) 판, 호출부
old_fn = '''def center_by_cluster(lp, clusters, strength):
    out = lp.copy()
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        if 2 <= len(idx) <= 18:
            out[idx] = lp[idx] - strength * lp[idx].mean(0)
    return out
'''
gamma_src = (HERE / "gamma_cell.py").read_text(encoding="utf-8")
sub(30, old_fn, "# v11-H6: 묶음 크기 n_c에 따른 중심화 강도 γ(n_c) (analysis_v11/H6_gamma_nc/gamma_cell.py 그대로)\n" + gamma_src)
sub(30, '    print(f"테스트 묶음 {len(sizes)}개, 중심화 대상 지문 {sizes[(sizes >= 2) & (sizes <= 18)].sum()}개 / {len(test)}개")\n'
        '    final_lp = center_by_cluster(test_lp, clusters, CFG["center_strength"])',
    '    print(f"테스트 묶음 {len(sizes)}개, 중심화 대상 지문 {sizes[(sizes >= 2) & (sizes <= 18)].sum()}개 / {len(test)}개"\n'
    '          f" | 중심화 강도 γ(n_c) = {CFG[\'center_gamma\']}")\n'
    '    final_lp = center_by_cluster_gamma(test_lp, clusters, GAMMA_FNS[CFG["center_gamma"]])')
assert "center_by_cluster(" not in get(30)

out = Path(args.out)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"저장: {out} (center_gamma {GRP}, 셀 {len(cells)}개)")
if args.kernel:
    meta = json.load(open(Path(args.kernel) / "kernel-metadata.json", encoding="utf-8"))
    dst = Path(args.kernel) / meta["code_file"]
    dst.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"커널 사본: {dst} (id {meta['id']})")
