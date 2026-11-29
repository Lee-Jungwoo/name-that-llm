"""name_that_llm_v10.ipynb -> name_that_llm_v11_H1.ipynb (실험 11-H1: 묶음 안 라벨 중복 없는 할당).

v10에서 바뀌는 것은 다음뿐입니다. 학습·추론 셀은 그대로입니다(v10 가중치로 추론만).
- 셀 0·1: v11-H1 한 줄씩
- 셀 8 CFG: use_assign, assign_variant 등 키 추가 (변형 이름은 인자로 받아 기본값에 넣음. Kaggle에서는 환경 변수를 못 줌)
- 셀 32(Sinkhorn) 뒤, 셀 34(제출 파일) 앞: "할당" 마크다운 + 코드 셀(analysis_v11/H1_assign/assign_cell.py 그대로)

사용: <python> analysis_v11/H1_assign/make_v11_H1.py V2                     # name_that_llm_v11_H1.ipynb
      <python> analysis_v11/H1_assign/make_v11_H1.py V2 --kernel <폴더>      # 커널 폴더에 code_file 이름으로도 복사
      <python> analysis_v11/H1_assign/make_v11_H1.py V2 --result "<결과 줄>" --out <경로>
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from common import ASSIGN_CFG, VARIANTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("variant", choices=VARIANTS)
ap.add_argument("--result", default="실행 전")
ap.add_argument("--out", default=str(ROOT / "name_that_llm_v11_H1.ipynb"))
ap.add_argument("--kernel", default="")
args = ap.parse_args()
V = args.variant

DESC = {"V1": "BASE의 최종 점수(중심화 + Sinkhorn 뒤)로 Hungarian",
        "V2": "게이트 뒤 점수(중심화·Sinkhorn 전)로 Hungarian",
        "V3": "크기 6~18, 묶음 안 평균 코사인 거리 0.8 이하 묶음만 Hungarian",
        "V4": "라벨 정원 2배로 Hungarian",
        "V5": "묶음 안 상한 Sinkhorn(soft) 뒤 argmax",
        "V6": "상한 Sinkhorn 쪽으로 절반만 옮김(감쇠 soft)"}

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
assert get(33).startswith("## 8. 제출 파일")
assert get(34).startswith("submission = pd.DataFrame(")
assert len(cells) == 36

# 셀 0: 머리말 한 줄
put(0, f"> **v11-H1 · v10 + 묶음 안 라벨 중복 없는 할당 (`assign_variant=\"{V}\"`: {DESC[V]})** · {args.result}\n>\n" + get(0))

# 셀 1: 변경점 한 줄 (제목 바로 뒤)
title_end = get(1).index("\n\n") + 2
s1 = get(1)
put(1, s1[:title_end] + f"> v11-H1 변경점: Sinkhorn 뒤에 **주제 묶음 안 라벨 중복 없는 할당**(`{V}`)을 넣습니다(아래 \"7-1\" 참고). "
       "학습·추론은 v10과 같습니다.\n>\n" + s1[title_end:])

# 셀 8: CFG 키
c = ASSIGN_CFG
sub(8, "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n",
    "    sinkhorn_min_rows=200,       # 지문이 적으면 비율 추정이 불안정하므로 건너뜀\n"
    "    # 묶음 안 라벨 중복 없는 할당 (v11-H1, analysis_v11/H1_assign/design.md)\n"
    f"    use_assign=True,\n"
    f"    assign_variant=\"{V}\",           # V1 최종 점수 Hungarian / V2 게이트 뒤 점수 Hungarian / V3 큰 묶음만 / V4 정원 2배 / V5 soft / V6 감쇠 soft\n"
    f"    assign_min_size={c['assign_min_size']},           # 이 크기 이상 묶음만 할당\n"
    f"    assign_v3_min_size={c['assign_v3_min_size']}, assign_v3_max_size={c['assign_v3_max_size']}, "
    f"assign_v3_max_dist={c['assign_v3_max_dist']},  # V3: 묶음 크기 범위와 묶음 안 평균 코사인 거리 상한\n"
    f"    assign_soft_iters={c['assign_soft_iters']}, assign_soft_mix={c['assign_soft_mix']},  # V5·V6: 상한 Sinkhorn 반복 수, V6 감쇠\n")

# 셀 32 뒤: 할당 마크다운 + 코드
md = """## 7-1. 묶음 안 라벨 중복 없는 할당 (v11-H1)

train은 프롬프트마다 18개 모델이 지문을 하나씩 씁니다. test도 같다면, 같은 프롬프트로 추정되는 주제 묶음(6장의 묶음, 거리 0.9) 안에서는 라벨이 겹치지 않습니다. 그래서 묶음마다 라벨 중복 없는 할당(직사각 Hungarian, log 확률 합 최대)으로 예측을 고칩니다.

- 라벨마다 정원 \\(c = \\lceil n/18 \\rceil\\) (묶음 크기 \\(n \\le 18\\)이면 1). 비용 열을 \\(c\\)번 반복하므로 모든 행이 할당됩니다.
- 크기 1 묶음과 할당하지 않는 묶음은 7장까지의 결과 그대로입니다.
- 변형(`CFG["assign_variant"]`): V1 = 7장까지의 최종 점수로 할당, V2 = 게이트 뒤 점수(중심화·Sinkhorn 전)로 할당, V3 = 크기 6~18이고 묶음 안 평균 코사인 거리 0.8 이하인 묶음만, V4 = 정원 2배, V5 = 묶음 안 상한 Sinkhorn(soft) 뒤 argmax, V6 = V5 쪽으로 절반만.
- OOF 시뮬레이션과 판정 기준은 `analysis_v11/H1_assign/design.md`, `analysis_v11/H1_assign/logs/sim.log`에 있습니다. 묶음이 두 프롬프트로 합쳐지거나 한 프롬프트에 같은 모델 지문이 여럿이면 할당이 해롭습니다.
"""
code = (HERE / "assign_cell.py").read_text(encoding="utf-8")
new_cells = [dict(cell_type="markdown", metadata={}, source=md.splitlines(keepends=True)),
             dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                  source=code.rstrip("\n").splitlines(keepends=True))]
cells[33:33] = new_cells
assert get(35).startswith("## 8. 제출 파일") and get(36).startswith("submission = pd.DataFrame(")

out = Path(args.out)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"저장: {out} (변형 {V}, 셀 {len(cells)}개)")
if args.kernel:
    meta = json.load(open(Path(args.kernel) / "kernel-metadata.json", encoding="utf-8"))
    dst = Path(args.kernel) / meta["code_file"]
    dst.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"커널 사본: {dst} (id {meta['id']})")
