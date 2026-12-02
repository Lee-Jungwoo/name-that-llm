"""train_h13.py와 원본 노트북 셀(name_that_llm_v12_H6.ipynb 셀 8·18)의 줄 단위 diff.
train_h13.py의 "# ==== 셀 N ====" 표시로 구간을 나눠 같은 번호의 셀과 비교합니다. "새로 씀" 구간(머리, 데이터, 실행)은 줄 수만 적습니다.
사용: /home/linux/jw/venv-ntl/bin/python analysis_v14/H13_fg3_expert/diff_train_h13.py > analysis_v14/H13_fg3_expert/logs/train_h13_diff.log
"""
import difflib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = json.load(open(ROOT / "name_that_llm_v12_H6.ipynb", encoding="utf-8"))
cells = {i: "".join(nb["cells"][i]["source"]) for i in (8, 18)}
src = (Path(__file__).resolve().parent / "train_h13.py").read_text(encoding="utf-8")
parts = re.split(r"^# ==== (.+?) ====\n", src, flags=re.M)
head, sec = parts[0], {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}
print("# train_h13.py vs name_that_llm_v12_H6.ipynb 셀 8·18 (줄 단위 unified diff, 문맥 1줄)")
print(f"# 셀 앞 머리(인자·경로·끝 표시)는 새로 쓴 부분입니다: {len(head.splitlines())}줄")
for name, body in sec.items():
    if not name.startswith("셀 "):
        print(f"# 구간 '{name}'은 새로 쓴 부분입니다: {len(body.splitlines())}줄")
tot_a = tot_d = 0
for i in (8, 18):
    a, b = cells[i].rstrip().splitlines(), sec[f"셀 {i}"].rstrip().splitlines()
    d = list(difflib.unified_diff(a, b, f"ipynb 셀 {i}", f"train_h13.py 셀 {i}", n=1, lineterm=""))
    add = sum(1 for x in d if x.startswith("+") and not x.startswith("+++"))
    dele = sum(1 for x in d if x.startswith("-") and not x.startswith("---"))
    tot_a, tot_d = tot_a + add, tot_d + dele
    print(f"\n######## 셀 {i}: 원본 {len(a)}줄, 사본 {len(b)}줄, 더한 줄 {add}, 뺀 줄 {dele}")
    print("\n".join(d) if d else "(같음)")
print(f"\n# 합계: 더한 줄 {tot_a}, 뺀 줄 {tot_d}")
