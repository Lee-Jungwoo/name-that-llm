"""train_h6.py와 원본 노트북 셀(name_that_llm_v12_H6.ipynb 셀 8·10·14·16(sample_pool)·18·19)의 줄 단위 diff.
train_h6.py의 "# ==== 셀 N ====" 표시로 구간을 나눠 같은 번호의 셀과 비교합니다(셀 16은 sample_pool 함수만).
사용: /home/linux/jw/venv-ntl/bin/python analysis_v14/H6_gemma_lora/diff_train_h6.py > analysis_v14/H6_gemma_lora/logs/train_h6_diff.log
"""
import difflib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nb = json.load(open(ROOT / "name_that_llm_v12_H6.ipynb", encoding="utf-8"))
cells = {i: "".join(nb["cells"][i]["source"]) for i in (8, 10, 14, 16, 18, 19)}
m = re.search(r"^def sample_pool.*?(?=^\S)", cells[16], flags=re.S | re.M)
cells[16] = m.group(0).rstrip() + "\n"
src = (Path(__file__).resolve().parent / "train_h6.py").read_text(encoding="utf-8")
parts = re.split(r"^# ==== 셀 (\d+)[^\n]*====\n", src, flags=re.M)
head, sec = parts[0], {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}
print("# train_h6.py vs name_that_llm_v12_H6.ipynb (줄 단위 unified diff, 문맥 1줄)")
print(f"# 셀 앞 머리(단계 고르기·경로·끝 표시)는 새로 쓴 부분입니다: {len(head.splitlines())}줄")
tot_a = tot_d = 0
for i in (8, 10, 14, 16, 18, 19):
    a, b = cells[i].rstrip().splitlines(), sec[i].rstrip().splitlines()
    d = list(difflib.unified_diff(a, b, f"ipynb 셀 {i}", f"train_h6.py 셀 {i}", n=1, lineterm=""))
    add = sum(1 for x in d if x.startswith("+") and not x.startswith("+++"))
    dele = sum(1 for x in d if x.startswith("-") and not x.startswith("---"))
    tot_a, tot_d = tot_a + add, tot_d + dele
    print(f"\n######## 셀 {i}: 원본 {len(a)}줄, 사본 {len(b)}줄, 더한 줄 {add}, 뺀 줄 {dele}")
    print("\n".join(d) if d else "(같음)")
print(f"\n# 합계: 더한 줄 {tot_a}, 뺀 줄 {tot_d}")
