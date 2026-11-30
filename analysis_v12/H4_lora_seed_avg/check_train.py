"""v12-H4 학습 점검 T1~T6 (design 3.6절): Kaggle(또는 Colab) 학습 로그와 시드 OOF 파일을 읽어 확인합니다. CPU만, 몇 초.

사용: .venv/bin/python -I analysis_v12/H4_lora_seed_avg/check_train.py <학습 로그> [--partial]
      학습 로그: Kaggle `kernels output`의 <커널>.log(JSON 줄 목록이면 풀어서 읽음) 또는 Colab papermill 로그.
      OOF: out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz, s44 같음. --partial이면 끝난 시드만 봅니다.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
path = Path(sys.argv[1])
PARTIAL = "--partial" in sys.argv
raw = path.read_text(encoding="utf-8", errors="replace")
try:
    j = json.loads(raw)
    text = "".join(e.get("data", "") for e in j)
except ValueError:
    text = raw
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} | {detail}")


seeds = [int(s) for s in re.findall(r"== SEED DONE == v12h4_s(\d+)", text)]
print(f"로그: {path} ({len(text):,}자) | 끝난 시드 {seeds} | LORA RUN DONE {'== LORA RUN DONE ==' in text}")
want = seeds if PARTIAL else [43, 44]
check("끝난 시드", PARTIAL or seeds == [43, 44], seeds)
m = re.findall(r"StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: (\w+) \| scikit-learn (\S+)", text)
check("T1 fold 분할", m and all(v == "True" for v, _ in m), m)
st = re.findall(r"저장된 Stage 1 가중치를 사용합니다: (\S+)", text)
b1 = [float(v) for v in re.findall(r"stage1 fold 0 BA: ([\d.]+)", text)]
check("T2 Stage 1 줄", len(st) >= len(want), st)
check("T2 stage1 fold 0 BA = 0.5611 ± 0.003", b1 and all(abs(v - 0.5611) <= 0.003 for v in b1), b1)
done = re.findall(r"\[(stage2-\w+)\] 완료: (\d+)스텝, 비정상 손실로 건너뜀 (\d+)회, ([\d.]+)분", text)
exp = {f"stage2-fold{k}": 540 for k in range(5)} | {"stage2-full": 676}
check("T3 Stage 2 완료 줄 수", len(done) == 6 * len(want), f"{len(done)}줄")
check("T3 스텝 수·건너뜀", len(done) > 0 and all(int(n) == exp[s] and int(sk) == 0 for s, n, sk, _ in done),
      "; ".join(f"{s} {n}스텝 건너뜀 {sk} {t}분" for s, n, sk, t in done))
check("T3 시간 예산 도달 없음", "시간 예산 도달" not in text)
hs = re.findall(r"\[(stage2-\w+)\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed (\d+) (\w+)", text)
by = {}
for s, h42, sd, h in hs:
    by.setdefault(s, {})[int(sd)] = (h42, h)
t4 = len(hs) == 6 * len(want)
for s, d in by.items():
    hh = [d[sd][1] for sd in want if sd in d]
    t4 &= all(d[sd][1] != d[sd][0] for sd in d) and len(set(hh)) == len(hh) and len({v[0] for v in d.values()}) == 1
    print(f"  {s}: seed 42 {next(iter(d.values()))[0]} | " + " | ".join(f"s{sd} {d[sd][1]}" for sd in sorted(d)))
check("T4 시드 해시가 seed 42와 다르고 시드끼리 다름", t4, f"{len(hs)}줄")
cs = re.findall(r"== SEED START == v12h4_s(\d+) \| CFG seed (\d+) \| lora_stage2_seed (\d+)", text)
check("T5 CFG seed 42", cs and all(c == "42" and a == b for a, c, b in cs), cs)
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
for sd in want:
    p = ROOT / f"out/v12/H4/s{sd}/ntl_lora_v12h4_s{sd}_oof.npz"
    if not p.exists():
        check(f"T6 s{sd} 파일", False, f"{p} 없음")
        continue
    z = np.load(p)
    same = dict(fold=bool((z["fold"] == v4["fold"]).all()), y=bool((z["y"] == v4["y"]).all() and (z["y"] == v10["y"]).all()),
                ids=bool((z["ids"].astype(str) == v10["ids"].astype(str)).all()))
    check(f"T6 s{sd} fold·y·ids", all(same.values()) and z["oof"].shape == (2699, 18), f"{same} 모양 {z['oof'].shape} 키 {z.files}")
for line in re.findall(r"(fold \d: LoRA BA [\d.]+ \| [\d.]+분|LoRA OOF BA: .*|GPU: .*|LoRA 층 .*|== SEED (?:START|DONE) ==.*)", text):
    print("  로그:", line[:200])
print("학습 점검 T1~T6:", "모두 통과" if ok else "어긋남 있음")
sys.exit(0 if ok else 1)
