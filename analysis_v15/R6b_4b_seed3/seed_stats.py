"""v15-R6b ②: 시드별 평가 로그(ntl_eval.py 출력)에서 값을 읽어 세 시드의 평균과 표본 SD(n−1)를 냅니다. 로그에 찍힌 소수 넷째 자리 값으로 계산합니다.
사용: seed_stats.py <이름=eval 로그> <이름=eval 로그> [...]
"""
import re
import statistics as st
import sys

rows = []
for a in sys.argv[1:]:
    name, path = a.split("=", 1)
    t = open(path, encoding="utf-8").read()
    assert "### NTL_EVAL 끝" in t, path
    ba = float(re.search(r"^  단독 BA ([\d.]+) ", t, re.M).group(1))
    m = re.search(r"\[nested[^\]]*\] SK ([\d.]+) Δ ([+-][\d.]+) .*?\| 고른 몫 (\[[^\]]*\]) \| Δ>0 fold (\d)/5", t)
    w3 = float(re.search(r"\[추가 \S+ w 0\.3 .*?\n.*?\n.*?\n\s+게이트 \+ Sinkhorn\(SK\) [\d.]+ \(기준 [\d.]+\) Δ ([+-][\d.]+)", t).group(1))
    path_d = float(re.search(r"작은 묶음 경로 Δ \(세 시나리오 평균\) ([+-][\d.]+)", t).group(1))
    rows.append((name, ba, float(m.group(2)), int(m.group(4)), m.group(3), w3, path_d))
print("시드 | 단독 OOF BA | nested SK Δ | Δ>0 fold | 고른 몫 | 몫 0.3 고정 SK Δ | 작은 묶음 경로 Δ")
for r in rows:
    print(f"{r[0]} | {r[1]:.4f} | {r[2]:+.4f} | {r[3]}/5 | {r[4]} | {r[5]:+.4f} | {r[6]:+.4f}")
for label, i in (("단독 OOF BA", 1), ("nested SK Δ", 2), ("몫 0.3 고정 SK Δ", 5), ("작은 묶음 경로 Δ", 6)):
    v = [r[i] for r in rows]
    print(f"② {label}: 시드 {len(v)}개 평균 {st.mean(v):+.4f} | 표본 SD(n−1) {st.stdev(v):.4f} | 최소 {min(v):+.4f} / 최대 {max(v):+.4f}")
print(f"nested SK Δ > 0 이고 fold ≥ 4/5인 시드: {sum(r[2] > 0 and r[3] >= 4 for r in rows)}/{len(rows)}")
print("### R6b STATS 끝")
