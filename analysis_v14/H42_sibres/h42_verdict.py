"""실험 14-H42 판정 입력 줄 (design.md 8장, 실행 전 고정). h42_p0.py의 p0.json과 sim_h42.py의 sim_res.json을 함께 읽습니다.
판정은 S2가 합니다. 이 스크립트는 C1·C2·C3, '보류 + LB 확인 ask' 조건 1~3, 기각 규칙, 결론 규칙 줄('종합'),
SEL_D − BASE_D(SK·G2) 한 줄과 진단 군 표만 찍습니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H42_sibres/h42_verdict.py
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "out/v14/H42"
DONE = "### H42 판정 입력 끝"


def tf(v):
    return "참" if v else "거짓"


def main():
    p0p, simp = OUT / "p0.json", OUT / "sim_res.json"
    p0 = json.loads(p0p.read_text(encoding="utf-8"))
    sim = json.loads(simp.read_text(encoding="utf-8"))
    for p in (p0p, simp):
        print(f"입력: {p} (수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))})")
    if not sim.get("full") or sim.get("selftest"):
        print("sim_res.json이 본 실행(19시나리오, R 40)이 아님")
        sys.exit(2)
    sk, g2 = p0["SK"]["SEL"], sim["arms"]["SEL"]
    names = json.loads((OUT / "sel.json").read_text(encoding="utf-8"))["cands"]
    print("\n== 판정 입력 (design 8장, 실행 전 고정; SEL − BASE; 판정은 S2)")
    print("  c_f (SEL): " + " / ".join(f"f{f} {names[i]}" for f, i in enumerate(p0["picks"]["SEL"])) + f" | c_full {p0['c_full_name']}")
    c1 = sk["v"] >= 0.004 and sk["p"] >= 0.90 and sk["npos"] >= 4
    print(f"  C1 SK Δ {sk['v']:+.4f} ({sk['v']:+.6f}) (기준 ≥ +0.004) -> {tf(sk['v'] >= 0.004)} | P(Δ > 0) {sk['p']:.3f} (기준 ≥ 0.90) -> "
          f"{tf(sk['p'] >= 0.90)} | Δ > 0 fold {sk['npos']}/5 (기준 ≥ 4) -> {tf(sk['npos'] >= 4)} | 바뀜 {sk['chg']}, 고침 {sk['fix']} / "
          f"망침 {sk['brk']} | C1 -> {tf(c1)}")
    c2 = g2["dbar"] > 0
    print(f"  C2 (주) G2 경로 P6 Δ̄ {g2['dbar']:+.4f} ({g2['dbar']:+.6f}) (기준 > 0) -> {tf(c2)} | P(Δ̄ > 0) {g2['P']:.3f} (함께 보고), "
          f"2.5 / 97.5 {g2['lo']:+.4f} / {g2['hi']:+.4f}")
    c3 = g2["p7min"] >= -0.003
    print(f"  C3 G2 경로 P7 시나리오 평균 Δ 최솟값 {g2['p7min']:+.4f} ({g2['p7min']:+.6f}, {g2['p7min_scen']}) (기준 ≥ −0.003) -> {tf(c3)}")
    a1 = c2 and c3
    a2 = sk["v"] >= 0.002 and sk["fix"] > sk["brk"]
    a3 = sk["npos"] >= 3
    print("  '보류 + S1 LB 확인 ask' 조건 (C1 거짓일 때):")
    print(f"    1. C2·C3 참 -> {tf(a1)}")
    print(f"    2. SK Δ {sk['v']:+.4f} ≥ +0.002 -> {tf(sk['v'] >= 0.002)}, SK 고침 {sk['fix']} > 망침 {sk['brk']} -> {tf(sk['fix'] > sk['brk'])} "
          f"| 조건 2 -> {tf(a2)}")
    print(f"    3. Δ > 0 fold {sk['npos']}/5 ≥ 3 -> {tf(a3)}")
    rej = [("C2 거짓(Δ̄ ≤ 0)", not c2), ("SK Δ < 0", sk["v"] < 0), ("SK 망침 > 고침", sk["brk"] > sk["fix"])]
    if c1 and c2 and c3:
        concl = "채택(LB 후보)"
    elif (not c1) and a1 and a2 and a3:
        concl = "보류 + S1 LB 확인 ask"
    elif any(v for _, v in rej):
        concl = "기각"
    else:
        concl = "보류"
    allzero = all(i == 0 for i in p0["picks"]["SEL"])
    print("  기각 규칙: " + ", ".join(f"{n} -> {tf(v)}" for n, v in rej) + f" | 다섯 fold 모두 ZERO {tf(allzero)}")
    print(f"  종합 (design 8장 결론 규칙): C1 {tf(c1)}, C2 {tf(c2)}, C3 {tf(c3)}, ask 조건 1 {tf(a1)} 2 {tf(a2)} 3 {tf(a3)} "
          f"-> 규칙상 {concl} (판정은 S2)")
    sd, gd = p0["SK"]["SEL_D"], sim["arms"]["SEL_D"]
    print(f"  SEL_D − BASE_D (D4P 위에서 이득이 남는가): SK Δ {sd['v']:+.4f} ({sd['v']:+.6f}) P {sd['p']:.3f} {sd['npos']}/5 "
          f"바뀜/고침/망침 {sd['chg']}/{sd['fix']}/{sd['brk']} | G2 P6 Δ̄ {gd['dbar']:+.4f} ({gd['dbar']:+.6f}) P(Δ̄ > 0) {gd['P']:.3f} | "
          f"P7 최솟값 {gd['p7min']:+.4f} ({gd['p7min_scen']}) | H 최솟값 {gd['hmin']:+.4f} ({gd['hmin_scen']})")
    print("\n  함께 보고 (판정 안 함): 군 − 기준 | SK Δ P fold 바뀜/고침/망침 | G2 P6 Δ̄ P(Δ̄ > 0) | P7 최솟값 (시나리오) | H 최솟값 (시나리오)")
    for a in ("SEL", "RA", "RB", "SELP", "END", "PUB_a", "PUB_b", "SOV4", "BASE_D", "SEL_D"):
        s, g = p0["SK"][a], sim["arms"][a]
        ref = sim.get("ref", {}).get(a, "BASE")
        print(f"    {a:6s} − {ref:6s} | {s['v']:+.4f} P {s['p']:.3f} {s['npos']}/5 {s['chg']}/{s['fix']}/{s['brk']} | {g['dbar']:+.4f} "
              f"P {g['P']:.3f} | {g['p7min']:+.4f} ({g['p7min_scen']}) | {g['hmin']:+.4f} ({g['hmin_scen']})")
    print(f"\n{DONE}")


if __name__ == "__main__":
    main()
