"""v20-H1: K2b time (v20-T K0 measured: training 3.251 s/row, start 0.054 h/session, inference 0.859 s/row, 8.3 h self-stop)."""
import math

R, START, INF, STOP, R8 = 3.251, 0.054, 0.859, 8.3, 1.2
OFF14, OFF_ALL, CURVE, F0 = 2285, 2699, 4 * 180, 414


def run(name, rows, evals=True):
    train = rows * R / 3600
    ev = (CURVE + F0) * INF / 3600 if evals else 0.0
    work = train + ev
    sessions = max(1, math.ceil(work / (STOP - START)))
    total = work + sessions * START
    print(f"   {name}: 학습 {rows:,}행 {train:.2f} h + 곡선·평가 {ev:.2f} h, 세션 {sessions}, 합 {total:.2f} h (R8 보수 {total + sessions * R8:.2f} h)")
    return total, total + sessions * R8


print(f"== K2b 시간 (r = {R} s/행, 시작 {START} h, 추론 {INF} s/행) ==")
k2p, k2p8 = run("K2 P0 (풀 8,000 + off14 2,285)", 8000 + OFF14)
k2f, k2f8 = run("K2 끝 (공식 2,699)", OFF_ALL, evals=False)
cp, cp8 = run("K2b-c P0 (뒤 12,000 + off14)", 12000 + OFF14)
cf, cf8 = run("K2b-c 끝 (공식 2,699)", OFF_ALL, evals=False)
fp, fp8 = run("K2b-f P0 (20,000 + off14)", 20000 + OFF14)
print(f"   새 주 30 h 장부: K2 P0 + K2 끝 + K2b-c P0 + K2b-c 끝 = {k2p + k2f + cp + cf:.2f} h (R8 보수 {k2p8 + k2f8 + cp8 + cf8:.2f} h)")
print(f"   K2b-f 길: K2 P0 + K2 끝 + K2b-f P0 + 끝 = {k2p + k2f + fp + cf:.2f} h (R8 보수 {k2p8 + k2f8 + fp8 + cf8:.2f} h)")
for q in (30.0, 30.0 - (k2p + k2f)):
    left = q - (k2p + k2f) if q == 30.0 else q
    n = (left - cf - (CURVE + F0) * INF / 3600 - 2 * START) * 3600 / R - OFF14
    print(f"   K2 P0·끝 뒤 남는 {left:.2f} h에 드는 K2b-c 뒤 행 상한 ≈ {n:,.0f}행 (2세션, K2b-c 끝 포함)")
    break
print("== K2B BUDGET DONE ==")
