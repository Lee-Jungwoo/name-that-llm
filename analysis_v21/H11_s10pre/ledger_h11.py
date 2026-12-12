"""v21-H11 time ledger (design abfb053 2장): card 2 (--gsq_deadline guard) threshold rule + card 3 (train pass precomputed) V1 effect.
All estimates (scoring-run logs are not visible). Sources: S10 6.7h / V1 window 2.10h (v20-T design 7.4, v1_stage text),
V1 planning + effective cover = analysis_v21/H4_ideas/v1_regime.py (sim, NODES), cover→BA = H4 v1_cover_sweep.json A_approx,
train pass 0.297h (speed a) / 0.148h (b) = v19-H8 ledger ②, native 5 folds 1.61h (a) / 0.80h (b) = v19-H8 ledger.

    nice -n 10 .venv/bin/python -I analysis_v21/H11_s10pre/ledger_h11.py | tee analysis_v21/H11_s10pre/logs/ledger_h11.log
"""
import contextlib, importlib.util, io, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("v1r", ROOT / "analysis_v21/H4_ideas/v1_regime.py"); V = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(V)
CURVE = json.loads((ROOT / "analysis_v21/H4_ideas/v1_cover_sweep.json").read_text())["A_approx"]
CX = np.array(sorted(float(k) for k in CURVE)); CY = np.array([CURVE[f"{x}" if f"{x}" in CURVE else str(x)] for x in CX])
ba = lambda cov: float(np.interp(cov, CX, CY))
S10, DEAD = 6.7, 8.8
NODE = {"const": V.NODES["constants"], "readC": V.NODES["H7 reading C (stalls fixed, decode per row)"], "pf": V.NODES["H7 + prefetch (assumed: no stalls, 50% load hidden)"]}


def cover(window_h, node):
    n, _, _, mr = V.sim(NODE[node], window_h * 3600)
    return (n / V.N, mr / V.N) if node in ("readC", "pf") else (n / V.N, n / V.N)


def window_for_plan(frac):
    lo, hi = 0.5, 4.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cover(mid, "const")[0] < frac else (lo, mid)
    return hi


W20 = window_for_plan(0.20)
print(f"## 0. 기준: S10 {S10}h, V1 마감 {DEAD}h → 창 {DEAD - S10:.2f}h, 계획 덮개 {cover(DEAD - S10, 'const')[0]:.3f}; "
      f"계획 20 %에 드는 창 W20 = {W20:.3f}h (여유 {DEAD - S10 - W20:.3f}h = S10의 {(DEAD - S10 - W20) / S10:.1%})")
S_GRID = [1.0, 1.02, 1.04, 1.06, 1.08, 1.10, 1.15, 1.20, 1.30]
rows = []
print("\n## 1. 카드 3(train 패스 미리 계산) 단독: 느린 정도 s(S10 전체 × s)별 V1 창 · 덮개(계획 / 읽기 C 실효) · BA 대리")
print("   tr = 아끼는 S10 시간(nominal), 느린 노드에서는 tr × s")
for tr in (0.0, 0.148, 0.297):
    for s in S_GRID:
        w = DEAD - (S10 - tr) * s
        pc, ec = cover(w, "const")[0], cover(w, "readC")[1]
        rows.append(dict(card="3", tr=tr, s=s, window=w, plan=pc, eff=ec, ba_plan=ba(pc), ba_eff=ba(ec)))
    print(f"  tr {tr:.3f}h: " + "  ".join(f"s{r['s']:.2f} 창{r['window']:.2f} {r['plan']:.3f}/{r['eff']:.3f}" for r in rows if r["tr"] == tr))
print("  BA 대리 Δ(카드 3 − 없음, 실효 덮개 기준):")
for tr in (0.148, 0.297):
    d = [ba(next(r["eff"] for r in rows if r["tr"] == tr and r["s"] == s)) - ba(next(r["eff"] for r in rows if r["tr"] == 0 and r["s"] == s)) for s in S_GRID]
    print(f"    tr {tr:.3f}h: " + "  ".join(f"s{s:.2f} {x:+.4f}" for s, x in zip(S_GRID, d)))

print("  (1b) H8 prefetch가 PASS해 실효 = 'H7 + prefetch 가정' 노드일 때, 카드 3 − 없음 ΔBA(실효):")
for tr in (0.148, 0.297):
    d = [ba(cover(DEAD - (S10 - tr) * s, "pf")[1]) - ba(cover(DEAD - S10 * s, "pf")[1]) for s in S_GRID]
    print(f"    tr {tr:.3f}h: " + "  ".join(f"s{s:.2f} {x:+.4f}" for s, x in zip(S_GRID, d)))

print("\n## 2. 카드 2(GSQ 가드) 문턱: X = '가드 없이 계획 덮개 < 20 %가 되는 가장 작은 s*'에서의 GSQ 시작 시각 t_g(s*), nominal 여유 ≥ 0.25h 필요")
print("   t_g(s) = (S10 − g − n − tr) × s  (GSQ 뒤에 native n이 돎; V1 준비 셀은 n에 포함)")
out = []
for tr in (0.0, 0.148, 0.297):
    for g in (0.5, 0.75, 1.0):
        for n in (0.80, 1.61):
            s_star = (DEAD - W20) / (S10 - tr)
            tg1 = S10 - g - n - tr; X = tg1 * s_star; margin = X - tg1
            ok = margin >= 0.25
            # gains at s in grid where guard fires: V1 gets g*s more hours
            gains = []
            for s in S_GRID:
                w0 = DEAD - (S10 - tr) * s
                fire = tg1 * s > X
                w1 = w0 + (g * s if fire else 0.0)
                e0, e1 = cover(w0, "readC")[1], cover(w1, "readC")[1]
                gains.append((s, fire, ba(e1) - ba(e0), e0, e1))
            out.append(dict(tr=tr, g=g, n=n, s_star=round(s_star, 4), tg1=round(tg1, 3), X=round(X, 3), margin=round(margin, 3), nominal_ok=ok,
                            gains=[dict(s=s, fire=f, dBA=round(d, 4), eff0=round(a0, 3), eff1=round(a1, 3)) for s, f, d, a0, a1 in gains]))
            fired = [f"s{s:.2f}:{d:+.4f}" for s, f, d, _, _ in gains if f]
            print(f"  tr {tr:.3f} g {g:.2f} n {n:.2f} | s* {s_star:.3f} t_g(1) {tg1:.2f}h X {X:.2f}h 여유 {margin:.2f}h {'OK' if ok else '여유 모자람 → 내지 않음'} | 켜지는 s와 ΔBA(실효): {' '.join(fired) or '없음'}")
print("\n## 3. 한 줄")
okc = [o for o in out if o["nominal_ok"]]
print(f"  W20 여유는 S10의 {(DEAD - S10 - W20) / S10:.1%}뿐 → s* ≈ {(DEAD - W20) / S10:.3f}(카드 3 없음). 여유 ≥ 0.25h를 채우는 가정 조합 {len(okc)}/{len(out)}개:"
      f" {[(o['tr'], o['g'], o['n'], o['X']) for o in okc]}")
json.dump(dict(W20=W20, card3=rows, card2=out), open(ROOT / "analysis_v21/H11_s10pre/ledger_h11.json", "w"), indent=1, default=float)
